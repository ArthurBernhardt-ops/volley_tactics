"""Balanced alternating PPO-A/PPO-B training with frozen current opponents only."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from volleyball_rl.geometry import Team
from volleyball_rl.gym_env import make_paired_vector_env
from volleyball_rl.match import MatchSummary, run_policy_match
from volleyball_rl.paired_match import (
    ACTION_DIM,
    OBSERVATION_DIM,
    FrozenPPOAdapter,
    PairedTeamMatch,
    PPOIdentity,
)
from volleyball_rl.policies import BallChaserPolicy, RandomPolicy, Tactical3v3Policy
from volleyball_rl.training.callbacks import (
    PairedMetricsCallback,
    TrainingMetrics,
    generate_training_figures,
    save_evaluation_matrices,
    save_evaluation_summary,
)
from volleyball_rl.training.config import TrainingConfig
from volleyball_rl.training.diagnostics import (
    detect_exploits,
    robust_pair_score,
    robustness_components,
)
from volleyball_rl.training.ppo_team_adapter import SB3TeamPolicyAdapter


class _ModelInitializationEnv(gym.Env[np.ndarray, np.ndarray]):
    """Space carrier used only to construct two independent SB3 models.

    No transition from this environment is ever sampled. Every call to ``learn``
    receives a real paired environment whose opponent is the other current PPO.
    """

    def __init__(self) -> None:
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(OBSERVATION_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        del options
        super().reset(seed=seed)
        return np.zeros(OBSERVATION_DIM, dtype=np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        del action
        raise RuntimeError("The model-initialization environment must never be sampled")


def _initialization_vec_env(n_envs: int) -> DummyVecEnv:
    return DummyVecEnv([_ModelInitializationEnv for _ in range(n_envs)])


def _predict(model: PPO, observation: np.ndarray, deterministic: bool) -> np.ndarray:
    action, _ = model.predict(observation, deterministic=deterministic)
    result = np.asarray(action, dtype=np.float32)
    if result.shape != (ACTION_DIM,) or not np.isfinite(result).all():
        raise RuntimeError("PPO produced an invalid action during evaluation")
    return np.clip(result, -1.0, 1.0)


def evaluate_paired_models(
    model_a: PPO,
    model_b: PPO,
    *,
    rallies: int,
    seed: int,
    deterministic: bool = True,
    reset_position_jitter: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a pair under deterministic side and initial-target-side swaps."""

    if rallies <= 0:
        raise ValueError("rallies must be positive")
    models = {"ppo_a": model_a, "ppo_b": model_b}
    wins: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    durations: list[float] = []
    contacts: Counter[str] = Counter()
    decisions = 0
    split_games: Counter[str] = Counter()
    split_wins: Counter[str] = Counter()
    setup_boundary_values = 0
    setup_values = 0
    clustered_formations = 0
    formation_samples = 0
    target_events = 0
    clipped_target_events = 0
    initial_ball_targets: set[tuple[float, float]] = set()
    match = PairedTeamMatch(reset_position_jitter=reset_position_jitter)
    try:
        for rally_index in range(rallies):
            swapped = (rally_index // 2) % 2 == 1
            mapping = {
                "ppo_a": Team.B if swapped else Team.A,
                "ppo_b": Team.A if swapped else Team.B,
            }
            initial_receiving_team = Team.A if rally_index % 2 == 0 else Team.B
            observations = match.reset(
                seed=seed + rally_index,
                initial_receiving_team=initial_receiving_team,
                identity_to_team=mapping,
            )
            while match.current_setup_actor is not None:
                actor = match.current_setup_actor
                setup_action = _predict(
                    models[actor], observations[actor], deterministic
                )
                setup_values += 6
                setup_boundary_values += int(
                    np.count_nonzero(np.abs(setup_action[:6]) >= 0.98)
                )
                observations = match.apply_setup_action(
                    actor,
                    setup_action,
                )
            for team in (Team.A, Team.B):
                team_positions = [
                    match.simulator.players[player_id].position
                    for player_id in match.simulator.possible_agents
                    if match.simulator.players[player_id].team is team
                ]
                distances = [
                    float(np.linalg.norm(team_positions[left] - team_positions[right]))
                    for left in range(len(team_positions))
                    for right in range(left + 1, len(team_positions))
                ]
                formation_samples += 1
                clustered_formations += int(min(distances) < 0.25)
            while not match.done:
                actions = {
                    identity: _predict(
                        models[identity], observations[identity], deterministic
                    )
                    for identity in ("ppo_a", "ppo_b")
                }
                result = match.step_interval(actions)
                observations = result.observations
                decisions += 1

            winner = match.simulator.rally_winner
            winner_identity = (
                "timeout" if winner is None else match.team_to_identity[winner]
            )
            wins[winner_identity] += 1
            reasons[str(match.simulator.termination_reason)] += 1
            durations.append(float(match.simulator.time))
            for event in match.simulator.event_log:
                if event["event"] == "contact":
                    identity = match.team_to_identity[Team(str(event["team"]))]
                    contacts[identity] += 1
                if event["event"] == "realized_ball_target":
                    target_events += 1
                    clipped_target_events += int(
                        bool(event.get("reach_clipped", False))
                    )
                if event["event"] == "initial_ball_launch" and event.get("target"):
                    target = event["target"]
                    assert isinstance(target, list)
                    initial_ball_targets.add(
                        (round(float(target[0]), 2), round(float(target[1]), 2))
                    )
            for identity in ("ppo_a", "ppo_b"):
                side = mapping[identity].value
                receiving = int(mapping[identity] is initial_receiving_team)
                key = f"{identity}|side_{side}|initially_receiving_{receiving}"
                split_games[key] += 1
                if winner_identity == identity:
                    split_wins[key] += 1
    finally:
        match.close()

    splits = {
        key: {
            "rallies": split_games[key],
            "score_rate": split_wins[key] / split_games[key],
        }
        for key in sorted(split_games)
    }
    return {
        "rallies": rallies,
        "ppo_a_scores": wins["ppo_a"],
        "ppo_b_scores": wins["ppo_b"],
        "timeouts": wins["timeout"],
        "ppo_a_score_rate": wins["ppo_a"] / rallies,
        "ppo_b_score_rate": wins["ppo_b"] / rallies,
        "timeout_rate": wins["timeout"] / rallies,
        "mean_rally_seconds": float(np.mean(durations)),
        "mean_decisions_per_rally": decisions / rallies,
        "successful_contacts": dict(contacts),
        "mean_successful_contacts": {
            identity: contacts[identity] / rallies for identity in ("ppo_a", "ppo_b")
        },
        "termination_reasons": dict(reasons),
        "physical_side_and_initial_receive_splits": splits,
        "diagnostic_counts": {
            "setup_boundary_value_rate": setup_boundary_values / setup_values,
            "clustered_formation_rate": clustered_formations / formation_samples,
            "target_events": target_events,
            "clipped_target_events": clipped_target_events,
            "target_clipping_rate": (
                clipped_target_events / target_events if target_events else 0.0
            ),
            "unique_initial_ball_targets": len(initial_ball_targets),
        },
    }


def _combine_summaries(
    first: MatchSummary,
    second: MatchSummary,
    *,
    ppo_first_side: Team,
    ppo_second_side: Team,
) -> dict[str, Any]:
    total = first.rallies + second.rallies
    ppo_wins = first.wins[ppo_first_side.value] + second.wins[ppo_second_side.value]
    timeouts = first.wins["draw"] + second.wins["draw"]
    return {
        "rallies": total,
        "ppo_scores": ppo_wins,
        "ppo_score_rate": ppo_wins / total,
        "timeout_rate": timeouts / total,
        "mean_rally_seconds": (first.total_duration + second.total_duration) / total,
        "side_splits": {
            ppo_first_side.value: {
                "rallies": first.rallies,
                "score_rate": first.wins[ppo_first_side.value] / first.rallies,
            },
            ppo_second_side.value: {
                "rallies": second.rallies,
                "score_rate": second.wins[ppo_second_side.value] / second.rallies,
            },
        },
        "termination_reasons": dict(
            first.termination_reasons + second.termination_reasons
        ),
    }


def evaluate_against_scripted(
    model: PPO,
    *,
    baseline: str,
    rallies: int,
    seed: int,
    deterministic: bool = True,
    reset_position_jitter: float = 0.0,
) -> dict[str, Any]:
    """Measure a PPO against a Prompt-4 policy; never used for training rollouts."""

    if rallies < 2:
        raise ValueError(
            "scripted evaluation needs at least two rallies for side swaps"
        )
    factories: dict[str, Callable[[int], Any]] = {
        "random": lambda selected_seed: RandomPolicy(seed=selected_seed),
        "chaser": lambda selected_seed: BallChaserPolicy(),
        "tactical": lambda selected_seed: Tactical3v3Policy(),
    }
    if baseline not in factories:
        raise ValueError(f"Unknown scripted baseline: {baseline}")
    first_count = rallies // 2
    second_count = rallies - first_count
    first_schedule = [
        Team.A if index % 2 == 0 else Team.B for index in range(first_count)
    ]
    second_schedule = [
        Team.B if index % 2 == 0 else Team.A for index in range(second_count)
    ]
    first = run_policy_match(
        SB3TeamPolicyAdapter(model, deterministic=deterministic),
        factories[baseline](seed + 10_000),
        rallies=first_count,
        seed=seed,
        initial_receiving_schedule=first_schedule,
        reset_position_jitter=reset_position_jitter,
    )
    second = run_policy_match(
        factories[baseline](seed + 20_000),
        SB3TeamPolicyAdapter(model, deterministic=deterministic),
        rallies=second_count,
        seed=seed + first_count,
        initial_receiving_schedule=second_schedule,
        reset_position_jitter=reset_position_jitter,
    )
    return _combine_summaries(
        first,
        second,
        ppo_first_side=Team.A,
        ppo_second_side=Team.B,
    )


def evaluate_scripted_suite(
    model_a: PPO,
    model_b: PPO,
    *,
    rallies: int,
    seed: int,
    deterministic: bool = True,
    reset_position_jitter: float = 0.0,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for identity_index, (identity, model) in enumerate(
        (("ppo_a", model_a), ("ppo_b", model_b))
    ):
        for baseline_index, baseline in enumerate(("random", "chaser", "tactical")):
            results[f"{identity}_vs_{baseline}"] = evaluate_against_scripted(
                model,
                baseline=baseline,
                rallies=rallies,
                seed=seed + identity_index * 100_000 + baseline_index * 10_000,
                deterministic=deterministic,
                reset_position_jitter=reset_position_jitter,
            )
    return results


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"available": True, "commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"available": False, "commit": None, "dirty": None}


class PairedCurriculumTrainer:
    """Alternate equal current-pair PPO update blocks and checkpoint paired states."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.output = config.output_directory
        self.metrics = TrainingMetrics()
        self.evaluations: list[dict[str, Any]] = []
        self.training_blocks: list[dict[str, Any]] = []
        self.update_counts: dict[PPOIdentity, int] = {"ppo_a": 0, "ppo_b": 0}
        self.block_counts: dict[PPOIdentity, int] = {"ppo_a": 0, "ppo_b": 0}
        self.best_selection_score = -np.inf
        self.best_checkpoint: Path | None = None
        self.model_a: PPO | None = None
        self.model_b: PPO | None = None
        self.start_round = 0
        self.progression_paused = False
        self.pause_diagnosis: dict[str, Any] | None = None
        self.reference_checkpoints: list[Path] = list(config.reference_pairs)

    def _new_model(self, identity: PPOIdentity, seed: int) -> PPO:
        placeholder = _initialization_vec_env(self.config.n_envs)
        model = PPO(
            "MlpPolicy",
            placeholder,
            learning_rate=self.config.learning_rate,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            ent_coef=self.config.ent_coef,
            vf_coef=self.config.vf_coef,
            max_grad_norm=self.config.max_grad_norm,
            policy_kwargs={"net_arch": list(self.config.network_arch)},
            tensorboard_log=str(self.output / "tensorboard"),
            seed=seed,
            device=self.config.device,
            verbose=0,
        )
        model._paired_identity = identity
        return model

    def _load_resume_pair(self, pair_directory: Path) -> None:
        manifest_path = pair_directory / "pair_manifest.json"
        model_a_path = pair_directory / "ppo_a.zip"
        model_b_path = pair_directory / "ppo_b.zip"
        for required in (manifest_path, model_a_path, model_b_path):
            if not required.exists():
                raise FileNotFoundError(f"Resume pair is missing {required}")
        manifest = json.loads(manifest_path.read_text())
        if int(manifest["ppo_a_timesteps"]) != int(manifest["ppo_b_timesteps"]):
            raise ValueError("Cannot resume an update-imbalanced checkpoint pair")
        self.start_round = int(manifest["paired_round"])
        self.model_a = PPO.load(
            model_a_path,
            env=_initialization_vec_env(self.config.n_envs),
            device=self.config.device,
        )
        self.model_b = PPO.load(
            model_b_path,
            env=_initialization_vec_env(self.config.n_envs),
            device=self.config.device,
        )
        if self.model_a.num_timesteps != self.model_b.num_timesteps:
            raise ValueError("Loaded PPO models do not have equal timestep budgets")
        for identity, model in (("ppo_a", self.model_a), ("ppo_b", self.model_b)):
            if model.n_steps != self.config.n_steps:
                raise ValueError(
                    f"{identity} n_steps does not match continuation config"
                )
            if model.batch_size != self.config.batch_size:
                raise ValueError(
                    f"{identity} batch_size does not match continuation config"
                )
            if model.n_epochs != self.config.n_epochs:
                raise ValueError(
                    f"{identity} n_epochs does not match continuation config"
                )
        loaded_timesteps = int(self.model_a.num_timesteps)
        self.update_counts = {"ppo_a": loaded_timesteps, "ppo_b": loaded_timesteps}
        self.block_counts = {"ppo_a": self.start_round, "ppo_b": self.start_round}
        if pair_directory not in self.reference_checkpoints:
            self.reference_checkpoints.append(pair_directory)

    def _prepare_output(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        self.config.save(self.output / "config.json")
        _write_json(self.output / "git_metadata.json", _git_metadata())
        _write_json(
            self.output / "model_initialization.json",
            {
                "ppo_a_seed": self.config.seed + 101,
                "ppo_b_seed": self.config.seed + 202,
                "independent_models": True,
                "resume_pair": (
                    None
                    if self.config.resume_pair is None
                    else str(self.config.resume_pair)
                ),
            },
        )
        _write_json(
            self.output / "normalization_stats.json",
            {
                "vec_normalize_enabled": False,
                "observation_normalization": "intrinsic fixed feature scaling",
                "observation_low": -1.0,
                "observation_high": 1.0,
                "reward_normalization": False,
            },
        )

    def _train_block(
        self,
        *,
        active_identity: PPOIdentity,
        active_model: PPO,
        opponent_identity: PPOIdentity,
        opponent_model: PPO,
        paired_round: int,
        block_index: int,
    ) -> None:
        before_active = int(active_model.num_timesteps)
        before_opponent = int(opponent_model.num_timesteps)
        block_seed = (
            self.config.seed * 1_000_000 + paired_round * 10_000 + block_index * 1_000
        )
        vector_env = make_paired_vector_env(
            lambda rank: FrozenPPOAdapter(opponent_model),
            controlled_identity=active_identity,
            n_envs=self.config.n_envs,
            seed=block_seed,
            use_subprocess=False,
            reset_position_jitter=self.config.start_position_jitter,
        )
        callback = PairedMetricsCallback(
            self.metrics,
            identity=active_identity,
            paired_round=paired_round,
            block_index=block_index,
        )
        try:
            active_model.set_env(vector_env)
            active_model.learn(
                total_timesteps=self.config.alternating_block_steps,
                callback=callback,
                reset_num_timesteps=False,
                tb_log_name=active_identity,
                progress_bar=False,
            )
        finally:
            vector_env.close()
        after_active = int(active_model.num_timesteps)
        after_opponent = int(opponent_model.num_timesteps)
        if after_active - before_active != self.config.alternating_block_steps:
            raise RuntimeError(
                "SB3 active update did not consume the exact block budget"
            )
        if after_opponent != before_opponent:
            raise RuntimeError("Frozen paired opponent changed during an update block")
        self.update_counts[active_identity] = after_active
        self.block_counts[active_identity] += 1
        self.training_blocks.append(
            {
                "paired_round": paired_round,
                "block_index": block_index,
                "active_identity": active_identity,
                "opponent_identity": opponent_identity,
                "opponent_source": "current_paired_ppo",
                "active_timesteps_before": before_active,
                "active_timesteps_after": after_active,
                "opponent_timesteps_before": before_opponent,
                "opponent_timesteps_after": after_opponent,
                "seed": block_seed,
            }
        )

    def _checkpoint_pair(self, paired_round: int) -> Path:
        assert self.model_a is not None and self.model_b is not None
        if self.model_a.num_timesteps != self.model_b.num_timesteps:
            raise RuntimeError("Refusing to save an update-imbalanced PPO pair")
        checkpoint = self.output / "checkpoints" / f"round_{paired_round:04d}"
        checkpoint.mkdir(parents=True, exist_ok=True)
        self.model_a.save(checkpoint / "ppo_a")
        self.model_b.save(checkpoint / "ppo_b")
        _write_json(
            checkpoint / "pair_manifest.json",
            {
                "paired_round": paired_round,
                "ppo_a_timesteps": self.model_a.num_timesteps,
                "ppo_b_timesteps": self.model_b.num_timesteps,
                "seed": self.config.seed,
                "balanced": True,
                "training_opponent_rule": "current PPO-A versus current PPO-B only",
            },
        )
        return checkpoint

    @staticmethod
    def _reference_label(path: Path) -> str:
        manifest = json.loads((path / "pair_manifest.json").read_text())
        seed = int(manifest.get("seed", 0))
        paired_round = int(manifest["paired_round"])
        return f"seed_{seed:03d}_round_{paired_round:04d}"

    def _selected_references(self) -> list[Path]:
        unique: list[Path] = []
        for path in self.reference_checkpoints:
            if path not in unique:
                unique.append(path)
        return unique[-self.config.earlier_reference_limit :]

    def _evaluate_reference_member(
        self,
        current_model: PPO,
        reference_model: PPO,
        *,
        rallies: int,
        seed: int,
    ) -> dict[str, Any]:
        details = evaluate_paired_models(
            current_model,
            reference_model,
            rallies=rallies,
            seed=seed,
            deterministic=self.config.deterministic_evaluation,
            reset_position_jitter=self.config.start_position_jitter,
        )
        return {
            "current_score_rate": details["ppo_a_score_rate"],
            "reference_score_rate": details["ppo_b_score_rate"],
            "timeout_rate": details["timeout_rate"],
            "details": details,
        }

    def _evaluate(self, paired_round: int) -> dict[str, Any]:
        assert self.model_a is not None and self.model_b is not None
        # Deliberately constant across rounds so robustness changes are comparable.
        evaluation_seed = self.config.seed * 1_000_000 + 500_000
        paired = evaluate_paired_models(
            self.model_a,
            self.model_b,
            rallies=self.config.evaluation_rallies,
            seed=evaluation_seed,
            deterministic=self.config.deterministic_evaluation,
            reset_position_jitter=self.config.start_position_jitter,
        )
        scripted = evaluate_scripted_suite(
            self.model_a,
            self.model_b,
            rallies=self.config.scripted_evaluation_rallies,
            seed=evaluation_seed + 100_000,
            deterministic=self.config.deterministic_evaluation,
            reset_position_jitter=self.config.start_position_jitter,
        )
        regression: dict[str, Any] = {}
        for reference_index, reference in enumerate(self._selected_references()):
            label = self._reference_label(reference)
            reference_a = PPO.load(reference / "ppo_a.zip", device="cpu")
            reference_b = PPO.load(reference / "ppo_b.zip", device="cpu")
            comparisons: dict[str, Any] = {}
            for current_index, (current_name, current_model) in enumerate(
                (("ppo_a", self.model_a), ("ppo_b", self.model_b))
            ):
                for member_index, (member_name, reference_model) in enumerate(
                    (("ppo_a", reference_a), ("ppo_b", reference_b))
                ):
                    comparison_seed = (
                        evaluation_seed
                        + 200_000
                        + reference_index * 20_000
                        + current_index * 4_000
                        + member_index * 1_000
                    )
                    comparisons[f"{current_name}_vs_{member_name}"] = (
                        self._evaluate_reference_member(
                            current_model,
                            reference_model,
                            rallies=self.config.evaluation_rallies,
                            seed=comparison_seed,
                        )
                    )
            regression[label] = comparisons
        components = robustness_components(paired, scripted, regression)
        selection_score = robust_pair_score(components)
        exploits = detect_exploits(paired, regression)
        return {
            "paired_round": paired_round,
            "ppo_a_timesteps": int(self.model_a.num_timesteps),
            "ppo_b_timesteps": int(self.model_b.num_timesteps),
            "paired": paired,
            "scripted": scripted,
            "earlier_checkpoint_evaluation": regression,
            "training_reward_summary": self.metrics.round_summary(paired_round),
            "robustness_components": components,
            "exploit_diagnostics": exploits,
            "selection_score": selection_score,
            "selection_rule": (
                "0.25 balance + 0.25 scripted + 0.20 earlier pairs + "
                "0.10 non-timeout + 0.10 side symmetry + "
                "0.10 initial-receive symmetry"
            ),
        }

    def _write_pair_manifest(
        self, checkpoint: Path, evaluation: dict[str, Any]
    ) -> None:
        assert self.model_a is not None and self.model_b is not None
        rewards = evaluation["training_reward_summary"]
        evaluation_splits = evaluation["paired"].get(
            "physical_side_and_initial_receive_splits",
            evaluation["paired"].get("physical_side_and_serve_splits", {}),
        )
        _write_json(
            checkpoint / "pair_manifest.json",
            {
                "paired_round": evaluation["paired_round"],
                "seed": self.config.seed,
                "balanced": True,
                "per_policy_timesteps": int(self.model_a.num_timesteps),
                "ppo_a_timesteps": int(self.model_a.num_timesteps),
                "ppo_b_timesteps": int(self.model_b.num_timesteps),
                "training_opponent_rule": "current PPO-A versus current PPO-B only",
                "models": {
                    "ppo_a": {
                        "path": str((checkpoint / "ppo_a.zip").resolve()),
                        "timesteps": int(self.model_a.num_timesteps),
                        "seed": self.config.seed + 101,
                        "reward_components": rewards["ppo_a"]["reward_components"],
                        "training_side_initial_receive_splits": rewards["ppo_a"].get(
                            "side_initial_receive_splits",
                            rewards["ppo_a"].get("side_serve_splits", {}),
                        ),
                        "evaluation_side_initial_receive_splits": {
                            key: value
                            for key, value in evaluation_splits.items()
                            if key.startswith("ppo_a|")
                        },
                    },
                    "ppo_b": {
                        "path": str((checkpoint / "ppo_b.zip").resolve()),
                        "timesteps": int(self.model_b.num_timesteps),
                        "seed": self.config.seed + 202,
                        "reward_components": rewards["ppo_b"]["reward_components"],
                        "training_side_initial_receive_splits": rewards["ppo_b"].get(
                            "side_initial_receive_splits",
                            rewards["ppo_b"].get("side_serve_splits", {}),
                        ),
                        "evaluation_side_initial_receive_splits": {
                            key: value
                            for key, value in evaluation_splits.items()
                            if key.startswith("ppo_b|")
                        },
                    },
                },
                "paired_evaluation": evaluation["paired"],
                "robustness_components": evaluation["robustness_components"],
                "selection_score": evaluation["selection_score"],
                "exploit_diagnostics": evaluation["exploit_diagnostics"],
            },
        )

    def _collapse_check(self) -> dict[str, Any] | None:
        patience = self.config.collapse_evaluations
        if len(self.evaluations) < patience:
            return None
        recent = self.evaluations[-patience:]
        collapsed = [
            identity
            for identity in ("ppo_a", "ppo_b")
            if all(
                float(entry["paired"][f"{identity}_score_rate"])
                <= self.config.collapse_score_rate
                for entry in recent
            )
        ]
        if not collapsed:
            return None
        return {
            "status": "progression_paused",
            "collapsed_policies": collapsed,
            "evaluation_window": patience,
            "threshold": self.config.collapse_score_rate,
            "timesteps_balanced": self.update_counts["ppo_a"]
            == self.update_counts["ppo_b"],
            "latest_exploit_diagnostics": recent[-1]["exploit_diagnostics"],
            "training_opponent_changed": False,
            "diagnosis": (
                "Inspect update balance and environment/exploit diagnostics; do not "
                "substitute an easier opponent."
            ),
        }

    def _save_progress(self) -> None:
        _write_json(self.output / "training_blocks.json", self.training_blocks)
        _write_json(
            self.output / "update_counts.json",
            {
                "timesteps": self.update_counts,
                "blocks": self.block_counts,
                "balanced": self.update_counts["ppo_a"] == self.update_counts["ppo_b"],
            },
        )
        _write_json(self.output / "evaluations.json", self.evaluations)
        self.metrics.save_csv(self.output / "episodes.csv")
        save_evaluation_summary(self.output / "summary.csv", self.evaluations)
        generate_training_figures(self.output, self.metrics, self.evaluations)
        save_evaluation_matrices(self.output, self.evaluations)

    def train(self) -> dict[str, Any]:
        started = time.perf_counter()
        self._prepare_output()
        if self.config.resume_pair is None:
            self.model_a = self._new_model("ppo_a", self.config.seed + 101)
            self.model_b = self._new_model("ppo_b", self.config.seed + 202)
        else:
            self._load_resume_pair(self.config.resume_pair)
        assert self.model_a is not None and self.model_b is not None
        initial_timesteps = int(self.model_a.num_timesteps)
        try:
            for round_offset in range(1, self.config.paired_rounds + 1):
                paired_round = self.start_round + round_offset
                self._train_block(
                    active_identity="ppo_a",
                    active_model=self.model_a,
                    opponent_identity="ppo_b",
                    opponent_model=self.model_b,
                    paired_round=paired_round,
                    block_index=2 * paired_round - 1,
                )
                self._train_block(
                    active_identity="ppo_b",
                    active_model=self.model_b,
                    opponent_identity="ppo_a",
                    opponent_model=self.model_a,
                    paired_round=paired_round,
                    block_index=2 * paired_round,
                )
                checkpoint = self._checkpoint_pair(paired_round)
                evaluation = self._evaluate(paired_round)
                self.evaluations.append(evaluation)
                self._write_pair_manifest(checkpoint, evaluation)
                if evaluation["selection_score"] > self.best_selection_score:
                    self.best_selection_score = float(evaluation["selection_score"])
                    self.best_checkpoint = checkpoint
                    best = self.output / "best"
                    best.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(checkpoint / "ppo_a.zip", best / "ppo_a.zip")
                    shutil.copy2(checkpoint / "ppo_b.zip", best / "ppo_b.zip")
                    _write_json(best / "evaluation.json", evaluation)
                self.reference_checkpoints.append(checkpoint)
                self._save_progress()
                diagnosis = self._collapse_check()
                if diagnosis is not None:
                    self.progression_paused = True
                    self.pause_diagnosis = diagnosis
                    _write_json(self.output / "progression_status.json", diagnosis)
                    break

            expected_timesteps = initial_timesteps + self.config.timesteps_per_policy
            if (
                not self.progression_paused
                and self.model_a.num_timesteps != expected_timesteps
            ):
                raise RuntimeError("PPO-A final timestep budget is incorrect")
            if (
                not self.progression_paused
                and self.model_b.num_timesteps != expected_timesteps
            ):
                raise RuntimeError("PPO-B final timestep budget is incorrect")
            if self.model_a.num_timesteps != self.model_b.num_timesteps:
                raise RuntimeError("Final current pair has unequal update budgets")
            if self.best_checkpoint is None:
                raise RuntimeError(
                    "No balanced evaluated pair is available for selection"
                )
            shutil.copy2(
                self.best_checkpoint / "ppo_a.zip", self.output / "final_ppo_a.zip"
            )
            shutil.copy2(
                self.best_checkpoint / "ppo_b.zip", self.output / "final_ppo_b.zip"
            )
            selected_manifest = json.loads(
                (self.best_checkpoint / "pair_manifest.json").read_text()
            )
            _write_json(
                self.output / "final_pair_manifest.json",
                {
                    "selected_paired_round": selected_manifest["paired_round"],
                    "selection_score": selected_manifest["selection_score"],
                    "source_pair_manifest": str(
                        (self.best_checkpoint / "pair_manifest.json").resolve()
                    ),
                    "final_ppo_a": str((self.output / "final_ppo_a.zip").resolve()),
                    "final_ppo_b": str((self.output / "final_ppo_b.zip").resolve()),
                    "selection_is_pair_level": True,
                },
            )
            runtime = time.perf_counter() - started
            result = {
                "seed": self.config.seed,
                "runtime_seconds": runtime,
                "ppo_a_timesteps": int(self.model_a.num_timesteps),
                "ppo_b_timesteps": int(self.model_b.num_timesteps),
                "paired_rounds": self.config.paired_rounds,
                "start_round": self.start_round,
                "completed_new_rounds": len(self.evaluations),
                "progression_paused": self.progression_paused,
                "pause_diagnosis": self.pause_diagnosis,
                "best_selection_score": self.best_selection_score,
                "selected_paired_round": selected_manifest["paired_round"],
                "output_directory": str(self.output),
                "latest_evaluation": self.evaluations[-1],
            }
            _write_json(self.output / "run_result.json", result)
            self._save_progress()
            return result
        finally:
            if self.model_a is not None and self.model_a.env is not None:
                self.model_a.env.close()
            if self.model_b is not None and self.model_b.env is not None:
                self.model_b.env.close()
