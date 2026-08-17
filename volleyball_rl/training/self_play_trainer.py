"""One continuously learned PPO policy with frozen historical self-play opponents."""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from volleyball_rl import params
from volleyball_rl.geometry import Team
from volleyball_rl.gym_env import make_paired_vector_env
from volleyball_rl.paired_match import ACTION_DIM, OBSERVATION_DIM
from volleyball_rl.self_play import (
    EpisodeOpponentAdapter,
    OpponentPool,
    OpponentSelection,
)
from volleyball_rl.training.config import TrainingConfig
from volleyball_rl.training.recurrent_ppo import (
    FrozenRecurrentPolicyAdapter,
    TeamFeatureEncoder,
    TruncatedRecurrentPPO,
    TruncatedRecurrentRolloutBuffer,
)
from volleyball_rl.training.self_play_evaluation import (
    evaluate_self_play_models,
    run_evaluation_episode,
)
from volleyball_rl.visualization import plot_ball_trajectory


class _SpaceEnv(gym.Env[np.ndarray, np.ndarray]):
    """Space carrier; no transition is ever sampled from it."""

    def __init__(self) -> None:
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(OBSERVATION_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32
        )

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
        raise RuntimeError("The policy-construction environment cannot be sampled")


def _space_vec_env(n_envs: int) -> DummyVecEnv:
    return DummyVecEnv([_SpaceEnv for _ in range(n_envs)])


@dataclass
class SelfPlayEpisodeRecord:
    epoch: int
    reward: float
    won: int
    lost: int
    draw: int
    rally_seconds: float
    learner_side: str
    initially_receiving: int
    opponent_id: str
    opponent_type: str
    opponent_snapshot_epoch: int | None
    points_scored: int
    points_conceded: int
    successful_contacts: float
    successful_passes: int
    successful_attacks: int
    illegal_contacts: int
    balls_landing_in_court: int
    termination_reason: str


class SelfPlayRolloutCallback(BaseCallback):
    """Capture learner-only metadata, episode metrics, and recurrent norms."""

    def __init__(self, trainer: SelfPlayTrainer, epoch: int) -> None:
        super().__init__(verbose=0)
        self.trainer = trainer
        self.epoch = epoch
        self.returns: np.ndarray | None = None
        self.actor_norms: list[float] = []
        self.critic_norms: list[float] = []

    def _on_training_start(self) -> None:
        if self.trainer._pending_returns.shape != (self.training_env.num_envs,):
            self.trainer._pending_returns = np.zeros(
                self.training_env.num_envs, dtype=np.float64
            )
        self.returns = self.trainer._pending_returns

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals["rewards"], dtype=np.float64)
        dones = np.asarray(self.locals["dones"], dtype=bool)
        infos: list[dict[str, Any]] = self.locals["infos"]
        assert self.returns is not None
        self.returns += rewards

        buffer = self.model.rollout_buffer
        if isinstance(buffer, TruncatedRecurrentRolloutBuffer):
            buffer.record_step_metadata(buffer.pos, infos)
        states = getattr(self.model, "_last_lstm_states", None)
        if states is not None:
            self.actor_norms.append(float(th.linalg.vector_norm(states.pi[0]).cpu()))
            self.critic_norms.append(float(th.linalg.vector_norm(states.vf[0]).cpu()))

        for env_index, done in enumerate(dones):
            if not done:
                continue
            info = infos[env_index]
            components = info.get("reward_components", {})
            scoring = float(components.get("scoring", 0.0))
            conceded = float(components.get("conceded", 0.0))
            timeout = not scoring and not conceded
            contact_reward = float(components.get("successful_contact", 0.0))
            opponent_id = str(info.get("opponent_id", "unknown"))
            record = SelfPlayEpisodeRecord(
                epoch=self.epoch,
                reward=float(self.returns[env_index]),
                won=int(scoring > 0.0),
                lost=int(conceded < 0.0),
                draw=int(timeout),
                rally_seconds=float(info.get("simulator_time", 0.0)),
                learner_side=str(info.get("physical_team", "?")),
                initially_receiving=int(
                    info.get("initial_receiving_identity") == "ppo_a"
                ),
                opponent_id=opponent_id,
                opponent_type=str(info.get("opponent_type", "unknown")),
                opponent_snapshot_epoch=info.get("opponent_snapshot_epoch"),
                points_scored=int(info.get("points_scored", scoring > 0.0)),
                points_conceded=int(info.get("points_conceded", conceded < 0.0)),
                successful_contacts=float(
                    info.get(
                        "successful_contacts",
                        contact_reward / params.REWARD_SUCCESSFUL_CONTACT,
                    )
                ),
                successful_passes=int(info.get("successful_passes", 0)),
                successful_attacks=int(info.get("successful_attacks", 0)),
                illegal_contacts=int(info.get("illegal_contacts", 0)),
                balls_landing_in_court=int(info.get("balls_landing_in_court", 0)),
                termination_reason=str(info.get("termination_reason", "unknown")),
            )
            self.trainer.episodes.append(record)
            self.trainer.pool.record_result(
                opponent_id,
                won=bool(record.won),
                lost=bool(record.lost),
                draw=bool(record.draw),
                points_scored=record.points_scored,
                points_conceded=record.points_conceded,
                rally_seconds=record.rally_seconds,
            )
            prefix = "self_play/main"
            self.logger.record_mean(f"{prefix}/episode_reward", record.reward)
            self.logger.record_mean(f"{prefix}/win_rate", record.won)
            self.logger.record_mean(f"{prefix}/rally_seconds", record.rally_seconds)
            self.logger.record_mean(
                f"{prefix}/successful_contacts", record.successful_contacts
            )
            self.returns[env_index] = 0.0
        return True

    def _on_rollout_end(self) -> None:
        if self.actor_norms:
            self.logger.record(
                "recurrent/actor_hidden_state_norm",
                float(np.mean(self.actor_norms)),
            )
            self.logger.record(
                "recurrent/critic_hidden_state_norm",
                float(np.mean(self.critic_norms)),
            )
        self.logger.record(
            "recurrent/sequence_length_steps",
            self.trainer.config.bptt_sequence_steps,
        )
        self.logger.record(
            "recurrent/sequence_duration_seconds",
            self.trainer.config.bptt_sequence_steps
            * self.trainer.config.decision_interval_seconds,
        )


class SelfPlayTrainer:
    """Optimize one main policy; every opponent instance remains frozen."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.output = config.output_directory
        self.pool = OpponentPool(
            self.output / "opponent_pool",
            max_snapshots=config.max_opponent_snapshots,
            sampling_probabilities=config.opponent_sampling,
            seed=config.seed + 7_001,
        )
        self.model: PPO | TruncatedRecurrentPPO | None = None
        self.fixed_baseline_path = self.output / "fixed_baseline.zip"
        self.episodes: list[SelfPlayEpisodeRecord] = []
        self.epoch_metrics: list[dict[str, Any]] = []
        self.evaluations: list[dict[str, Any]] = []
        self._snapshot_model_cache: dict[Path, Any] = {}
        self._current_epoch = 0
        self._pending_returns = np.zeros(config.n_envs, dtype=np.float64)

    def _policy_kwargs(self) -> dict[str, Any]:
        if not self.config.use_lstm:
            return {"net_arch": list(self.config.network_arch)}
        return {
            "features_extractor_class": TeamFeatureEncoder,
            "features_extractor_kwargs": {
                "features_dim": self.config.actor_encoder_size
            },
            "share_features_extractor": False,
            "lstm_hidden_size": self.config.lstm_hidden_size,
            "n_lstm_layers": self.config.lstm_num_layers,
            "shared_lstm": False,
            "enable_critic_lstm": True,
            "net_arch": {
                "pi": list(self.config.actor_hidden_sizes),
                "vf": list(self.config.critic_hidden_sizes),
            },
        }

    def _new_model(self, *, seed: int, n_envs: int | None = None) -> Any:
        selected_envs = self.config.n_envs if n_envs is None else n_envs
        placeholder = _space_vec_env(selected_envs)
        common = {
            "learning_rate": self.config.learning_rate,
            "n_steps": self.config.n_steps,
            "batch_size": self.config.batch_size,
            "n_epochs": self.config.n_epochs,
            "gamma": self.config.gamma,
            "gae_lambda": self.config.gae_lambda,
            "clip_range": self.config.clip_range,
            "ent_coef": self.config.ent_coef,
            "vf_coef": self.config.vf_coef,
            "max_grad_norm": self.config.max_grad_norm,
            "policy_kwargs": self._policy_kwargs(),
            "tensorboard_log": str(self.output / "tensorboard"),
            "seed": seed,
            "device": self.config.device,
            "verbose": 0,
        }
        if self.config.use_lstm:
            return TruncatedRecurrentPPO(
                "MlpLstmPolicy",
                placeholder,
                sequence_length=self.config.bptt_sequence_steps,
                **common,
            )
        return PPO("MlpPolicy", placeholder, **common)

    def _load_model(self, path: Path, *, n_envs: int = 1) -> Any:
        algorithm = TruncatedRecurrentPPO if self.config.use_lstm else PPO
        return algorithm.load(
            path,
            env=_space_vec_env(n_envs),
            device=self.config.device,
        )

    def _adapter_for_selection(
        self,
        selection: OpponentSelection,
        *,
        random_seed: int,
    ) -> FrozenRecurrentPolicyAdapter:
        assert self.model is not None
        source_model: Any
        if selection.path is not None:
            resolved = selection.path.resolve()
            source_model = self._snapshot_model_cache.get(resolved)
            if source_model is None:
                source_model = self._load_model(resolved)
                self._snapshot_model_cache[resolved] = source_model
        elif selection.opponent_type == "random_policy":
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            torch_state = th.random.get_rng_state()
            try:
                source_model = self._new_model(seed=random_seed, n_envs=1)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
                th.random.set_rng_state(torch_state)
        else:
            source_model = self.model
        return FrozenRecurrentPolicyAdapter(
            source_model.policy,
            opponent_id=selection.opponent_id,
            opponent_type=selection.opponent_type,
            snapshot_epoch=selection.snapshot_epoch,
        )

    def _opponent_factory(self, rank: int) -> EpisodeOpponentAdapter:
        def select(seed: int) -> tuple[OpponentSelection, FrozenRecurrentPolicyAdapter]:
            epoch = self._current_epoch
            if self.config.use_self_play:
                selection = self.pool.sample_opponent(current_epoch=epoch)
            else:
                selection = OpponentSelection(
                    "fixed_baseline", "fixed_baseline", self.fixed_baseline_path, 0
                )
            return selection, self._adapter_for_selection(
                selection,
                random_seed=seed + rank * 10_000 + epoch * 1_000_000,
            )

        return EpisodeOpponentAdapter(select)

    def _prepare(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "trajectories").mkdir(exist_ok=True)
        (self.output / "checkpoints").mkdir(exist_ok=True)
        self.config.save(self.output / "config.json")
        normalization = {
            "vec_normalize_enabled": False,
            "observation_normalization": "canonical fixed feature scaling",
            "reward_normalization": False,
        }
        (self.output / "normalization_stats.json").write_text(
            json.dumps(normalization, indent=2, sort_keys=True) + "\n"
        )
        self.model = self._new_model(seed=self.config.seed + 101)
        self.model.save(self.fixed_baseline_path)
        self.pool.save_snapshot(
            self.model,
            epoch=0,
            training_steps=0,
            config=self.config.as_dict(),
        )

    def _trajectory_model(self) -> Any:
        if self.config.trajectory_eval_opponent == "latest_snapshot":
            latest = self.pool.latest
            if latest is not None:
                return self._load_model(Path(latest.path))
        return self._load_model(self.fixed_baseline_path)

    def _save_trajectory(self, epoch: int) -> Path:
        assert self.model is not None
        episode = run_evaluation_episode(
            self.model,
            self._trajectory_model(),
            seed=self.config.seed * 1_000_000 + 91_337,
            learner_team=Team.A,
            initial_receiving_team=Team.B,
            deterministic=self.config.trajectory_evaluation_deterministic,
            reset_position_jitter=0.0,
        )
        return plot_ball_trajectory(
            episode.trajectory,
            epoch=epoch,
            output_path=(
                self.output
                / "trajectories"
                / f"trajectory_epoch_{epoch:03d}.png"
            ),
        )

    def _gradient_norm(self, module: th.nn.Module | None) -> float:
        if module is None:
            return 0.0
        gradients = [
            parameter.grad.detach().norm().cpu()
            for parameter in module.parameters()
            if parameter.grad is not None
        ]
        return float(th.stack(gradients).norm()) if gradients else 0.0

    def _epoch_summary(
        self,
        epoch: int,
        callback: SelfPlayRolloutCallback,
        started: float,
    ) -> dict[str, Any]:
        assert self.model is not None
        selected = [record for record in self.episodes if record.epoch == epoch]
        policy = self.model.policy
        buffer = self.model.rollout_buffer
        logger_values = dict(getattr(self.model.logger, "name_to_value", {}))
        optimizer_metrics = {
            key: float(value)
            for key, value in logger_values.items()
            if key.startswith("train/")
        }
        summary = {
            "epoch": epoch,
            "training_steps": int(self.model.num_timesteps),
            "episodes": len(selected),
            "mean_reward": (
                float(np.mean([record.reward for record in selected]))
                if selected
                else 0.0
            ),
            "mean_episode_length_seconds": (
                float(np.mean([record.rally_seconds for record in selected]))
                if selected
                else 0.0
            ),
            "wins": sum(record.won for record in selected),
            "losses": sum(record.lost for record in selected),
            "draws": sum(record.draw for record in selected),
            "win_rate": (
                sum(record.won for record in selected) / len(selected)
                if selected
                else 0.0
            ),
            "actor_hidden_state_norm": (
                float(np.mean(callback.actor_norms)) if callback.actor_norms else 0.0
            ),
            "critic_hidden_state_norm": (
                float(np.mean(callback.critic_norms)) if callback.critic_norms else 0.0
            ),
            "sequence_length_steps": self.config.bptt_sequence_steps,
            "sequence_duration_seconds": (
                self.config.bptt_sequence_steps
                * self.config.decision_interval_seconds
            ),
            "actor_lstm_gradient_norm": self._gradient_norm(
                getattr(policy, "lstm_actor", None)
            ),
            "critic_lstm_gradient_norm": self._gradient_norm(
                getattr(policy, "lstm_critic", None)
            ),
            "chronological_sequences": (
                len(buffer.last_sequence_indices)
                if isinstance(buffer, TruncatedRecurrentRolloutBuffer)
                else 0
            ),
            "runtime_seconds": time.perf_counter() - started,
            "actor_loss": optimizer_metrics.get("train/policy_gradient_loss", 0.0),
            "critic_loss": optimizer_metrics.get("train/value_loss", 0.0),
            "entropy_loss": optimizer_metrics.get("train/entropy_loss", 0.0),
            "approximate_kl": optimizer_metrics.get("train/approx_kl", 0.0),
            "clip_fraction": optimizer_metrics.get("train/clip_fraction", 0.0),
            "explained_variance": optimizer_metrics.get(
                "train/explained_variance", 0.0
            ),
            "learning_rate": optimizer_metrics.get(
                "train/learning_rate", self.config.learning_rate
            ),
            "optimizer_metrics": optimizer_metrics,
        }
        return summary

    def _evaluate(self, epoch: int) -> dict[str, Any]:
        assert self.model is not None
        results: dict[str, Any] = {}
        selected = self.pool.snapshots
        if len(selected) > 5:
            indices = np.linspace(0, len(selected) - 1, num=5, dtype=int)
            selected = [selected[index] for index in sorted(set(indices))]
        for index, snapshot in enumerate(selected):
            opponent = self._load_model(Path(snapshot.path))
            results[snapshot.opponent_id] = evaluate_self_play_models(
                self.model,
                opponent,
                rallies=self.config.self_play_eval_rallies,
                seed=self.config.seed * 1_000_000 + 500_000 + index * 10_000,
                deterministic=self.config.deterministic_evaluation,
                reset_position_jitter=self.config.start_position_jitter,
            )
        record = {"epoch": epoch, "opponents": results}
        self.evaluations.append(record)
        (self.output / "self_play_evaluation.json").write_text(
            json.dumps(self.evaluations, indent=2, sort_keys=True) + "\n"
        )
        self._save_evaluation_table()
        return record

    def _save_evaluation_table(self) -> None:
        rows: list[dict[str, Any]] = []
        for evaluation in self.evaluations:
            for opponent_id, result in evaluation["opponents"].items():
                rows.append(
                    {
                        "epoch": evaluation["epoch"],
                        "opponent_id": opponent_id,
                        "rallies": result["rallies"],
                        "wins": result["wins"],
                        "losses": result["losses"],
                        "draws": result["draws"],
                        "win_rate": result["win_rate"],
                        "timeout_rate": result["timeout_rate"],
                        "points_scored": result["points_scored"],
                        "points_conceded": result["points_conceded"],
                        "mean_rally_seconds": result["mean_rally_seconds"],
                        "successful_contacts": result["successful_contacts"],
                        "successful_passes": result["successful_passes"],
                        "successful_attacks": result["successful_attacks"],
                    }
                )
        if not rows:
            return
        with (self.output / "self_play_evaluation.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _save_tables(self) -> None:
        self.pool.save_metadata()
        with (self.output / "episodes.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            fieldnames = list(SelfPlayEpisodeRecord.__dataclass_fields__)
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(record.__dict__ for record in self.episodes)
        (self.output / "epoch_metrics.json").write_text(
            json.dumps(self.epoch_metrics, indent=2, sort_keys=True) + "\n"
        )
        scalar_rows: list[dict[str, Any]] = []
        for metric in self.epoch_metrics:
            row = {
                key: value
                for key, value in metric.items()
                if not isinstance(value, (dict, list, tuple))
            }
            row.update(metric.get("optimizer_metrics", {}))
            scalar_rows.append(row)
        if scalar_rows:
            fieldnames = list(dict.fromkeys(key for row in scalar_rows for key in row))
            with (self.output / "epoch_metrics.csv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(scalar_rows)

    def train(self) -> dict[str, Any]:
        self._prepare()
        assert self.model is not None
        if self.config.trajectory_plot_initial:
            self._save_trajectory(0)

        run_started = time.perf_counter()
        vector_env = make_paired_vector_env(
            self._opponent_factory,
            controlled_identity="ppo_a",
            n_envs=self.config.n_envs,
            seed=self.config.seed * 1_000_000,
            use_subprocess=False,
            reset_position_jitter=self.config.start_position_jitter,
            randomize_learner_side=self.config.randomize_learner_side,
        )
        try:
            self.model.set_env(vector_env)
            for epoch in range(1, self.config.training_epochs + 1):
                self._current_epoch = epoch
                epoch_started = time.perf_counter()
                callback = SelfPlayRolloutCallback(self, epoch)
                self.model.learn(
                    total_timesteps=self.config.rollout_size,
                    callback=callback,
                    reset_num_timesteps=False,
                    tb_log_name="main_ppo_lstm",
                    progress_bar=False,
                )
                self.epoch_metrics.append(
                    self._epoch_summary(epoch, callback, epoch_started)
                )

                if epoch % self.config.opponent_snapshot_interval == 0:
                    self.pool.save_snapshot(
                        self.model,
                        epoch=epoch,
                        training_steps=int(self.model.num_timesteps),
                        config=self.config.as_dict(),
                    )
                    self.model.save(
                        self.output / "checkpoints" / f"main_epoch_{epoch:04d}"
                    )
                if epoch % self.config.self_play_eval_interval == 0:
                    self._evaluate(epoch)
                if epoch % self.config.trajectory_plot_interval == 0:
                    self._save_trajectory(epoch)
                self._save_tables()
        finally:
            vector_env.close()

        final_epoch = self.config.training_epochs
        if (
            self.config.trajectory_plot_final
            and final_epoch % self.config.trajectory_plot_interval != 0
        ):
            self._save_trajectory(final_epoch)
        if (
            not self.pool.snapshots
            or self.pool.latest is None
            or self.pool.latest.epoch != final_epoch
        ):
            self.pool.save_snapshot(
                self.model,
                epoch=final_epoch,
                training_steps=int(self.model.num_timesteps),
                config=self.config.as_dict(),
            )
        self.model.save(self.output / "final_main")
        self._save_tables()
        result = {
            "output_directory": str(self.output),
            "training_epochs": final_epoch,
            "training_steps": int(self.model.num_timesteps),
            "runtime_seconds": time.perf_counter() - run_started,
            "main_policy_reset": False,
            "opponent_snapshots": len(self.pool.snapshots),
            "opponent_sample_counts": self.pool.sample_counts,
            "final_model": str(self.output / "final_main.zip"),
            "trajectory_directory": str(self.output / "trajectories"),
        }
        (self.output / "summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        return result
