"""Validated, serializable configuration for PPO and recurrent self-play."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

from volleyball_rl import params


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = params.PPO_LEARNING_RATE
    n_steps: int = params.PPO_N_STEPS
    batch_size: int = params.PPO_BATCH_SIZE
    n_epochs: int = params.PPO_N_EPOCHS
    gamma: float = params.PPO_GAMMA
    gae_lambda: float = params.PPO_GAE_LAMBDA
    clip_range: float = params.PPO_CLIP_RANGE
    ent_coef: float = params.PPO_ENT_COEF
    vf_coef: float = params.PPO_VF_COEF
    max_grad_norm: float = params.PPO_MAX_GRAD_NORM
    n_envs: int = params.PPO_N_ENVS
    total_timesteps: int = params.PPO_TOTAL_TIMESTEPS
    seed: int = params.PPO_SEED
    alternating_block_steps: int = params.PPO_ALTERNATING_BLOCK_STEPS
    decision_interval_seconds: float = params.PPO_DECISION_INTERVAL_SECONDS
    network_arch: tuple[int, ...] = params.PPO_NETWORK_ARCH
    evaluation_rallies: int = params.PPO_EVALUATION_RALLIES
    scripted_evaluation_rallies: int = params.PPO_SCRIPTED_EVALUATION_RALLIES
    checkpoint_every_rounds: int = params.PPO_CHECKPOINT_EVERY_ROUNDS
    start_position_jitter: float = params.PPO_START_POSITION_JITTER
    continuation_rounds: int | None = None
    resume_pair: Path | None = None
    reference_pairs: tuple[Path, ...] = ()
    earlier_reference_limit: int = params.PPO_EARLIER_REFERENCE_LIMIT
    collapse_score_rate: float = params.PPO_COLLAPSE_SCORE_RATE
    collapse_evaluations: int = params.PPO_COLLAPSE_EVALUATIONS
    output_root: Path = Path("training_runs/volleyball_self_play")
    device: str = "auto"
    deterministic_evaluation: bool = True
    use_lstm: bool = params.USE_LSTM
    use_self_play: bool = params.USE_SELF_PLAY
    legacy_paired_mode: bool = False
    lstm_hidden_size: int = params.LSTM_HIDDEN_SIZE
    lstm_num_layers: int = params.LSTM_NUM_LAYERS
    actor_encoder_size: int = params.ACTOR_ENCODER_SIZE
    critic_encoder_size: int = params.CRITIC_ENCODER_SIZE
    actor_hidden_sizes: tuple[int, ...] = params.ACTOR_HIDDEN_SIZES
    critic_hidden_sizes: tuple[int, ...] = params.CRITIC_HIDDEN_SIZES
    history_seconds: float = params.PPO_HISTORY_SECONDS
    bptt_seconds: float = params.PPO_BPTT_SECONDS
    opponent_snapshot_interval: int = params.OPPONENT_SNAPSHOT_INTERVAL
    max_opponent_snapshots: int = params.MAX_OPPONENT_SNAPSHOTS
    opponent_prob_latest: float = params.OPPONENT_PROB_LATEST
    opponent_prob_historical: float = params.OPPONENT_PROB_HISTORICAL
    opponent_prob_current: float = params.OPPONENT_PROB_CURRENT
    opponent_prob_random: float = params.OPPONENT_PROB_RANDOM
    randomize_learner_side: bool = params.RANDOMIZE_LEARNER_SIDE
    self_play_eval_interval: int = params.SELF_PLAY_EVAL_INTERVAL
    self_play_eval_rallies: int = params.SELF_PLAY_EVAL_RALLIES
    trajectory_plot_interval: int = params.TRAJECTORY_PLOT_INTERVAL
    trajectory_plot_initial: bool = params.TRAJECTORY_PLOT_INITIAL
    trajectory_plot_final: bool = params.TRAJECTORY_PLOT_FINAL
    trajectory_evaluation_deterministic: bool = (
        params.TRAJECTORY_EVALUATION_DETERMINISTIC
    )
    trajectory_eval_opponent: str = params.TRAJECTORY_EVAL_OPPONENT

    def __post_init__(self) -> None:
        positive_ints = {
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "n_envs": self.n_envs,
            "total_timesteps": self.total_timesteps,
            "alternating_block_steps": self.alternating_block_steps,
            "evaluation_rallies": self.evaluation_rallies,
            "scripted_evaluation_rallies": self.scripted_evaluation_rallies,
            "checkpoint_every_rounds": self.checkpoint_every_rounds,
            "earlier_reference_limit": self.earlier_reference_limit,
            "collapse_evaluations": self.collapse_evaluations,
            "lstm_hidden_size": self.lstm_hidden_size,
            "lstm_num_layers": self.lstm_num_layers,
            "actor_encoder_size": self.actor_encoder_size,
            "critic_encoder_size": self.critic_encoder_size,
            "opponent_snapshot_interval": self.opponent_snapshot_interval,
            "max_opponent_snapshots": self.max_opponent_snapshots,
            "self_play_eval_interval": self.self_play_eval_interval,
            "self_play_eval_rallies": self.self_play_eval_rallies,
            "trajectory_plot_interval": self.trajectory_plot_interval,
        }
        for name, value in positive_ints.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.history_seconds <= 0.0 or self.bptt_seconds <= 0.0:
            raise ValueError("history_seconds and bptt_seconds must be positive")
        if self.continuation_rounds is not None and self.continuation_rounds <= 0:
            raise ValueError("continuation_rounds must be positive when specified")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must be in (0, 1]")
        if self.clip_range <= 0.0:
            raise ValueError("clip_range must be positive")
        if self.ent_coef < 0.0 or self.vf_coef < 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("loss coefficients and max_grad_norm are invalid")
        if self.start_position_jitter < 0.0:
            raise ValueError("start_position_jitter cannot be negative")
        if not 0.0 <= self.collapse_score_rate <= 1.0:
            raise ValueError("collapse_score_rate must be in [0, 1]")
        if self.evaluation_rallies % 4 != 0:
            raise ValueError("evaluation_rallies must be divisible by four")
        if self.scripted_evaluation_rallies % 4 != 0:
            raise ValueError("scripted_evaluation_rallies must be divisible by four")
        rollout_size = self.n_steps * self.n_envs
        if self.legacy_paired_mode and self.alternating_block_steps % rollout_size != 0:
            raise ValueError(
                "alternating_block_steps must be divisible by n_steps * n_envs"
            )
        if rollout_size % self.batch_size != 0:
            raise ValueError("batch_size must divide n_steps * n_envs")
        if not self.legacy_paired_mode and self.total_timesteps % rollout_size != 0:
            raise ValueError(
                "single-policy total_timesteps must be divisible by n_steps * n_envs"
            )
        paired_round_budget = 2 * self.alternating_block_steps
        if self.legacy_paired_mode and self.total_timesteps % paired_round_budget != 0:
            raise ValueError(
                "total_timesteps is the combined A+B budget and must be divisible "
                "by 2 * alternating_block_steps"
            )
        if self.legacy_paired_mode and self.paired_rounds % self.checkpoint_every_rounds != 0:
            raise ValueError(
                "checkpoint_every_rounds must divide the number of paired rounds so "
                "the final balanced pair is evaluated and checkpointed"
            )
        if self.legacy_paired_mode and self.checkpoint_every_rounds != 1:
            raise ValueError("Every paired round must be evaluated and checkpointed")
        if self.decision_interval_seconds != params.PPO_DECISION_INTERVAL_SECONDS:
            raise ValueError("Training decision interval must match the Gym interface")
        if not self.network_arch or any(width <= 0 for width in self.network_arch):
            raise ValueError("network_arch must contain positive layer widths")
        if any(
            width <= 0
            for width in (
                self.lstm_hidden_size,
                self.lstm_num_layers,
                self.actor_encoder_size,
                self.critic_encoder_size,
            )
        ):
            raise ValueError("Recurrent encoder/LSTM sizes must be positive")
        if self.actor_encoder_size != self.critic_encoder_size:
            raise ValueError(
                "sb3-contrib recurrent PPO requires equal actor/critic encoder widths"
            )
        if not self.actor_hidden_sizes or not self.critic_hidden_sizes:
            raise ValueError("Actor and critic hidden sizes cannot be empty")
        if any(width <= 0 for width in (*self.actor_hidden_sizes, *self.critic_hidden_sizes)):
            raise ValueError("Actor and critic hidden sizes must be positive")
        probabilities = self.opponent_sampling
        if any(value < 0.0 for value in probabilities.values()):
            raise ValueError("Opponent probabilities cannot be negative")
        if not abs(sum(probabilities.values()) - 1.0) <= 1e-9:
            raise ValueError("Opponent probabilities must sum to 1.0")
        if self.self_play_eval_rallies <= 0 or self.self_play_eval_rallies % 4 != 0:
            raise ValueError("self_play_eval_rallies must be positive and divisible by 4")
        if self.trajectory_eval_opponent not in {
            "fixed_baseline",
            "latest_snapshot",
        }:
            raise ValueError("Unsupported trajectory_eval_opponent")

    @property
    def rollout_size(self) -> int:
        return self.n_steps * self.n_envs

    @property
    def paired_rounds(self) -> int:
        if not self.legacy_paired_mode:
            return 0
        if self.continuation_rounds is not None:
            return self.continuation_rounds
        return self.total_timesteps // (2 * self.alternating_block_steps)

    @property
    def training_epochs(self) -> int:
        return self.total_timesteps // self.rollout_size

    @property
    def history_physics_steps(self) -> int:
        return round(self.history_seconds / params.SIM_DT)

    @property
    def bptt_physics_steps(self) -> int:
        return round(self.bptt_seconds / params.SIM_DT)

    @property
    def bptt_sequence_steps(self) -> int:
        return max(1, round(self.bptt_seconds / self.decision_interval_seconds))

    @property
    def opponent_sampling(self) -> dict[str, float]:
        return {
            "latest_snapshot": self.opponent_prob_latest,
            "historical_snapshot": self.opponent_prob_historical,
            "current_policy": self.opponent_prob_current,
            "random_policy": self.opponent_prob_random,
        }

    @property
    def timesteps_per_policy(self) -> int:
        if not self.legacy_paired_mode:
            return self.total_timesteps
        return self.paired_rounds * self.alternating_block_steps

    @property
    def effective_total_timesteps(self) -> int:
        if not self.legacy_paired_mode:
            return self.total_timesteps
        return 2 * self.timesteps_per_policy

    @property
    def output_directory(self) -> Path:
        return self.output_root / f"seed_{self.seed:03d}"

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["output_root"] = str(self.output_root)
        result["resume_pair"] = (
            None if self.resume_pair is None else str(self.resume_pair)
        )
        result["reference_pairs"] = [str(path) for path in self.reference_pairs]
        result["network_arch"] = list(self.network_arch)
        result["actor_hidden_sizes"] = list(self.actor_hidden_sizes)
        result["critic_hidden_sizes"] = list(self.critic_hidden_sizes)
        result["rollout_size"] = self.rollout_size
        result["paired_rounds"] = self.paired_rounds
        result["timesteps_per_policy"] = self.timesteps_per_policy
        result["effective_total_timesteps"] = self.effective_total_timesteps
        result["training_epochs"] = self.training_epochs
        result["history_physics_steps"] = self.history_physics_steps
        result["bptt_physics_steps"] = self.bptt_physics_steps
        result["bptt_sequence_steps"] = self.bptt_sequence_steps
        result["opponent_sampling"] = self.opponent_sampling
        return result

    def save(self, path: str | Path) -> Path:
        selected = Path(path)
        selected.parent.mkdir(parents=True, exist_ok=True)
        selected.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n")
        return selected

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        values = json.loads(Path(path).read_text())
        if "legacy_paired_mode" not in values:
            values["legacy_paired_mode"] = not values.get("use_self_play", True)
        for derived in (
            "rollout_size",
            "paired_rounds",
            "timesteps_per_policy",
            "effective_total_timesteps",
            "training_epochs",
            "history_physics_steps",
            "bptt_physics_steps",
            "bptt_sequence_steps",
            "opponent_sampling",
        ):
            values.pop(derived, None)
        values["output_root"] = Path(values["output_root"])
        values["resume_pair"] = (
            None if values.get("resume_pair") is None else Path(values["resume_pair"])
        )
        values["reference_pairs"] = tuple(
            Path(selected) for selected in values.get("reference_pairs", ())
        )
        values["network_arch"] = tuple(values["network_arch"])
        values["actor_hidden_sizes"] = tuple(
            values.get("actor_hidden_sizes", params.ACTOR_HIDDEN_SIZES)
        )
        values["critic_hidden_sizes"] = tuple(
            values.get("critic_hidden_sizes", params.CRITIC_HIDDEN_SIZES)
        )
        return cls(**values)
