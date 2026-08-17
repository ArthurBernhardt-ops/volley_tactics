"""Episode metrics, TensorBoard records, CSV output, and training figures."""

# ruff: noqa: E402 -- select a process-local headless backend before pyplot import

from __future__ import annotations

import csv
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_MATPLOTLIB_CACHE = Path(tempfile.gettempdir()) / "volleyball_rl_matplotlib"
_MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MATPLOTLIB_CACHE))

import matplotlib
import numpy as np
from numpy.typing import NDArray
from stable_baselines3.common.callbacks import BaseCallback

from volleyball_rl import params
from volleyball_rl.paired_match import PPOIdentity
from volleyball_rl.training.diagnostics import matrix_rows

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class EpisodeRecord:
    identity: PPOIdentity
    paired_round: int
    block_index: int
    episode_reward: float
    scored: int
    conceded: int
    timeout: int
    rally_seconds: float
    successful_contacts: float
    scoring_reward: float
    contact_reward: float
    conceded_penalty: float
    physical_team: str
    initially_receiving: int
    termination_reason: str


class TrainingMetrics:
    def __init__(self) -> None:
        self.episodes: list[EpisodeRecord] = []

    def append(self, record: EpisodeRecord) -> None:
        self.episodes.append(record)

    def save_csv(self, path: str | Path) -> Path:
        selected = Path(path)
        selected.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(EpisodeRecord.__dataclass_fields__)
        with selected.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(asdict(record) for record in self.episodes)
        return selected

    def round_summary(self, paired_round: int) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for identity in ("ppo_a", "ppo_b"):
            selected = [
                record
                for record in self.episodes
                if record.paired_round == paired_round and record.identity == identity
            ]
            episodes = len(selected)
            side_receive: dict[str, dict[str, float | int]] = {}
            for side in ("A", "B"):
                for initially_receiving in (0, 1):
                    subset = [
                        record
                        for record in selected
                        if record.physical_team == side
                        and record.initially_receiving == initially_receiving
                    ]
                    side_receive[
                        f"side_{side}|initially_receiving_{initially_receiving}"
                    ] = {
                        "episodes": len(subset),
                        "score_rate": (
                            sum(record.scored for record in subset) / len(subset)
                            if subset
                            else 0.0
                        ),
                    }
            result[identity] = {
                "episodes": episodes,
                "mean_episode_reward": (
                    sum(record.episode_reward for record in selected) / episodes
                    if episodes
                    else 0.0
                ),
                "score_rate": (
                    sum(record.scored for record in selected) / episodes
                    if episodes
                    else 0.0
                ),
                "reward_components": {
                    "scoring_sum": sum(record.scoring_reward for record in selected),
                    "conceded_sum": sum(record.conceded_penalty for record in selected),
                    "contact_sum": sum(record.contact_reward for record in selected),
                    "scoring_mean": (
                        sum(record.scoring_reward for record in selected) / episodes
                        if episodes
                        else 0.0
                    ),
                    "conceded_mean": (
                        sum(record.conceded_penalty for record in selected) / episodes
                        if episodes
                        else 0.0
                    ),
                    "contact_mean": (
                        sum(record.contact_reward for record in selected) / episodes
                        if episodes
                        else 0.0
                    ),
                },
                "side_initial_receive_splits": side_receive,
            }
        return result


class PairedMetricsCallback(BaseCallback):
    """Collect terminal metrics while SB3 logs optimizer statistics normally."""

    def __init__(
        self,
        metrics: TrainingMetrics,
        *,
        identity: PPOIdentity,
        paired_round: int,
        block_index: int,
    ) -> None:
        super().__init__(verbose=0)
        self.metrics = metrics
        self.identity = identity
        self.paired_round = paired_round
        self.block_index = block_index
        self._returns: NDArray[np.float64] | None = None

    def _on_training_start(self) -> None:
        self._returns = np.zeros(self.training_env.num_envs, dtype=np.float64)

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals["rewards"], dtype=np.float64)
        dones = np.asarray(self.locals["dones"], dtype=bool)
        infos: list[dict[str, Any]] = self.locals["infos"]
        assert self._returns is not None
        self._returns += rewards
        for index, done in enumerate(dones):
            if not done:
                continue
            info = infos[index]
            components = info.get("reward_components", {})
            scoring = float(components.get("scoring", 0.0))
            contact = float(components.get("successful_contact", 0.0))
            conceded = float(components.get("conceded", 0.0))
            reason = str(info.get("termination_reason", "unknown"))
            timeout = int(reason in {"max_rally_seconds", "max_rally_steps"})
            successful_contacts = contact / params.REWARD_SUCCESSFUL_CONTACT
            initially_receiving = int(
                info.get("initial_receiving_identity") == self.identity
            )
            record = EpisodeRecord(
                identity=self.identity,
                paired_round=self.paired_round,
                block_index=self.block_index,
                episode_reward=float(self._returns[index]),
                scored=int(scoring > 0.0),
                conceded=int(conceded < 0.0),
                timeout=timeout,
                rally_seconds=float(info.get("simulator_time", 0.0)),
                successful_contacts=successful_contacts,
                scoring_reward=scoring,
                contact_reward=contact,
                conceded_penalty=conceded,
                physical_team=str(info.get("physical_team", "?")),
                initially_receiving=initially_receiving,
                termination_reason=reason,
            )
            self.metrics.append(record)
            prefix = f"paired/{self.identity}"
            self.logger.record_mean(f"{prefix}/episode_reward", record.episode_reward)
            self.logger.record_mean(f"{prefix}/score_rate", record.scored)
            self.logger.record_mean(f"{prefix}/timeout_rate", record.timeout)
            self.logger.record_mean(f"{prefix}/rally_seconds", record.rally_seconds)
            self.logger.record_mean(
                f"{prefix}/successful_contacts", record.successful_contacts
            )
            self.logger.record_mean(
                f"{prefix}/successful_contact_rate",
                float(record.successful_contacts > 0.0),
            )
            self.logger.record_mean(f"{prefix}/scoring_reward", scoring)
            self.logger.record_mean(f"{prefix}/contact_reward", contact)
            self.logger.record_mean(f"{prefix}/conceded_penalty", conceded)
            self.logger.record_mean(
                f"{prefix}/score_initially_receiving_{initially_receiving}",
                record.scored,
            )
            self.logger.record_mean(
                f"{prefix}/score_side_{record.physical_team}", record.scored
            )
            self._returns[index] = 0.0
        return True


def _rolling_mean(values: list[float], window: int = 50) -> NDArray[np.float64]:
    if not values:
        return np.array([], dtype=np.float64)
    selected = min(window, len(values))
    kernel = np.ones(selected, dtype=np.float64) / selected
    return np.convolve(np.asarray(values, dtype=np.float64), kernel, mode="valid")


def generate_training_figures(
    output_directory: str | Path,
    metrics: TrainingMetrics,
    evaluations: list[dict[str, Any]],
) -> dict[str, Path]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for identity in ("ppo_a", "ppo_b"):
        rewards = [
            record.episode_reward
            for record in metrics.episodes
            if record.identity == identity
        ]
        rolling = _rolling_mean(rewards)
        axis.plot(np.arange(len(rolling)), rolling, label=identity)
    axis.set(
        title="Paired PPO episode reward", xlabel="rolling episode", ylabel="reward"
    )
    axis.grid(alpha=0.25)
    axis.legend()
    paths["training_curves"] = output / "training_curves.png"
    figure.savefig(paths["training_curves"], dpi=160, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    rounds = [entry["paired_round"] for entry in evaluations]
    axis.plot(
        rounds,
        [entry["paired"]["ppo_a_score_rate"] for entry in evaluations],
        marker="o",
        label="PPO-A",
    )
    axis.plot(
        rounds,
        [entry["paired"]["ppo_b_score_rate"] for entry in evaluations],
        marker="o",
        label="PPO-B",
    )
    axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
    axis.set(
        title="Fixed-seed paired score rate", xlabel="paired round", ylabel="score rate"
    )
    axis.set_ylim(0.0, 1.0)
    axis.grid(alpha=0.25)
    axis.legend()
    paths["paired_score_rate"] = output / "paired_score_rate.png"
    figure.savefig(paths["paired_score_rate"], dpi=160, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 4.8))
    if evaluations:
        latest = evaluations[-1].get("scripted", {})
        labels: list[str] = []
        values: list[float] = []
        for identity in ("ppo_a", "ppo_b"):
            for baseline in ("random", "chaser", "tactical"):
                key = f"{identity}_vs_{baseline}"
                if key in latest:
                    labels.append(key)
                    values.append(float(latest[key]["ppo_score_rate"]))
        axis.bar(
            labels,
            values,
            color=[
                "tab:blue" if label.startswith("ppo_a") else "tab:orange"
                for label in labels
            ],
        )
    axis.set(title="Scripted evaluation only", ylabel="PPO score rate")
    axis.set_ylim(0.0, 1.0)
    axis.tick_params(axis="x", rotation=30)
    axis.grid(axis="y", alpha=0.25)
    paths["evaluation_win_rate_by_policy"] = (
        output / "evaluation_win_rate_by_policy.png"
    )
    figure.savefig(paths["evaluation_win_rate_by_policy"], dpi=160, bbox_inches="tight")
    plt.close(figure)
    return paths


def save_evaluation_summary(
    path: str | Path, evaluations: list[dict[str, Any]]
) -> Path:
    selected = Path(path)
    selected.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in evaluations:
        paired = entry["paired"]
        row: dict[str, object] = {
            "paired_round": entry["paired_round"],
            "ppo_a_timesteps": entry["ppo_a_timesteps"],
            "ppo_b_timesteps": entry["ppo_b_timesteps"],
            "ppo_a_score_rate": paired["ppo_a_score_rate"],
            "ppo_b_score_rate": paired["ppo_b_score_rate"],
            "timeout_rate": paired["timeout_rate"],
            "mean_rally_seconds": paired["mean_rally_seconds"],
            "selection_score": entry["selection_score"],
        }
        for name, result in entry.get("scripted", {}).items():
            row[f"{name}_score_rate"] = result["ppo_score_rate"]
        for name, value in entry.get("robustness_components", {}).items():
            row[name] = value
        row["exploit_flags"] = ";".join(
            flag["name"] for flag in entry.get("exploit_diagnostics", [])
        )
        rows.append(row)
    fieldnames = sorted({key for row in rows for key in row})
    with selected.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return selected


def save_evaluation_matrices(
    output_directory: str | Path, evaluations: list[dict[str, Any]]
) -> dict[str, Path]:
    """Write wide score/timeout CSV matrices and a paired heatmap figure."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    flattened = [row for evaluation in evaluations for row in matrix_rows(evaluation)]
    row_names = sorted(
        {
            f"round_{int(row['paired_round']):04d}/{row['focal_policy']}"
            for row in flattened
        }
    )
    opponents = sorted({str(row["opponent"]) for row in flattened})
    lookup = {
        (
            f"round_{int(row['paired_round']):04d}/{row['focal_policy']}",
            str(row["opponent"]),
        ): row
        for row in flattened
    }
    paths: dict[str, Path] = {}
    for metric in ("score_rate", "timeout_rate"):
        path = output / f"{metric}_matrix.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["pair_policy", *opponents])
            writer.writeheader()
            for row_name in row_names:
                writer.writerow(
                    {
                        "pair_policy": row_name,
                        **{
                            opponent: (
                                lookup[(row_name, opponent)][metric]
                                if (row_name, opponent) in lookup
                                else ""
                            )
                            for opponent in opponents
                        },
                    }
                )
        paths[metric] = path

    figure, axes = plt.subplots(1, 2, figsize=(max(10, len(opponents) * 1.2), 6))
    for axis, metric, title in zip(
        axes,
        ("score_rate", "timeout_rate"),
        ("Score-rate matrix", "Timeout-rate matrix"),
        strict=True,
    ):
        values = np.full((len(row_names), len(opponents)), np.nan, dtype=np.float64)
        for row_index, row_name in enumerate(row_names):
            for column_index, opponent in enumerate(opponents):
                record = lookup.get((row_name, opponent))
                if record is not None:
                    values[row_index, column_index] = float(record[metric])
        image = axis.imshow(values, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        axis.set_title(title)
        axis.set_xticks(range(len(opponents)), opponents, rotation=45, ha="right")
        axis.set_yticks(range(len(row_names)), row_names)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    paths["plot"] = output / "score_rate_timeout_matrix.png"
    figure.savefig(paths["plot"], dpi=160, bbox_inches="tight")
    plt.close(figure)
    return paths
