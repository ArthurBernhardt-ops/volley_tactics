"""Historical opponent snapshots, sampling, pruning, and performance metadata."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class OpponentAdapter(Protocol):
    opponent_id: str
    opponent_type: str
    opponent_snapshot_epoch: int | None

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> np.ndarray: ...

    def reset(self, seed: int | None = None) -> None: ...


@dataclass(frozen=True)
class OpponentSelection:
    opponent_id: str
    opponent_type: str
    path: Path | None = None
    snapshot_epoch: int | None = None


@dataclass
class OpponentPerformance:
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    points_scored: int = 0
    points_conceded: int = 0
    total_rally_seconds: float = 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def mean_rally_seconds(self) -> float:
        return self.total_rally_seconds / self.games if self.games else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            **asdict(self),
            "win_rate": self.win_rate,
            "mean_rally_seconds": self.mean_rally_seconds,
        }


@dataclass
class SnapshotRecord:
    opponent_id: str
    epoch: int
    path: str
    training_steps: int
    config: dict[str, Any] = field(default_factory=dict)


class OpponentPool:
    """Persistent historical pool with representative age-stratified pruning."""

    def __init__(
        self,
        directory: str | Path,
        *,
        max_snapshots: int,
        sampling_probabilities: dict[str, float],
        seed: int,
    ) -> None:
        if max_snapshots <= 0:
            raise ValueError("max_snapshots must be positive")
        if set(sampling_probabilities) != {
            "latest_snapshot",
            "historical_snapshot",
            "current_policy",
            "random_policy",
        }:
            raise ValueError("Opponent sampling categories are incomplete")
        if not np.isclose(sum(sampling_probabilities.values()), 1.0):
            raise ValueError("Opponent probabilities must sum to one")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.directory / "pool_metadata.json"
        self.max_snapshots = int(max_snapshots)
        self.sampling_probabilities = dict(sampling_probabilities)
        self.rng = np.random.default_rng(seed)
        self.snapshots: list[SnapshotRecord] = []
        self.performance: dict[str, OpponentPerformance] = {}
        self.sample_counts: dict[str, int] = {
            name: 0 for name in self.sampling_probabilities
        }
        self._load_metadata()

    def _load_metadata(self) -> None:
        if not self.metadata_path.exists():
            return
        payload = json.loads(self.metadata_path.read_text())
        self.snapshots = [SnapshotRecord(**entry) for entry in payload.get("snapshots", [])]
        self.performance = {
            name: OpponentPerformance(
                **{
                    key: value
                    for key, value in entry.items()
                    if key in OpponentPerformance.__dataclass_fields__
                }
            )
            for name, entry in payload.get("performance", {}).items()
        }
        self.sample_counts.update(payload.get("sample_counts", {}))

    def save_metadata(self) -> None:
        payload = {
            "sampling_probabilities": self.sampling_probabilities,
            "sample_counts": self.sample_counts,
            "snapshots": [asdict(record) for record in self.snapshots],
            "performance": {
                name: record.as_dict() for name, record in self.performance.items()
            },
        }
        self.metadata_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )

    @property
    def latest(self) -> SnapshotRecord | None:
        return max(self.snapshots, key=lambda record: record.epoch, default=None)

    def save_snapshot(
        self,
        model: Any,
        *,
        epoch: int,
        training_steps: int,
        config: dict[str, Any],
    ) -> SnapshotRecord:
        opponent_id = f"snapshot_epoch_{epoch:04d}"
        path = self.directory / opponent_id
        model.save(path)
        record = SnapshotRecord(
            opponent_id=opponent_id,
            epoch=int(epoch),
            path=str(path.with_suffix(".zip").resolve()),
            training_steps=int(training_steps),
            config=config,
        )
        self.snapshots = [
            existing
            for existing in self.snapshots
            if existing.opponent_id != opponent_id
        ]
        self.snapshots.append(record)
        self.snapshots.sort(key=lambda item: item.epoch)
        self.performance.setdefault(opponent_id, OpponentPerformance())
        self.prune_pool()
        self.save_metadata()
        return record

    def prune_pool(self) -> None:
        if len(self.snapshots) <= self.max_snapshots:
            return
        # Evenly spaced historical representatives plus the dense recent tail.
        recent_count = max(1, self.max_snapshots // 2)
        recent = self.snapshots[-recent_count:]
        older = self.snapshots[:-recent_count]
        older_slots = self.max_snapshots - len(recent)
        selected_indices = np.linspace(
            0, len(older) - 1, num=older_slots, dtype=int
        )
        retained = [older[index] for index in sorted(set(selected_indices))]
        retained_ids = {record.opponent_id for record in (*retained, *recent)}
        for record in self.snapshots:
            if record.opponent_id in retained_ids:
                continue
            path = Path(record.path)
            if path.exists():
                path.unlink()
        self.snapshots = sorted([*retained, *recent], key=lambda item: item.epoch)

    def sample_opponent(self, *, current_epoch: int) -> OpponentSelection:
        categories = tuple(self.sampling_probabilities)
        probabilities = tuple(self.sampling_probabilities.values())
        selected = str(self.rng.choice(categories, p=probabilities))
        self.sample_counts[selected] += 1

        latest = self.latest
        historical = self.snapshots[:-1]
        if selected == "latest_snapshot" and latest is not None:
            return OpponentSelection(
                latest.opponent_id,
                selected,
                Path(latest.path),
                latest.epoch,
            )
        if selected == "historical_snapshot" and historical:
            record = historical[int(self.rng.integers(0, len(historical)))]
            return OpponentSelection(
                record.opponent_id,
                selected,
                Path(record.path),
                record.epoch,
            )
        if selected == "random_policy":
            return OpponentSelection(
                f"random_epoch_{current_epoch:04d}_{self.sample_counts[selected]:06d}",
                selected,
            )
        # Before snapshots exist, latest/historical cleanly fall back to a
        # frozen current-policy mirror while preserving the sampled count.
        return OpponentSelection(
            f"current_epoch_{current_epoch:04d}",
            "current_policy",
            snapshot_epoch=current_epoch,
        )

    def record_result(
        self,
        opponent_id: str,
        *,
        won: bool,
        lost: bool,
        draw: bool,
        points_scored: int,
        points_conceded: int,
        rally_seconds: float,
    ) -> None:
        record = self.performance.setdefault(opponent_id, OpponentPerformance())
        record.games += 1
        record.wins += int(won)
        record.losses += int(lost)
        record.draws += int(draw)
        record.points_scored += int(points_scored)
        record.points_conceded += int(points_conceded)
        record.total_rally_seconds += float(rally_seconds)


class EpisodeOpponentAdapter:
    """Select one frozen opponent per episode and own its private RNN state."""

    def __init__(
        self,
        selector: Callable[[int], tuple[OpponentSelection, OpponentAdapter]],
    ) -> None:
        self.selector = selector
        self.current: OpponentAdapter | None = None
        self.selection: OpponentSelection | None = None

    def reset(self, seed: int | None = None) -> None:
        selected_seed = 0 if seed is None else int(seed)
        self.selection, self.current = self.selector(selected_seed)
        self.current.reset(selected_seed)

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> np.ndarray:
        if self.current is None:
            raise RuntimeError("Opponent adapter must be reset before prediction")
        return self.current.predict(observation, deterministic=deterministic)

    @property
    def opponent_id(self) -> str:
        return "unselected" if self.selection is None else self.selection.opponent_id

    @property
    def opponent_type(self) -> str:
        return "unselected" if self.selection is None else self.selection.opponent_type

    @property
    def opponent_snapshot_epoch(self) -> int | None:
        return None if self.selection is None else self.selection.snapshot_epoch
