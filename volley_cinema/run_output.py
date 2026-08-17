"""Persist each cinema invocation below ``volley_cinema/outputs``."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import json
from pathlib import Path
from typing import Any

import numpy as np

from volleyball_rl.geometry import Team

from . import params
from .simulation import VolleyballCinema


MODULE_DIRECTORY = Path(__file__).resolve().parent


def output_root() -> Path:
    """Return the configured output folder, constrained to this module."""
    configured = Path(params.RUN_OUTPUT_FOLDER)
    if configured.is_absolute() or ".." in configured.parts:
        raise ValueError(
            "RUN_OUTPUT_FOLDER must be relative and stay inside volley_cinema"
        )
    return MODULE_DIRECTORY / configured


def create_run_directory(seed: int, *, root: Path | None = None) -> Path:
    """Create a collision-safe timestamped folder for one invocation."""
    selected_root = output_root() if root is None else Path(root)
    selected_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime(params.RUN_DIRECTORY_TIMESTAMP_FORMAT)
    base_name = f"run_{timestamp}_seed_{seed}"
    candidate = selected_root / base_name
    suffix = 1
    while candidate.exists():
        candidate = selected_root / f"{base_name}_{suffix:03d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(_json_value(key)): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _parameter_snapshot() -> dict[str, Any]:
    return {
        name: _json_value(value)
        for name, value in vars(params).items()
        if name.isupper() and not name.startswith("_")
    }


def save_run(simulation: VolleyballCinema, run_directory: Path) -> dict[str, Path]:
    """Write summary, ordered events, and exact tunable parameters."""
    run_directory = Path(run_directory)
    run_directory.mkdir(parents=True, exist_ok=True)
    rally = simulation.rally
    summary = {
        "seed": simulation.seed,
        "smart_defence": simulation.smart_defence,
        "simulated_seconds": round(simulation.time, 9),
        "phase": rally.phase.value,
        "score": {Team.A.value: rally.score[Team.A], Team.B.value: rally.score[Team.B]},
        "completed_attacks": rally.completed_attacks,
        "started_rallies": rally.started_rallies,
        "successful_receives": rally.successful_receives,
        "event_count": len(rally.event_log),
        "area_coverage": simulation.coverage.report_all(),
        "players": {
            player.player_id: {
                "team": player.team.value,
                "reach_profile": player.reach_profile.value,
                "contact_distance_good": player.contact_distance_good,
                "contact_distance_fail": player.contact_distance_fail,
                "default_position": player.default_position.tolist(),
                "final_position": player.position.tolist(),
                "target_position": player.target_position.tolist(),
            }
            for players in simulation.players.values()
            for player in players
        },
    }
    paths = {
        "summary": run_directory / params.RUN_SUMMARY_FILENAME,
        "events": run_directory / params.RUN_EVENT_LOG_FILENAME,
        "params": run_directory / params.RUN_PARAMETER_SNAPSHOT_FILENAME,
    }
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    paths["params"].write_text(
        json.dumps(_parameter_snapshot(), indent=2) + "\n", encoding="utf-8"
    )
    with paths["events"].open("w", encoding="utf-8") as stream:
        for event in rally.event_log:
            stream.write(json.dumps(_json_value(event), sort_keys=True) + "\n")
    return paths
