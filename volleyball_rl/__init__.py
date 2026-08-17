"""Continuous 3v3 volleyball geometry and deterministic rally simulator.

Public objects are loaded lazily.  This keeps generic geometry and movement
utilities usable without importing optional Gym/PettingZoo or training-time
dependencies, while preserving the package's existing public API.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_PUBLIC_IMPORTS = {
    "Ball": ("volleyball_rl.ball", "Ball"),
    "BallActionType": ("volleyball_rl.ball", "BallActionType"),
    "PairedTeamMatch": ("volleyball_rl.paired_match", "PairedTeamMatch"),
    "Player": ("volleyball_rl.player", "Player"),
    "PlayerCapabilities": ("volleyball_rl.player", "PlayerCapabilities"),
    "RallyState": ("volleyball_rl.rally", "RallyState"),
    "Team": ("volleyball_rl.geometry", "Team"),
    "Volleyball3v3Env": ("volleyball_rl.environment", "Volleyball3v3Env"),
    "Volleyball3v3TeamEnv": ("volleyball_rl.gym_env", "Volleyball3v3TeamEnv"),
    "parallel_env": ("volleyball_rl.environment", "parallel_env"),
}

__all__ = list(_PUBLIC_IMPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _PUBLIC_IMPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
