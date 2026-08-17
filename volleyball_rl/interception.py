"""Legal low-level interception assistance for an incoming tactical ball."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from volleyball_rl.player import Player, directional_velocity_limit


@dataclass(frozen=True)
class InterceptionAssignment:
    """One receiver locked to one ball flight."""

    flight_id: int
    player_id: str
    target: NDArray[np.float64]
    initial_distance: float
    estimated_travel_time: float


def estimated_travel_time(player: Player, target: NDArray[np.float64]) -> float:
    """Estimate straight-line travel time under the directional speed envelope."""

    displacement = np.asarray(target, dtype=np.float64) - player.position
    distance = float(np.linalg.norm(displacement))
    if distance <= 1e-12:
        return 0.0
    local_direction = player.global_to_local(displacement)
    speed = directional_velocity_limit(local_direction, player.capabilities)
    return distance / speed if speed > 0.0 else float("inf")


def movement_toward_interception(
    player: Player,
    target: NDArray[np.float64],
    *,
    dt: float,
) -> NDArray[np.float32]:
    """Return a bounded local request that approaches without overshooting."""

    displacement = np.asarray(target, dtype=np.float64) - player.position
    distance = float(np.linalg.norm(displacement))
    if distance <= 1e-12:
        return np.zeros(2, dtype=np.float32)
    local_direction = player.global_to_local(displacement)
    local_unit = local_direction / float(np.linalg.norm(local_direction))
    speed = directional_velocity_limit(local_unit, player.capabilities)
    magnitude = min(1.0, distance / (speed * dt)) if speed > 0.0 else 0.0
    return np.asarray(local_unit * magnitude, dtype=np.float32)
