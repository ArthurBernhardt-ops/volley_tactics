"""Low-level continuous target-following movement."""

from __future__ import annotations

import numpy as np

from volleyball_rl.geometry import (
    Team,
    global_to_local,
    local_to_global,
    normalize_direction,
)
from volleyball_rl.player import PlayerCapabilities, directional_velocity_limit

from . import params
from .models import CinemaPlayer


class MovementController:
    """Move players toward assigned targets with the reused directional envelope."""

    def __init__(self) -> None:
        self.capabilities = PlayerCapabilities(
            forward_speed=params.PLAYER_FORWARD_SPEED,
            lateral_ratio=params.PLAYER_LATERAL_SPEED_RATIO,
            backward_ratio=params.PLAYER_BACKWARD_SPEED_RATIO,
        )

    @staticmethod
    def clamp_target(position: np.ndarray, team: Team) -> np.ndarray:
        margin = params.PLAYER_BOUNDARY_MARGIN
        y_bounds = (
            (margin, params.NET_Y - margin)
            if team is Team.A
            else (params.NET_Y + margin, params.COURT_LENGTH - margin)
        )
        return np.array(
            [
                np.clip(position[0], margin, params.COURT_WIDTH - margin),
                np.clip(position[1], *y_bounds),
            ],
            dtype=np.float64,
        )

    def set_target(self, player: CinemaPlayer, target: np.ndarray) -> None:
        player.target_position = self.clamp_target(
            np.asarray(target, dtype=np.float64), player.team
        )

    def update(self, player: CinemaPlayer, dt: float) -> None:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        displacement = player.target_position - player.position
        distance = float(np.linalg.norm(displacement))
        if distance <= params.TARGET_POSITION_TOLERANCE:
            player.position = player.target_position.copy()
            player.velocity.fill(0.0)
            return

        global_direction = normalize_direction(displacement)
        local_direction = global_to_local(global_direction, player.team)
        speed = directional_velocity_limit(local_direction, self.capabilities)
        desired_velocity = local_to_global(local_direction * speed, player.team)
        velocity_change = desired_velocity - player.velocity
        maximum_change = params.PLAYER_ACCELERATION * dt
        change_norm = float(np.linalg.norm(velocity_change))
        if change_norm > maximum_change:
            velocity_change *= maximum_change / change_norm
        player.velocity += velocity_change

        step = player.velocity * dt
        if (
            float(np.dot(step, displacement)) > 0.0
            and float(np.linalg.norm(step)) >= distance
        ):
            player.position = player.target_position.copy()
            player.velocity.fill(0.0)
        else:
            player.position = self.clamp_target(player.position + step, player.team)
