"""Continuous player state and asymmetric movement velocity envelope."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volleyball_rl import params
from volleyball_rl.ball_actions import (
    DirectionalReachProfile,
    attack_profile_from_params,
    pass_profile_from_params,
)
from volleyball_rl.geometry import (
    Team,
    global_to_local,
    local_to_global,
    normalize_direction,
)


@dataclass(frozen=True)
class PlayerCapabilities:
    """Per-player overrides for movement and pass/attack geometry."""

    forward_speed: float = field(default_factory=lambda: params.PLAYER_FORWARD_SPEED)
    lateral_ratio: float = field(
        default_factory=lambda: params.PLAYER_LATERAL_SPEED_RATIO
    )
    backward_ratio: float = field(
        default_factory=lambda: params.PLAYER_BACKWARD_SPEED_RATIO
    )
    pass_profile: DirectionalReachProfile = field(
        default_factory=pass_profile_from_params
    )
    attack_profile: DirectionalReachProfile = field(
        default_factory=attack_profile_from_params
    )

    def __post_init__(self) -> None:
        if self.forward_speed <= 0.0:
            raise ValueError("forward_speed must be positive")
        if self.lateral_ratio <= 0.0 or self.backward_ratio <= 0.0:
            raise ValueError("Movement speed ratios must be positive")

    @property
    def lateral_speed(self) -> float:
        return self.forward_speed * self.lateral_ratio

    @property
    def backward_speed(self) -> float:
        return self.forward_speed * self.backward_ratio


def directional_velocity_limit(
    local_direction: ArrayLike,
    capabilities: PlayerCapabilities | None = None,
) -> float:
    """Return the asymmetric ellipse radius in a requested local direction.

    For unit direction ``u=(u_lat, u_fwd)``, the implemented equation is::

        1 / sqrt((u_lat / v_lat)^2 + (u_fwd / v_longitudinal)^2)

    where ``v_longitudinal`` selects forward or backward speed by the sign of
    ``u_fwd``. This gives continuously varying diagonal speeds without sectors.
    """
    selected = PlayerCapabilities() if capabilities is None else capabilities
    unit = normalize_direction(local_direction)
    if not np.any(unit):
        return 0.0
    longitudinal = selected.forward_speed if unit[1] >= 0.0 else selected.backward_speed
    inverse_radius_squared = (unit[0] / selected.lateral_speed) ** 2 + (
        unit[1] / longitudinal
    ) ** 2
    return 1.0 / math.sqrt(float(inverse_radius_squared))


def movement_velocity(
    requested_movement: ArrayLike,
    capabilities: PlayerCapabilities | None = None,
) -> NDArray[np.float64]:
    """Convert a bounded local movement request into local actual velocity."""
    request = np.asarray(requested_movement, dtype=np.float64)
    if request.shape != (2,):
        raise ValueError(f"Expected movement shape (2,), got {request.shape}")
    requested_magnitude = min(float(np.linalg.norm(request)), 1.0)
    if requested_magnitude == 0.0:
        return np.zeros(2, dtype=np.float64)
    unit = request / float(np.linalg.norm(request))
    return unit * requested_magnitude * directional_velocity_limit(unit, capabilities)


@dataclass
class Player:
    """A continuous court-plane player with a team-relative local frame."""

    player_id: str
    team: Team
    position: NDArray[np.float64]
    capabilities: PlayerCapabilities = field(default_factory=PlayerCapabilities)
    velocity: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64)
    )

    def __post_init__(self) -> None:
        self.team = Team(self.team)
        self.position = np.asarray(self.position, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)
        if self.position.shape != (2,) or self.velocity.shape != (2,):
            raise ValueError("Player position and velocity must have shape (2,)")

    def local_to_global(self, vector: ArrayLike) -> NDArray[np.float64]:
        return local_to_global(vector, self.team)

    def global_to_local(self, vector: ArrayLike) -> NDArray[np.float64]:
        return global_to_local(vector, self.team)

    def apply_movement(
        self, requested_movement: ArrayLike, dt: float = 1.0
    ) -> NDArray[np.float64]:
        """Apply local movement, then clamp the position to this team's side."""
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        requested_global_velocity = self.local_to_global(
            movement_velocity(requested_movement, self.capabilities)
        )
        old_position = self.position.copy()
        proposed = old_position + requested_global_velocity * dt
        y_min, y_max = (
            (0.0, params.NET_Y)
            if self.team is Team.A
            else (params.NET_Y, params.COURT_LENGTH)
        )
        self.position = np.array(
            [
                np.clip(proposed[0], 0.0, params.COURT_WIDTH),
                np.clip(proposed[1], y_min, y_max),
            ],
            dtype=np.float64,
        )
        self.velocity = (self.position - old_position) / dt
        return self.velocity.copy()
