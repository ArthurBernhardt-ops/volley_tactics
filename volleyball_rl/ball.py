"""Tactical 2D ball state and semantic volleyball action names."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from volleyball_rl.geometry import Team


class BallActionType(str, Enum):
    """Semantic contact actions supported by the rally simulator."""

    SERVE = "serve"
    FREE_BALL = "free_ball"
    CONTROLLED_PASS = "controlled_pass"
    ATTACK = "attack"


@dataclass
class Ball:
    """Straight-flight tactical ball state; no vertical aerodynamics are modeled."""

    position: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64)
    )
    velocity: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64)
    )
    airborne: bool = False
    owning_team: Team | None = None
    last_touch_team: Team | None = None
    last_touch_player: str | None = None
    requested_target: NDArray[np.float64] | None = None
    realized_target: NDArray[np.float64] | None = None
    action_type: BallActionType | None = None
    flight_time_remaining: float = 0.0
    crossed_net_this_flight: bool = False
    launch_position: NDArray[np.float64] | None = None
    flight_id: int = 0

    def snapshot(self) -> dict[str, object]:
        """Return a deterministic, JSON-compatible representation."""
        return {
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist(),
            "airborne": self.airborne,
            "owning_team": None if self.owning_team is None else self.owning_team.value,
            "last_touch_team": (
                None if self.last_touch_team is None else self.last_touch_team.value
            ),
            "last_touch_player": self.last_touch_player,
            "requested_target": (
                None
                if self.requested_target is None
                else self.requested_target.tolist()
            ),
            "realized_target": (
                None if self.realized_target is None else self.realized_target.tolist()
            ),
            "action_type": None if self.action_type is None else self.action_type.value,
            "flight_time_remaining": self.flight_time_remaining,
            "crossed_net_this_flight": self.crossed_net_this_flight,
            "flight_id": self.flight_id,
        }
