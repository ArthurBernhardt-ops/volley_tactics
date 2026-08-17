"""Small state objects shared by the scripted cinema controllers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from volleyball_rl.geometry import Team

from . import params


class Role(str, Enum):
    RECEIVER = "R"
    SETTER = "S"
    ATTACKER = "A"


class ReachProfile(str, Enum):
    SMALL = "small"
    NORMAL = "normal"
    LONG = "long"


def reach_bounds(profile: ReachProfile | str) -> tuple[float, float]:
    """Return comfortable and maximum horizontal contact radii."""
    selected = ReachProfile(profile)
    return {
        ReachProfile.SMALL: (
            params.SMALL_REACH_DISTANCE_GOOD,
            params.SMALL_REACH_DISTANCE_FAIL,
        ),
        ReachProfile.NORMAL: (
            params.CONTACT_DISTANCE_GOOD,
            params.CONTACT_DISTANCE_FAIL,
        ),
        ReachProfile.LONG: (
            params.LONG_REACH_DISTANCE_GOOD,
            params.LONG_REACH_DISTANCE_FAIL,
        ),
    }[selected]


@dataclass
class CinemaPlayer:
    """A player with permanent formation home and a temporary movement target."""

    player_id: str
    team: Team
    default_position: NDArray[np.float64]
    reach_profile: ReachProfile = ReachProfile.NORMAL
    contact_distance_good: float = field(init=False)
    contact_distance_fail: float = field(init=False)
    position: NDArray[np.float64] = field(init=False)
    target_position: NDArray[np.float64] = field(init=False)
    velocity: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64)
    )
    role: Role | None = None

    def __post_init__(self) -> None:
        self.team = Team(self.team)
        self.reach_profile = ReachProfile(self.reach_profile)
        self.contact_distance_good, self.contact_distance_fail = reach_bounds(
            self.reach_profile
        )
        self.default_position = np.asarray(self.default_position, dtype=np.float64)
        if self.default_position.shape != (2,):
            raise ValueError("Player positions must contain exactly x and y")
        self.position = self.default_position.copy()
        self.target_position = self.default_position.copy()

    def return_home(self) -> None:
        self.role = None
        self.target_position = self.default_position.copy()


@dataclass(frozen=True)
class RoleAssignment:
    receiver: CinemaPlayer
    setter: CinemaPlayer
    attacker: CinemaPlayer

    def players(self) -> tuple[CinemaPlayer, CinemaPlayer, CinemaPlayer]:
        return self.receiver, self.setter, self.attacker


@dataclass
class BallState:
    """Three-dimensional display state for a scripted arc flight."""

    position: NDArray[np.float64]
    airborne: bool = False
