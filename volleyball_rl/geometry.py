"""Player-local coordinate transforms and direction-angle helpers.

Local vectors always use ``(lateral, forward)`` ordering. Angles are signed
from local forward: positive angles turn toward local right, negative angles
toward local left. Directional limits use the absolute angle, making them
left/right symmetric.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector: TypeAlias = NDArray[np.float64]


class Team(str, Enum):
    """The two court sides, each facing the opposing side."""

    A = "A"
    B = "B"


def _as_vector(vector: ArrayLike) -> Vector:
    result = np.asarray(vector, dtype=np.float64)
    if result.shape != (2,):
        raise ValueError(f"Expected a two-component vector, got shape {result.shape}")
    return result


def _team_sign(team: Team | str) -> float:
    return 1.0 if Team(team) is Team.A else -1.0


def local_to_global(vector: ArrayLike, team: Team | str) -> Vector:
    """Rotate ``(lateral, forward)`` into global ``(x, y)`` coordinates.

    Team B is a 180-degree rotation of Team A. Consequently both local forward
    and local right point in the correct player-relative global direction.
    """
    sign = _team_sign(team)
    return _as_vector(vector) * sign


def global_to_local(vector: ArrayLike, team: Team | str) -> Vector:
    """Rotate global ``(x, y)`` into player-local ``(lateral, forward)``."""
    # A 180-degree rotation is its own inverse.
    return local_to_global(vector, team)


def normalize_direction(vector: ArrayLike) -> Vector:
    """Return a unit vector, or a zero vector when the input has zero length."""
    value = _as_vector(vector)
    magnitude = float(np.linalg.norm(value))
    if magnitude == 0.0:
        return np.zeros(2, dtype=np.float64)
    return value / magnitude


def signed_angle(from_vector: ArrayLike, to_vector: ArrayLike) -> float:
    """Return the signed angle in degrees using local right as positive.

    The formula is expressed for ``(lateral, forward)`` component ordering.
    """
    first = normalize_direction(from_vector)
    second = normalize_direction(to_vector)
    if not np.any(first) or not np.any(second):
        return 0.0
    dot = float(np.clip(np.dot(first, second), -1.0, 1.0))
    determinant = float(first[1] * second[0] - first[0] * second[1])
    return math.degrees(math.atan2(determinant, dot))


def signed_directional_angle(local_vector: ArrayLike) -> float:
    """Return a local vector's signed angle from forward in [-180, 180]."""
    return signed_angle((0.0, 1.0), local_vector)


def absolute_directional_angle(local_vector: ArrayLike) -> float:
    """Return the left/right-symmetric angle from forward in [0, 180]."""
    return abs(signed_directional_angle(local_vector))


def local_direction_from_angle(angle_deg: float) -> Vector:
    """Create a local unit vector at a signed angle from forward."""
    radians = math.radians(angle_deg)
    return np.array([math.sin(radians), math.cos(radians)], dtype=np.float64)
