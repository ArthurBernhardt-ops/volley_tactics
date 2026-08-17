"""Directional pass and attack reach envelopes.

Unlike movement's asymmetric ellipse, ball play uses a piecewise angular reach
profile. Full reach applies in the forward cone, then degrades continuously to
lateral reach and finally to shorter backward reach. All angles are measured
from player-local forward and use their absolute value for left/right symmetry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volleyball_rl import params
from volleyball_rl.geometry import absolute_directional_angle

if TYPE_CHECKING:
    from volleyball_rl.player import Player

ActionType: TypeAlias = Literal["pass", "attack"]
OverreachBehavior: TypeAlias = Literal["clip", "reject"]


@dataclass(frozen=True)
class DirectionalReachProfile:
    """Angular control points and reach values for one ball-action type."""

    forward_full_angle_deg: float
    lateral_reference_angle_deg: float
    backward_angle_deg: float
    forward_reach_mode: str
    lateral_reach_field_widths: float
    backward_reach_field_widths: float
    interpolation: str

    def __post_init__(self) -> None:
        if not (
            0.0
            <= self.forward_full_angle_deg
            < self.lateral_reference_angle_deg
            < self.backward_angle_deg
            <= 180.0
        ):
            raise ValueError("Reach angles must increase from forward to 180 degrees")
        if self.forward_reach_mode != "court_max":
            raise ValueError(
                "Only forward_reach_mode='court_max' is currently supported"
            )
        if self.lateral_reach_field_widths < 0 or self.backward_reach_field_widths < 0:
            raise ValueError("Reach distances cannot be negative")
        if self.interpolation not in {"linear", "smoothstep", "cosine"}:
            raise ValueError(f"Unsupported interpolation: {self.interpolation}")


def pass_profile_from_params() -> DirectionalReachProfile:
    """Build the default pass profile from the current central parameters."""
    return DirectionalReachProfile(
        params.PASS_FORWARD_FULL_REACH_ANGLE_DEG,
        params.PASS_LATERAL_REFERENCE_ANGLE_DEG,
        params.PASS_BACKWARD_ANGLE_DEG,
        params.PASS_FORWARD_REACH_MODE,
        params.PASS_LATERAL_REACH_FIELD_WIDTHS,
        params.PASS_BACKWARD_REACH_FIELD_WIDTHS,
        params.PASS_REACH_INTERPOLATION,
    )


def attack_profile_from_params() -> DirectionalReachProfile:
    """Build the default attack profile from the current central parameters."""
    return DirectionalReachProfile(
        params.ATTACK_FORWARD_FULL_REACH_ANGLE_DEG,
        params.ATTACK_LATERAL_REFERENCE_ANGLE_DEG,
        params.ATTACK_BACKWARD_ANGLE_DEG,
        params.ATTACK_FORWARD_REACH_MODE,
        params.ATTACK_LATERAL_REACH_FIELD_WIDTHS,
        params.ATTACK_BACKWARD_REACH_FIELD_WIDTHS,
        params.ATTACK_REACH_INTERPOLATION,
    )


def _normalized_absolute_angle(angle_deg: float) -> float:
    signed = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return abs(signed)


def _interpolation_weight(fraction: float, method: str) -> float:
    t = float(np.clip(fraction, 0.0, 1.0))
    if method == "linear":
        return t
    if method == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    if method == "cosine":
        return 0.5 - 0.5 * math.cos(math.pi * t)
    raise ValueError(f"Unsupported interpolation: {method}")


def _interpolate(start: float, end: float, fraction: float, method: str) -> float:
    weight = _interpolation_weight(fraction, method)
    return start + (end - start) * weight


def directional_reach(
    theta_deg: float,
    profile: DirectionalReachProfile,
    *,
    court_width: float | None = None,
    max_court_reach: float | None = None,
) -> float:
    """Compute raw ball reach for an angle relative to local forward.

    The function is constant through the forward cone, interpolates from court
    maximum to lateral reach, then interpolates to backward reach. It does not
    apply court-boundary clipping; target helpers apply that final constraint.
    """
    width = params.COURT_WIDTH if court_width is None else float(court_width)
    court_max = (
        params.MAX_COURT_REACH if max_court_reach is None else float(max_court_reach)
    )
    theta = min(_normalized_absolute_angle(theta_deg), profile.backward_angle_deg)
    lateral_reach = width * profile.lateral_reach_field_widths
    backward_reach = width * profile.backward_reach_field_widths

    if theta <= profile.forward_full_angle_deg:
        return court_max
    if theta <= profile.lateral_reference_angle_deg:
        fraction = (theta - profile.forward_full_angle_deg) / (
            profile.lateral_reference_angle_deg - profile.forward_full_angle_deg
        )
        return _interpolate(court_max, lateral_reach, fraction, profile.interpolation)

    fraction = (theta - profile.lateral_reference_angle_deg) / (
        profile.backward_angle_deg - profile.lateral_reference_angle_deg
    )
    return _interpolate(lateral_reach, backward_reach, fraction, profile.interpolation)


def _profile_for(player: Player, action_type: ActionType) -> DirectionalReachProfile:
    if action_type == "pass":
        return player.capabilities.pass_profile
    if action_type == "attack":
        return player.capabilities.attack_profile
    raise ValueError(f"Unknown ball action type: {action_type}")


def _distance_to_court_edge(
    origin: NDArray[np.float64], unit: NDArray[np.float64]
) -> float:
    distances: list[float] = []
    for coordinate, direction, lower, upper in (
        (origin[0], unit[0], 0.0, params.COURT_WIDTH),
        (origin[1], unit[1], 0.0, params.COURT_LENGTH),
    ):
        if direction > 0.0:
            distances.append((upper - coordinate) / direction)
        elif direction < 0.0:
            distances.append((lower - coordinate) / direction)
    return min((distance for distance in distances if distance >= 0.0), default=0.0)


def maximum_target_distance(
    player: Player, target: ArrayLike, action_type: ActionType
) -> float:
    """Return the directional reach after applying the final court constraint."""
    target_array = np.asarray(target, dtype=np.float64)
    requested_global = target_array - player.position
    distance = float(np.linalg.norm(requested_global))
    if distance == 0.0:
        return 0.0
    unit_global = requested_global / distance
    local_vector = player.global_to_local(requested_global)
    theta = absolute_directional_angle(local_vector)
    raw_reach = directional_reach(theta, _profile_for(player, action_type))
    return min(raw_reach, _distance_to_court_edge(player.position, unit_global))


def is_target_reachable(
    player: Player,
    target: ArrayLike,
    action_type: ActionType,
    *,
    tolerance: float = 1e-9,
) -> bool:
    """Check both angular reach and the playable-court boundary."""
    requested_distance = float(
        np.linalg.norm(np.asarray(target, dtype=np.float64) - player.position)
    )
    if requested_distance == 0.0:
        return True
    return (
        requested_distance
        <= maximum_target_distance(player, target, action_type) + tolerance
    )


def clip_target_to_reachable(
    player: Player,
    target: ArrayLike,
    action_type: ActionType,
) -> NDArray[np.float64]:
    """Clip distance without changing the requested target's angular direction."""
    target_array = np.asarray(target, dtype=np.float64)
    requested = target_array - player.position
    distance = float(np.linalg.norm(requested))
    if distance == 0.0:
        return player.position.copy()
    clipped_distance = min(
        distance, maximum_target_distance(player, target_array, action_type)
    )
    return player.position + requested / distance * clipped_distance


@dataclass(frozen=True)
class BallTargetResult:
    """Explicit result used by the environment's clip/reject policy."""

    action_type: ActionType
    requested_target: NDArray[np.float64]
    resolved_target: NDArray[np.float64] | None
    reachable: bool
    clipped: bool

    def as_info(self) -> dict[str, object]:
        return {
            "action_type": self.action_type,
            "requested_target": self.requested_target.tolist(),
            "resolved_target": None
            if self.resolved_target is None
            else self.resolved_target.tolist(),
            "reachable": self.reachable,
            "clipped": self.clipped,
        }


def resolve_target(
    player: Player,
    target: ArrayLike,
    action_type: ActionType,
    behavior: OverreachBehavior | None = None,
) -> BallTargetResult:
    """Apply the configurable clip/reject behavior to a requested target."""
    requested = np.asarray(target, dtype=np.float64)
    reachable = is_target_reachable(player, requested, action_type)
    selected_behavior = (
        params.BALL_TARGET_OVERREACH_BEHAVIOR if behavior is None else behavior
    )
    if selected_behavior not in {"clip", "reject"}:
        raise ValueError(f"Unsupported overreach behavior: {selected_behavior}")
    if reachable:
        return BallTargetResult(action_type, requested, requested.copy(), True, False)
    if selected_behavior == "reject":
        return BallTargetResult(action_type, requested, None, False, False)
    return BallTargetResult(
        action_type,
        requested,
        clip_target_to_reachable(player, requested, action_type),
        False,
        True,
    )
