"""Dynamic rally roles and receive probability."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from . import params
from .models import CinemaPlayer, Role, RoleAssignment


def assign_roles(
    players: Sequence[CinemaPlayer], impact_position: ArrayLike
) -> RoleAssignment:
    """Assign impact-nearest receiver, net-nearest setter, then the third player."""
    if len(players) != 3:
        raise ValueError("Role assignment requires exactly three players")
    impact = np.asarray(impact_position, dtype=np.float64)
    receiver = min(
        players,
        key=lambda player: (
            float(np.linalg.norm(player.position - impact)),
            player.player_id,
        ),
    )
    without_receiver = [player for player in players if player is not receiver]
    setter = min(
        without_receiver,
        key=lambda player: (
            abs(float(player.position[1]) - params.NET_Y),
            player.player_id,
        ),
    )
    attacker = next(player for player in without_receiver if player is not setter)
    assignment = RoleAssignment(receiver, setter, attacker)
    assignment.receiver.role = Role.RECEIVER
    assignment.setter.role = Role.SETTER
    assignment.attacker.role = Role.ATTACKER
    return assignment


def contact_failure_probability(
    distance: float,
    *,
    good_distance: float = params.CONTACT_DISTANCE_GOOD,
    fail_distance: float = params.CONTACT_DISTANCE_FAIL,
    minimum: float = params.CONTACT_MIN_FAIL_PROBABILITY,
    maximum: float = params.CONTACT_MAX_FAIL_PROBABILITY,
) -> float:
    """Interpolate the shared receiver/setter/attacker failure model."""
    if fail_distance <= good_distance:
        raise ValueError("fail_distance must exceed good_distance")
    alpha = float(
        np.clip((distance - good_distance) / (fail_distance - good_distance), 0.0, 1.0)
    )
    return minimum + alpha * (maximum - minimum)


# Backward-compatible alias for the original receiver-only public helper.
receive_failure_probability = contact_failure_probability
