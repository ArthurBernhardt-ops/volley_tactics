"""Shared straight-flight prediction for policies, rendering, and observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from volleyball_rl import params
from volleyball_rl.geometry import Team

if TYPE_CHECKING:
    from volleyball_rl.ball import Ball


@dataclass(frozen=True)
class BallPrediction:
    """The next tactical ball-arrival point and remaining flight time."""

    position: NDArray[np.float64]
    time_remaining: float
    receiving_team: Team | None


def predict_ball_contact(ball: Ball) -> BallPrediction:
    """Predict the current straight flight's endpoint without mutating state.

    Prompt 3 deliberately models ball flights as straight tactical segments, so
    the realized target is the exact contact/landing prediction. Keeping this in
    one helper prevents policies and visual diagnostics from drifting apart.
    """

    position = (
        ball.realized_target.copy()
        if ball.airborne and ball.realized_target is not None
        else ball.position.copy()
    )
    receiving_team: Team | None = None
    if position[1] < params.NET_Y:
        receiving_team = Team.A
    elif position[1] > params.NET_Y:
        receiving_team = Team.B
    return BallPrediction(
        position=np.asarray(position, dtype=np.float64),
        time_remaining=max(0.0, float(ball.flight_time_remaining)),
        receiving_team=receiving_team,
    )
