"""Deliberately unstructured all-player ball-chasing baseline."""

from __future__ import annotations

import numpy as np

from volleyball_rl import params
from volleyball_rl.environment import ATTACK_ACTION, NO_BALL_ACTION
from volleyball_rl.policies.base import (
    FormationContext,
    FormationSelection,
    PlayerIntent,
    TeamAction,
    TeamObservation,
    TeamPolicy,
)


def _bounded_direction(vector: np.ndarray, magnitude: float) -> np.ndarray:
    distance = float(np.linalg.norm(vector))
    if distance <= 1e-12:
        return np.zeros(2, dtype=np.float64)
    return vector / distance * min(1.0, max(0.0, magnitude))


class BallChaserPolicy(TeamPolicy):
    """All three players chase the endpoint and attempt a direct return."""

    def __init__(self, aggressiveness: float | None = None) -> None:
        selected = (
            params.BALL_CHASER_AGGRESSIVENESS
            if aggressiveness is None
            else float(aggressiveness)
        )
        if selected < 0.0:
            raise ValueError("aggressiveness cannot be negative")
        self.aggressiveness = selected

    def act(self, observation: TeamObservation) -> TeamAction:
        intents: list[PlayerIntent] = []
        return_target = np.asarray(params.BALL_CHASER_RETURN_TARGET, dtype=np.float64)
        for player in observation.own_players:
            movement = _bounded_direction(
                observation.predicted_ball_position - player.position,
                self.aggressiveness,
            )
            ball_action = NO_BALL_ACTION
            if observation.team_in_possession and observation.ball_airborne:
                ball_action = ATTACK_ACTION
            intents.append(PlayerIntent(movement, ball_action, return_target))
        return TeamAction(tuple(intents), (return_target.copy(),))

    def select_formation(self, context: FormationContext) -> FormationSelection:
        positions = tuple(
            np.asarray(position, dtype=np.float64)
            for position in params.BALL_CHASER_FORMATION
        )
        return FormationSelection(positions, None)
