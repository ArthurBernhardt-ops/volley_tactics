"""Seeded random team policy using only the public intention interface."""

from __future__ import annotations

import numpy as np

from volleyball_rl import params
from volleyball_rl.environment import (
    ATTACK_ACTION,
    NO_BALL_ACTION,
    PASS_ACTION,
)
from volleyball_rl.policies.base import (
    FormationContext,
    FormationSelection,
    PlayerIntent,
    TeamAction,
    TeamObservation,
    TeamPolicy,
)


class RandomPolicy(TeamPolicy):
    """Independent random legal movements and court-bounded ball targets."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def _target(self, *, opponent_half: bool) -> np.ndarray:
        forward_low, forward_high = (
            (0.25, params.HALF_COURT_LENGTH)
            if opponent_half
            else (-params.HALF_COURT_LENGTH, -0.25)
        )
        return np.array(
            [
                self.rng.uniform(-params.COURT_WIDTH / 2.0, params.COURT_WIDTH / 2.0),
                self.rng.uniform(forward_low, forward_high),
            ],
            dtype=np.float64,
        )

    def act(self, observation: TeamObservation) -> TeamAction:
        intents: list[PlayerIntent] = []
        for _ in range(params.PLAYERS_PER_TEAM):
            ball_action = NO_BALL_ACTION
            if observation.team_in_possession and observation.ball_airborne:
                ball_action = int(self.rng.choice([PASS_ACTION, ATTACK_ACTION]))
            intents.append(
                PlayerIntent(
                    movement=self.rng.uniform(-1.0, 1.0, size=2),
                    ball_action=ball_action,
                    target=self._target(
                        opponent_half=ball_action == ATTACK_ACTION
                    ),
                )
            )
        return TeamAction(tuple(intents))

    def select_formation(self, context: FormationContext) -> FormationSelection:
        positions = tuple(
            np.array(
                [
                    self.rng.uniform(
                        -params.COURT_WIDTH / 2.0, params.COURT_WIDTH / 2.0
                    ),
                    self.rng.uniform(-params.HALF_COURT_LENGTH, -0.25),
                ],
                dtype=np.float64,
            )
            for _ in range(params.PLAYERS_PER_TEAM)
        )
        return FormationSelection(positions, None)
