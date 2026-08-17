"""Adapters between saved SB3 PPO models and team-policy evaluation interfaces."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from volleyball_rl import params
from volleyball_rl.ball_actions import directional_reach
from volleyball_rl.environment import (
    ATTACK_ACTION,
    NO_BALL_ACTION,
    PASS_ACTION,
)
from volleyball_rl.paired_match import (
    ACTION_DIM,
    OBSERVATION_DIM,
    FrozenPPOAdapter,
)
from volleyball_rl.player import PlayerCapabilities
from volleyball_rl.policies.base import (
    FormationContext,
    FormationSelection,
    PlayerIntent,
    TeamAction,
    TeamObservation,
    TeamPolicy,
    legalize_formation,
)


def _capability_features() -> list[float]:
    capability = PlayerCapabilities()
    speed_scale = 2.0 * params.PLAYER_FORWARD_SPEED
    result = [
        capability.forward_speed / speed_scale,
        capability.lateral_speed / speed_scale,
        capability.backward_speed / speed_scale,
    ]
    for profile in (capability.pass_profile, capability.attack_profile):
        result.extend(
            directional_reach(angle, profile) / params.MAX_COURT_REACH
            for angle in (0.0, 90.0, 180.0)
        )
    return [float(np.clip(value, 0.0, 1.0)) for value in result]


def _position(position: NDArray[np.float64]) -> list[float]:
    return [
        float(position[0] / (params.COURT_WIDTH / 2.0)),
        float(position[1] / params.HALF_COURT_LENGTH),
    ]


def _setup_observation(
    context: FormationContext,
) -> NDArray[np.float32]:
    features: list[float] = []
    features.extend([0.0] * 6)  # unselected own positions
    features.extend([0.0] * 6)  # own velocities
    for _ in range(params.PLAYERS_PER_TEAM):
        features.extend(_capability_features())
    if context.opponent_formation is None:
        features.extend([0.0] * 6)
    else:
        for position in context.opponent_formation:
            features.extend(_position(position))
    features.extend([0.0] * 6)  # opponent velocities
    ball_position = np.zeros(2, dtype=np.float64)
    features.extend(_position(ball_position))
    features.extend([0.0, 0.0])
    features.extend(_position(ball_position))
    features.extend([1.0 if context.initial_receiving else -1.0, 0.0])
    features.extend(
        [0.0, 1.0, 0.0]
        if context.initial_receiving
        else [1.0, 0.0, 0.0]
    )
    features.append(1.0 if context.initial_receiving else -1.0)
    features.extend([0.0, 0.0, 0.0])
    features.extend([0.0] * 6)
    features.append(0.0)
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (OBSERVATION_DIM,):
        raise RuntimeError("Setup evaluation observation does not match PPO layout")
    return np.clip(result, -1.0, 1.0)


def _rally_observation(
    observation: TeamObservation,
) -> NDArray[np.float32]:
    features: list[float] = []
    for player in observation.own_players:
        features.extend(_position(player.position))
    speed_scale = 2.0 * params.PLAYER_FORWARD_SPEED
    for player in observation.own_players:
        features.extend(np.clip(player.velocity / speed_scale, -1.0, 1.0).tolist())
    for _ in observation.own_players:
        features.extend(_capability_features())
    for player in observation.opponents:
        features.extend(_position(player.position))
    for player in observation.opponents:
        features.extend(np.clip(player.velocity / speed_scale, -1.0, 1.0).tolist())
    features.extend(_position(observation.ball_position))
    features.extend(
        np.clip(
            observation.ball_velocity / params.ATTACK_BALL_SPEED, -1.0, 1.0
        ).tolist()
    )
    features.extend(_position(observation.predicted_ball_position))
    features.extend(
        [
            1.0 if observation.team_in_possession else -1.0,
            observation.contacts_used / 3.0,
            0.0,
            0.0,
            1.0,
            1.0 if observation.initial_receiving else -1.0,
        ]
    )
    features.extend([0.0, 0.0, 0.0])
    last_touch = [0.0] * 6
    if observation.last_touch_player_index is not None:
        last_touch[observation.last_touch_player_index] = 1.0
    elif observation.last_touch_opponent_index is not None:
        last_touch[params.PLAYERS_PER_TEAM + observation.last_touch_opponent_index] = (
            1.0
        )
    features.extend(last_touch)
    features.append(float(np.sign(observation.ball_velocity[1])))
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (OBSERVATION_DIM,):
        raise RuntimeError("Rally evaluation observation does not match PPO layout")
    return np.clip(result, -1.0, 1.0)


class SB3TeamPolicyAdapter(TeamPolicy):
    """Use a PPO checkpoint in Prompt-4 scripted-policy evaluation matches."""

    def __init__(self, model: Any, *, deterministic: bool = True) -> None:
        self.model = model
        self.deterministic = deterministic
        self._held_rally_action: NDArray[np.float32] | None = None
        self._next_decision_time = 0.0

    def _predict(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        action, _ = self.model.predict(observation, deterministic=self.deterministic)
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (ACTION_DIM,) or not np.isfinite(value).all():
            raise RuntimeError("PPO checkpoint returned an invalid team action")
        return np.clip(value, -1.0, 1.0)

    def select_formation(self, context: FormationContext) -> FormationSelection:
        self._held_rally_action = None
        self._next_decision_time = 0.0
        provisional = self._predict(_setup_observation(context))
        positions = []
        for index in range(params.PLAYERS_PER_TEAM):
            positions.append(
                np.array(
                    [
                        provisional[2 * index] * params.COURT_WIDTH / 2.0,
                        (provisional[2 * index + 1] - 1.0)
                        * params.HALF_COURT_LENGTH
                        / 2.0,
                    ],
                    dtype=np.float64,
                )
            )
        return legalize_formation(
            FormationSelection(tuple(positions), None), serving=False
        )

    def act(self, observation: TeamObservation) -> TeamAction:
        if (
            self._held_rally_action is None
            or observation.time + 1.0e-12 >= self._next_decision_time
        ):
            self._held_rally_action = self._predict(
                _rally_observation(observation)
            )
            self._next_decision_time = (
                observation.time + params.PPO_DECISION_INTERVAL_SECONDS
            )
        value = self._held_rally_action
        target = np.array(
            [
                value[6] * params.COURT_WIDTH / 2.0,
                value[7] * params.HALF_COURT_LENGTH,
            ],
            dtype=np.float64,
        )
        aggression = (
            params.PPO_MIN_TARGET_AGGRESSION
            + (1.0 - params.PPO_MIN_TARGET_AGGRESSION) * (float(value[8]) + 1.0) / 2.0
        )
        intents: list[PlayerIntent] = []
        for index, player in enumerate(observation.own_players):
            requested_target = player.position + aggression * (target - player.position)
            ball_action = NO_BALL_ACTION
            if observation.ball_airborne and observation.team_in_possession:
                ball_action = (
                    PASS_ACTION if observation.contacts_used < 2 else ATTACK_ACTION
                )
            intents.append(
                PlayerIntent(
                    movement=value[index * 2 : index * 2 + 2],
                    ball_action=ball_action,
                    target=requested_target,
                )
            )
        return TeamAction(tuple(intents))


PairedPPOAdapter = FrozenPPOAdapter
