"""Readable phase-based 3v3 tactical baseline with configurable geometry."""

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


def _move_toward(origin: np.ndarray, target: np.ndarray) -> np.ndarray:
    delta = target - origin
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-12:
        return np.zeros(2, dtype=np.float64)
    return delta / distance * min(1.0, params.TACTICAL_MOVEMENT_AGGRESSIVENESS)


def _nearest_index(
    observation: TeamObservation,
    target: np.ndarray,
    *,
    excluded: set[int] | None = None,
) -> int:
    excluded = excluded or set()
    candidates: list[tuple[float, int]] = []
    for player in observation.own_players:
        if player.index in excluded:
            continue
        distance = float(np.linalg.norm(player.position - target))
        score = (
            params.TACTICAL_RECEIVER_DISTANCE_WEIGHT * distance
            + params.TACTICAL_RECEIVER_CENTRALITY_WEIGHT * abs(player.position[0])
        )
        candidates.append((score, player.index))
    if not candidates:
        return 0
    return min(candidates)[1]


class Tactical3v3Policy(TeamPolicy):
    """Reception, support/set, attack, and complementary defense phases."""

    def _open_target(
        self, observation: TeamObservation, zones: tuple[tuple[float, float], ...]
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        candidates = tuple(np.asarray(zone, dtype=np.float64) for zone in zones)
        scored: list[tuple[float, int]] = []
        for index, target in enumerate(candidates):
            nearest_opponent = min(
                float(np.linalg.norm(target - opponent.position))
                for opponent in observation.opponents
            )
            score = (
                params.TACTICAL_OPEN_SPACE_DISTANCE_WEIGHT * nearest_opponent
                + params.TACTICAL_TARGET_DEPTH_WEIGHT * target[1]
            )
            scored.append((-score, index))
        return candidates[min(scored)[1]].copy(), candidates

    def _phase_positions(
        self, observation: TeamObservation, contact_index: int | None
    ) -> tuple[list[np.ndarray], int | None, int | None]:
        positions = [
            np.asarray(target, dtype=np.float64).copy()
            for target in params.TACTICAL_DEFENSE_TARGETS
        ]
        incoming_to_own_half = (
            observation.ball_airborne and observation.predicted_ball_position[1] <= 0.0
        )
        if not incoming_to_own_half:
            return positions, None, None

        receiver = contact_index
        if receiver is None:
            receiver = _nearest_index(
                observation,
                observation.predicted_ball_position,
                excluded=(
                    {observation.last_touch_player_index}
                    if observation.last_touch_player_index is not None
                    else set()
                ),
            )
        positions[receiver] = observation.predicted_ball_position.copy()

        remaining = [
            index for index in range(params.PLAYERS_PER_TEAM) if index != receiver
        ]
        setter_target = np.asarray(
            params.TACTICAL_SETTING_SUPPORT_TARGET, dtype=np.float64
        )
        setter = min(
            remaining,
            key=lambda index: (
                float(
                    np.linalg.norm(
                        observation.own_players[index].position - setter_target
                    )
                ),
                index,
            ),
        )
        positions[setter] = setter_target
        attacker = next(index for index in remaining if index != setter)
        lane_targets = tuple(
            np.asarray(target, dtype=np.float64)
            for target in params.TACTICAL_ATTACK_LANE_TARGETS
        )
        positions[attacker] = max(
            lane_targets,
            key=lambda target: abs(
                target[0] - observation.own_players[setter].position[0]
            ),
        ).copy()
        return positions, setter, attacker

    def act(self, observation: TeamObservation) -> TeamAction:
        excluded = (
            {observation.last_touch_player_index}
            if observation.last_touch_player_index is not None
            else set()
        )
        contact_index = None
        incoming_to_own_half = (
            observation.ball_airborne and observation.predicted_ball_position[1] <= 0.0
        )
        if incoming_to_own_half:
            contact_index = _nearest_index(
                observation, observation.predicted_ball_position, excluded=excluded
            )
        desired_positions, setter, attacker = self._phase_positions(
            observation, contact_index
        )

        attack_target, attack_candidates = self._open_target(
            observation, params.TACTICAL_ATTACK_TARGET_ZONES
        )
        contact_number = observation.contacts_used + 1
        ball_target = attack_target
        ball_action = ATTACK_ACTION
        if contact_index is not None and contact_number <= 2:
            ball_action = PASS_ACTION
            if contact_number == 1 and setter is not None:
                ball_target = observation.own_players[setter].position.copy()
            elif attacker is not None:
                ball_target = observation.own_players[attacker].position.copy()

        intents: list[PlayerIntent] = []
        for index, player in enumerate(observation.own_players):
            selected_action = ball_action if index == contact_index else NO_BALL_ACTION
            intents.append(
                PlayerIntent(
                    _move_toward(player.position, desired_positions[index]),
                    selected_action,
                    ball_target,
                )
            )
        return TeamAction(tuple(intents), attack_candidates)

    def select_formation(self, context: FormationContext) -> FormationSelection:
        configured = params.TACTICAL_RECEPTION_FORMATION
        positions = tuple(
            np.asarray(position, dtype=np.float64) for position in configured
        )
        return FormationSelection(positions, None)
