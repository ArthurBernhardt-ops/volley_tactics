"""Ball-aware defensive formation planning around configured player homes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from volleyball_rl.geometry import Team
from volleyball_rl.player import PlayerCapabilities

from . import params
from .coverage import _directional_movement_radius
from .models import CinemaPlayer


class SmartDefencePlanner:
    """Greedily maximize weighted team coverage inside each home-radius."""

    def __init__(self) -> None:
        self.capabilities = PlayerCapabilities(
            forward_speed=params.PLAYER_FORWARD_SPEED,
            lateral_ratio=params.PLAYER_LATERAL_SPEED_RATIO,
            backward_ratio=params.PLAYER_BACKWARD_SPEED_RATIO,
        )
        evaluation_step = params.SMART_DEFENCE_COVERAGE_STEP
        evaluation_x = np.arange(
            evaluation_step / 2.0,
            params.COURT_WIDTH,
            evaluation_step,
        )
        evaluation_local_y = np.arange(
            evaluation_step / 2.0,
            params.HALF_COURT_LENGTH,
            evaluation_step,
        )
        self._evaluation_local = np.array(
            [
                (selected_x, selected_y)
                for selected_y in evaluation_local_y
                for selected_x in evaluation_x
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _to_global_y(local_y: NDArray[np.float64], team: Team) -> NDArray[np.float64]:
        return local_y if team is Team.A else params.COURT_LENGTH - local_y

    def _candidate_positions(
        self,
        player: CinemaPlayer,
        threat: NDArray[np.float64],
        *,
        prefer_front: bool,
    ) -> NDArray[np.float64]:
        """Sample the home-connected arc centred on the predicted strike."""
        team = Team(player.team)
        radial = player.default_position - threat
        radius = float(np.linalg.norm(radial))
        if radius <= 1.0e-9:
            return player.default_position.reshape(1, 2).copy()
        base_angle = float(np.arctan2(radial[1], radial[0]))
        if params.SMART_DEFENCE_HOME_RADIUS >= 2.0 * radius:
            maximum_delta = np.pi
        else:
            maximum_delta = 2.0 * np.arcsin(
                params.SMART_DEFENCE_HOME_RADIUS / (2.0 * radius)
            )
        arc_length = 2.0 * maximum_delta * radius
        sample_count = max(
            3,
            int(np.ceil(arc_length / params.SMART_DEFENCE_GRID_STEP)) + 1,
        )
        angles = base_angle + np.linspace(-maximum_delta, maximum_delta, sample_count)
        candidates = threat + radius * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )
        candidates = np.vstack((candidates, player.default_position))
        margin = params.PLAYER_BOUNDARY_MARGIN
        y_bounds = (
            (margin, params.NET_Y - margin)
            if team is Team.A
            else (params.NET_Y + margin, params.COURT_LENGTH - margin)
        )
        legal = (
            (candidates[:, 0] >= margin)
            & (candidates[:, 0] <= params.COURT_WIDTH - margin)
            & (candidates[:, 1] >= y_bounds[0])
            & (candidates[:, 1] <= y_bounds[1])
            & (
                np.linalg.norm(candidates - player.default_position, axis=1)
                <= params.SMART_DEFENCE_HOME_RADIUS + 1.0e-9
            )
        )
        candidates = candidates[legal]
        if len(candidates) == 0:
            return player.default_position.reshape(1, 2).copy()
        local_depth = (
            candidates[:, 1]
            if team is Team.A
            else params.COURT_LENGTH - candidates[:, 1]
        )
        if prefer_front:
            front_third = local_depth >= 2.0 * params.HALF_COURT_LENGTH / 3.0
            if np.any(front_third):
                return candidates[front_third]
            nearest_depth = float(local_depth.max())
            return candidates[
                local_depth >= nearest_depth - params.SMART_DEFENCE_GRID_STEP * 0.5
            ]
        back_third = local_depth <= params.HALF_COURT_LENGTH / 3.0
        if np.any(back_third):
            return candidates[back_third]
        nearest_depth = float(local_depth.min())
        return candidates[
            local_depth <= nearest_depth + params.SMART_DEFENCE_GRID_STEP * 0.5
        ]

    def _evaluation_points(self, team: Team) -> NDArray[np.float64]:
        points = self._evaluation_local.copy()
        points[:, 1] = self._to_global_y(points[:, 1], team)
        return points

    @staticmethod
    def _project_ball_to_half(ball_position: ArrayLike, team: Team) -> NDArray[np.float64]:
        ball = np.asarray(ball_position, dtype=np.float64)
        if ball.shape[0] < 2:
            raise ValueError("ball_position must contain at least x and y")
        x = float(np.clip(ball[0], 0.0, params.COURT_WIDTH))
        y = float(np.clip(ball[1], 0.0, params.COURT_LENGTH))
        on_selected_half = y <= params.NET_Y if team is Team.A else y >= params.NET_Y
        projected_y = y if on_selected_half else params.COURT_LENGTH - y
        bounds = (
            (0.0, params.NET_Y)
            if team is Team.A
            else (params.NET_Y, params.COURT_LENGTH)
        )
        return np.array([x, np.clip(projected_y, *bounds)], dtype=np.float64)

    def _coverage_mask(
        self,
        player: CinemaPlayer,
        candidate: NDArray[np.float64],
        evaluation: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        displacement = evaluation - candidate
        facing = 1.0 if player.team is Team.A else -1.0
        local_lateral = displacement[:, 0] * facing
        local_forward = displacement[:, 1] * facing
        distance = np.hypot(local_lateral, local_forward)
        safe_distance = np.where(distance > 0.0, distance, 1.0)
        movement = _directional_movement_radius(
            local_lateral / safe_distance,
            local_forward / safe_distance,
            self.capabilities,
            params.SMART_DEFENCE_COVERAGE_HORIZON,
        )
        return distance <= movement + player.contact_distance_fail

    def plan(
        self,
        players: Sequence[CinemaPlayer],
        ball_position: ArrayLike,
    ) -> dict[str, NDArray[np.float64]]:
        """Return one legal, spread, ball-aware target per player."""
        if not players:
            return {}
        team = Team(players[0].team)
        if any(player.team is not team for player in players):
            raise ValueError("Smart defence planning requires one team at a time")
        evaluation = self._evaluation_points(team)
        threat = self._project_ball_to_half(ball_position, team)
        threat_distance = np.linalg.norm(evaluation - threat, axis=1)
        weights = 1.0 + params.SMART_DEFENCE_BALL_WEIGHT * np.exp(
            -0.5 * (threat_distance / params.SMART_DEFENCE_BALL_SIGMA) ** 2
        )
        covered = np.zeros(len(evaluation), dtype=bool)
        selected: list[NDArray[np.float64]] = []
        result: dict[str, NDArray[np.float64]] = {}
        front_player = min(
            players,
            key=lambda player: abs(player.default_position[1] - params.NET_Y),
        )
        ordered_players = [front_player] + [
            player for player in players if player is not front_player
        ]
        for player in ordered_players:
            best_score = -np.inf
            best_candidate = player.default_position.copy()
            best_mask = self._coverage_mask(player, best_candidate, evaluation)
            for candidate in self._candidate_positions(
                player,
                threat,
                prefer_front=player is front_player,
            ):
                if any(
                    np.linalg.norm(candidate - other) < params.MIN_PLAYER_SEPARATION
                    for other in selected
                ):
                    continue
                mask = self._coverage_mask(player, candidate, evaluation)
                score = float(weights[mask & ~covered].sum())
                # Resolve coverage ties toward the current threat without
                # overwhelming the union-area objective.
                score -= 1.0e-3 * float(np.linalg.norm(candidate - threat))
                if score > best_score:
                    best_score = score
                    best_candidate = candidate.copy()
                    best_mask = mask
            selected.append(best_candidate)
            covered |= best_mask
            result[player.player_id] = best_candidate
        return result
