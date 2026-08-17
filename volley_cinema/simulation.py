"""Composition root for the deterministic volleyball cinema."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from volleyball_rl.geometry import Team

from . import params
from .ball_controller import BallController
from .coverage import CoverageTracker
from .models import CinemaPlayer, ReachProfile
from .movement_controller import MovementController
from .rally_controller import RallyController


def game_score_is_complete(
    score: Mapping[Team, int], target_score: int, *, win_by: int = 1
) -> bool:
    """Return whether a score has reached its target with the required lead."""
    if target_score <= 0 or win_by <= 0:
        raise ValueError("target_score and win_by must be positive")
    values = tuple(int(score[team]) for team in Team)
    return max(values) >= target_score and abs(values[0] - values[1]) >= win_by


class VolleyballCinema:
    """Six continuous players, one ball, and one scripted rally controller."""

    def __init__(
        self,
        seed: int = params.RANDOM_SEED,
        starting_team: Team | None = None,
        *,
        record_trajectories: bool = True,
        default_positions: dict[Team, Sequence[ArrayLike]] | None = None,
        reach_profiles: dict[Team, Sequence[ReachProfile | str]] | None = None,
        smart_defence: bool = False,
    ) -> None:
        params.validate()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        if starting_team is None:
            starting_team = Team.A if self.rng.integers(2) == 0 else Team.B
        self.time = 0.0
        self.record_trajectories = bool(record_trajectories)
        self.smart_defence = bool(smart_defence)
        selected_positions = default_positions or {
            Team.A: params.TEAM_A_DEFAULT_POSITIONS,
            Team.B: params.TEAM_B_DEFAULT_POSITIONS,
        }
        selected_profiles = reach_profiles or {
            Team.A: params.TEAM_A_REACH_PROFILES,
            Team.B: params.TEAM_B_REACH_PROFILES,
        }
        for team in Team:
            if len(selected_positions[team]) != 3 or len(selected_profiles[team]) != 3:
                raise ValueError("Each interactive team requires exactly three players")
        self.players: dict[Team, list[CinemaPlayer]] = {
            Team.A: self._make_team(
                Team.A,
                selected_positions[Team.A],
                selected_profiles[Team.A],
            ),
            Team.B: self._make_team(
                Team.B,
                selected_positions[Team.B],
                selected_profiles[Team.B],
            ),
        }
        self.movement = MovementController()
        self.coverage = CoverageTracker()
        self.coverage.observe(self.players)
        self._coverage_elapsed = 0.0
        self.ball = BallController()
        self.rally = RallyController(
            self.players,
            self.movement,
            self.ball,
            self.rng,
            starting_team=starting_team,
            smart_defence=self.smart_defence,
        )
        self.ball_trajectory: list[np.ndarray] = (
            [self.ball.ball.position.copy()] if self.record_trajectories else []
        )
        self.player_trajectories: dict[str, list[np.ndarray]] = {
            player.player_id: (
                [player.position.copy()] if self.record_trajectories else []
            )
            for players in self.players.values()
            for player in players
        }
        self._trajectory_elapsed = 0.0
        self._ball_break_pending = False
        self._ball_was_airborne = self.ball.ball.airborne

    @staticmethod
    def _make_team(
        team: Team,
        positions: Sequence[ArrayLike],
        reach_profiles: Sequence[ReachProfile | str],
    ) -> list[CinemaPlayer]:
        return [
            CinemaPlayer(
                f"{team.value}{index + 1}",
                team,
                np.array(position, dtype=np.float64),
                reach_profile=ReachProfile(reach_profiles[index]),
            )
            for index, position in enumerate(positions)
        ]

    def step(self, dt: float = params.SIMULATION_DT) -> None:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        for team_players in self.players.values():
            for player in team_players:
                self.movement.update(player, dt)
        flight_ended = self.ball.update(dt)
        self.rally.update(dt, flight_ended)
        self.time += dt
        self._coverage_elapsed += dt
        if self._coverage_elapsed >= params.COVERAGE_SAMPLE_INTERVAL:
            self.coverage.observe(self.players)
            self._coverage_elapsed %= params.COVERAGE_SAMPLE_INTERVAL
        if self._ball_was_airborne and not self.ball.ball.airborne:
            self._ball_break_pending = True
        self._ball_was_airborne = self.ball.ball.airborne
        if self.record_trajectories:
            self._trajectory_elapsed += dt
            if self._trajectory_elapsed >= params.TRAJECTORY_SAMPLE_INTERVAL:
                self._sample_trajectories()
                self._trajectory_elapsed %= params.TRAJECTORY_SAMPLE_INTERVAL

    def _sample_trajectories(self) -> None:
        """Store lightweight histories for final plots and live trails."""
        if self._ball_break_pending and self.ball.ball.airborne:
            self.ball_trajectory.append(np.full(3, np.nan, dtype=np.float64))
            self._ball_break_pending = False
        self.ball_trajectory.append(self.ball.ball.position.copy())
        for players in self.players.values():
            for player in players:
                self.player_trajectories[player.player_id].append(
                    player.position.copy()
                )

    def run_for(self, seconds: float, dt: float = params.SIMULATION_DT) -> None:
        if seconds < 0.0:
            raise ValueError("seconds cannot be negative")
        steps = int(np.ceil(seconds / dt))
        for _ in range(steps):
            self.step(dt)

    def run_game(
        self,
        target_score: int = 21,
        dt: float = params.SIMULATION_DT,
        max_simulated_seconds: float = 3_600.0,
    ) -> Team:
        """Run without rendering until one team reaches ``target_score``."""
        if target_score <= 0:
            raise ValueError("target_score must be positive")
        if max_simulated_seconds <= 0.0:
            raise ValueError("max_simulated_seconds must be positive")
        deadline = self.time + max_simulated_seconds
        while max(self.rally.score.values()) < target_score:
            if self.time >= deadline:
                raise RuntimeError("Game did not finish before the simulation deadline")
            self.step(dt)
        return max(self.rally.score, key=self.rally.score.__getitem__)
