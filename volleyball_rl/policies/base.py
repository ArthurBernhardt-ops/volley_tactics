"""Canonical team-local policy data and conversion boundary."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volleyball_rl import params
from volleyball_rl.geometry import Team, global_to_local, local_to_global
from volleyball_rl.prediction import predict_ball_contact

if TYPE_CHECKING:
    from volleyball_rl.environment import Volleyball3v3Env


Vector = NDArray[np.float64]


def _vector(value: ArrayLike) -> Vector:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (2,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite two-component vector")
    return result.copy()


def team_agent_ids(team: Team | str) -> tuple[str, ...]:
    selected = Team(team)
    prefix = f"team_{selected.value.lower()}_"
    return tuple(f"{prefix}{index}" for index in range(1, params.PLAYERS_PER_TEAM + 1))


def global_position_to_team_local(position: ArrayLike, team: Team | str) -> Vector:
    """Map a global point into a net-centered canonical team frame."""

    centered = _vector(position) - np.array(
        [params.COURT_WIDTH / 2.0, params.NET_Y], dtype=np.float64
    )
    return global_to_local(centered, team)


def team_local_position_to_global(position: ArrayLike, team: Team | str) -> Vector:
    """Map a canonical net-centered team point into global court coordinates."""

    return local_to_global(_vector(position), team) + np.array(
        [params.COURT_WIDTH / 2.0, params.NET_Y], dtype=np.float64
    )


def global_vector_to_team_local(vector: ArrayLike, team: Team | str) -> Vector:
    return global_to_local(_vector(vector), team)


def team_local_vector_to_global(vector: ArrayLike, team: Team | str) -> Vector:
    return local_to_global(_vector(vector), team)


@dataclass(frozen=True)
class PlayerState:
    player_id: str
    index: int
    position: Vector
    velocity: Vector


@dataclass(frozen=True)
class TeamObservation:
    """Read-only snapshot presented to one three-player team policy."""

    team: Team
    own_players: tuple[PlayerState, ...]
    opponents: tuple[PlayerState, ...]
    ball_position: Vector
    ball_velocity: Vector
    predicted_ball_position: Vector
    predicted_ball_time: float
    requested_ball_target: Vector | None
    realized_ball_target: Vector | None
    ball_airborne: bool
    team_in_possession: bool
    contacts_used: int
    last_touch_player_index: int | None
    last_touch_opponent_index: int | None
    initial_receiving: bool
    serving: bool
    serving_player_index: int | None
    serve_pending: bool
    time: float


@dataclass(frozen=True)
class PlayerIntent:
    """One player's local movement and canonical-local ball intention."""

    movement: Vector
    ball_action: int
    target: Vector

    def __post_init__(self) -> None:
        object.__setattr__(self, "movement", _vector(self.movement))
        object.__setattr__(self, "target", _vector(self.target))
        if self.ball_action not in {0, 1, 2, 3}:
            raise ValueError("ball_action must be one of the environment action codes")


@dataclass(frozen=True)
class TeamAction:
    players: tuple[PlayerIntent, ...]
    tactical_targets: tuple[Vector, ...] = ()

    def __post_init__(self) -> None:
        if len(self.players) != params.PLAYERS_PER_TEAM:
            raise ValueError(f"Expected {params.PLAYERS_PER_TEAM} player intentions")


@dataclass(frozen=True)
class FormationContext:
    team: Team
    serving: bool
    initial_receiving: bool = False
    opponent_formation: tuple[Vector, ...] | None = None
    opponent_server_index: int | None = None


@dataclass(frozen=True)
class FormationSelection:
    """Three canonical-local starting points and an optional server slot."""

    positions: tuple[Vector, ...]
    server_index: int | None = None

    def __post_init__(self) -> None:
        if len(self.positions) != params.PLAYERS_PER_TEAM:
            raise ValueError(f"Expected {params.PLAYERS_PER_TEAM} formation positions")
        object.__setattr__(self, "positions", tuple(_vector(p) for p in self.positions))
        if self.server_index is not None and not 0 <= self.server_index < len(
            self.positions
        ):
            raise ValueError("server_index is outside the team player ordering")


class TeamPolicy(ABC):
    """Pure policy contract: snapshots in, intended team actions out."""

    @abstractmethod
    def act(self, observation: TeamObservation) -> TeamAction:
        raise NotImplementedError

    @abstractmethod
    def select_formation(self, context: FormationContext) -> FormationSelection:
        raise NotImplementedError


def _state_for(
    env: Volleyball3v3Env, player_id: str, index: int, team: Team
) -> PlayerState:
    player = env.players[player_id]
    return PlayerState(
        player_id=player_id,
        index=index,
        position=global_position_to_team_local(player.position, team),
        velocity=global_vector_to_team_local(player.velocity, team),
    )


def build_team_observation(env: Volleyball3v3Env, team: Team | str) -> TeamObservation:
    """Copy all policy-visible state into canonical team-local coordinates."""

    selected = Team(team)
    other = Team.B if selected is Team.A else Team.A
    own_ids = team_agent_ids(selected)
    opponent_ids = team_agent_ids(other)
    prediction = predict_ball_contact(env.ball)

    def optional_position(value: NDArray[np.float64] | None) -> Vector | None:
        return None if value is None else global_position_to_team_local(value, selected)

    last_index = (
        own_ids.index(env.last_touch_player)
        if env.last_touch_player in own_ids
        else None
    )
    last_opponent_index = (
        opponent_ids.index(env.last_touch_player)
        if env.last_touch_player in opponent_ids
        else None
    )
    return TeamObservation(
        team=selected,
        own_players=tuple(
            _state_for(env, player_id, index, selected)
            for index, player_id in enumerate(own_ids)
        ),
        opponents=tuple(
            _state_for(env, player_id, index, selected)
            for index, player_id in enumerate(opponent_ids)
        ),
        ball_position=global_position_to_team_local(env.ball.position, selected),
        ball_velocity=global_vector_to_team_local(env.ball.velocity, selected),
        predicted_ball_position=global_position_to_team_local(
            prediction.position, selected
        ),
        predicted_ball_time=prediction.time_remaining,
        requested_ball_target=optional_position(env.ball.requested_target),
        realized_ball_target=optional_position(env.ball.realized_target),
        ball_airborne=env.ball.airborne,
        team_in_possession=env.team_in_possession is selected,
        contacts_used=env.contacts_used,
        last_touch_player_index=last_index,
        last_touch_opponent_index=last_opponent_index,
        initial_receiving=env.initial_receiving_team is selected,
        serving=False,
        serving_player_index=None,
        serve_pending=False,
        time=float(env.time),
    )


def team_action_to_global(
    action: TeamAction, team: Team | str
) -> dict[str, dict[str, object]]:
    """Convert only absolute ball targets; movement remains player-local."""

    selected = Team(team)
    converted: dict[str, dict[str, object]] = {}
    for player_id, intent in zip(team_agent_ids(selected), action.players, strict=True):
        converted[player_id] = {
            "movement": intent.movement.astype(np.float32),
            "ball_action": int(intent.ball_action),
            "target": team_local_position_to_global(intent.target, selected).astype(
                np.float32
            ),
        }
    return converted


def legalize_formation(
    selection: FormationSelection, *, serving: bool
) -> FormationSelection:
    """Clamp a policy formation to its canonical legal half and enforce server."""

    positions = []
    for position in selection.positions:
        positions.append(
            np.array(
                [
                    np.clip(
                        position[0], -params.COURT_WIDTH / 2.0, params.COURT_WIDTH / 2.0
                    ),
                    np.clip(position[1], -params.HALF_COURT_LENGTH, 0.0),
                ],
                dtype=np.float64,
            )
        )
    server_index = selection.server_index
    if serving:
        if server_index is None:
            raise ValueError("The serving formation must designate a server")
        positions[server_index][1] = -params.HALF_COURT_LENGTH
    else:
        server_index = None
    return FormationSelection(tuple(positions), server_index)
