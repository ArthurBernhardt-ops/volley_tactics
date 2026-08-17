"""Two-identity PPO match coordinator over the deterministic rally simulator.

The coordinator owns phase ordering, identity/physical-side randomization, normalized
observations, continuous-action decoding, decision repeats, and reward accounting. It
does not train either policy. During a training block the caller supplies one learning
policy through :class:`Volleyball3v3TeamEnv` and one frozen opponent adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Protocol, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volleyball_rl import params
from volleyball_rl.ball_actions import directional_reach
from volleyball_rl.environment import (
    ATTACK_ACTION,
    NO_BALL_ACTION,
    PASS_ACTION,
    Volleyball3v3Env,
    parallel_env,
)
from volleyball_rl.geometry import Team
from volleyball_rl.interception import (
    InterceptionAssignment,
    estimated_travel_time,
    movement_toward_interception,
)
from volleyball_rl.policies.base import (
    FormationSelection,
    global_position_to_team_local,
    global_vector_to_team_local,
    legalize_formation,
    team_agent_ids,
    team_local_position_to_global,
)
from volleyball_rl.prediction import predict_ball_contact
from volleyball_rl.rally import opponent

PPOIdentity: TypeAlias = Literal["ppo_a", "ppo_b"]
PPO_IDENTITIES: tuple[PPOIdentity, PPOIdentity] = ("ppo_a", "ppo_b")
ACTION_DIM = 9
ACTION_INDEX_MAP: dict[str, dict[str, tuple[int, int, str]]] = {
    "rally": {
        "player_movements": (0, 6, "A1/A2/A3 local lateral and forward movement"),
        "ball_target": (
            6,
            8,
            "canonical target; own-side forward selects pass, opponent-side selects attack",
        ),
        "ball_aggression": (
            8,
            9,
            "scales player-to-target distance between configured minimum and full target",
        ),
    },
    "formation_setup": {
        "player_positions": (0, 6, "three normalized canonical starting positions"),
        "reserved": (
            6,
            9,
            "reserved for checkpoint-compatible rally actions; ignored during setup",
        ),
    },
}


class MatchPhase(str, Enum):
    FIRST_FORMATION = "first_formation"
    SECOND_FORMATION = "second_formation"
    RALLY = "rally"

    # Source-compatible aliases for checkpoints/tests created before neutral
    # free-ball initialization replaced the player-controlled serve.
    SERVING_FORMATION = FIRST_FORMATION
    RECEIVING_FORMATION = SECOND_FORMATION


# Half-open index ranges. The resulting observation has 73 float32 values.
OBSERVATION_INDEX_MAP: dict[str, tuple[int, int, str]] = {
    "own_positions": (0, 6, "3 canonical (lateral, forward) positions"),
    "own_velocities": (6, 12, "3 canonical local velocities"),
    "own_capabilities": (
        12,
        39,
        "9 values/player: forward/lateral/back speeds and pass/attack reach at 0/90/180 degrees",
    ),
    "opponent_positions": (39, 45, "3 canonical opponent positions"),
    "opponent_velocities": (45, 51, "3 canonical opponent velocities"),
    "ball_position": (51, 53, "canonical ball position"),
    "ball_velocity": (53, 55, "canonical ball velocity"),
    "predicted_ball_position": (55, 57, "shared predicted contact/landing point"),
    "possession": (57, 58, "+1 own, -1 opponent"),
    "contact_number": (58, 59, "contacts used divided by three"),
    "phase": (59, 62, "one-hot first setup, second setup, rally"),
    "initial_receiving_team": (
        62,
        63,
        "+1 opening ball targets own team, -1 opponent",
    ),
    "reserved_server_slots": (
        63,
        66,
        "deprecated alias for designated_receiver; zero during formation setup",
    ),
    "designated_receiver": (
        63,
        66,
        "one-hot own receiver selected by interception assist; zero during setup",
    ),
    "last_touch_player": (66, 72, "one-hot own slots followed by opponent slots"),
    "crossing_direction": (72, 73, "sign of canonical forward ball velocity"),
}
OBSERVATION_DIM = max(stop for _, stop, _ in OBSERVATION_INDEX_MAP.values())


class TeamAgentAdapter(Protocol):
    """Inference-only action provider used for the other PPO identity."""

    def predict(
        self, observation: NDArray[np.float32], *, deterministic: bool = False
    ) -> NDArray[np.float32]: ...

    def reset(self, seed: int | None = None) -> None: ...


class FrozenPPOAdapter:
    """Read-only adapter around an SB3 model for alternating update blocks."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(
        self, observation: NDArray[np.float32], *, deterministic: bool = False
    ) -> NDArray[np.float32]:
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return _validated_action(action)

    def reset(self, seed: int | None = None) -> None:
        del seed


class RandomTeamAgentAdapter:
    """Seeded continuous adapter for tests and diagnostics, never curriculum training."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def predict(
        self, observation: NDArray[np.float32], *, deterministic: bool = False
    ) -> NDArray[np.float32]:
        del observation, deterministic
        return self.rng.uniform(-1.0, 1.0, ACTION_DIM).astype(np.float32)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)


@dataclass(frozen=True)
class RewardComponents:
    scoring: float = 0.0
    successful_contact: float = 0.0
    conceded: float = 0.0
    timeout: float = 0.0

    @property
    def total(self) -> float:
        return self.scoring + self.successful_contact + self.conceded + self.timeout

    def as_dict(self) -> dict[str, float]:
        return {
            "scoring": self.scoring,
            "successful_contact": self.successful_contact,
            "conceded": self.conceded,
            "timeout": self.timeout,
            "total": self.total,
        }


@dataclass(frozen=True)
class PairedStepResult:
    observations: dict[PPOIdentity, NDArray[np.float32]]
    rewards: dict[PPOIdentity, float]
    terminated: bool
    truncated: bool
    infos: dict[PPOIdentity, dict[str, object]]


def _validated_action(action: ArrayLike) -> NDArray[np.float32]:
    value = np.asarray(action, dtype=np.float32)
    if value.shape != (ACTION_DIM,):
        raise ValueError(f"Expected action shape ({ACTION_DIM},), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("PPO actions must be finite")
    return np.clip(value, -1.0, 1.0).astype(np.float32)


def _other_identity(identity: PPOIdentity) -> PPOIdentity:
    return "ppo_b" if identity == "ppo_a" else "ppo_a"


def _phase_vector(phase: MatchPhase) -> tuple[float, float, float]:
    return tuple(float(phase is candidate) for candidate in MatchPhase)  # type: ignore[return-value]


class PairedTeamMatch:
    """Coordinates exactly PPO-A versus PPO-B for one-rally episodes."""

    def __init__(
        self,
        simulator: Volleyball3v3Env | None = None,
        *,
        reset_position_jitter: float = 0.0,
    ) -> None:
        ratio = params.PPO_DECISION_INTERVAL_SECONDS / params.SIM_DT
        if not np.isclose(ratio, round(ratio), atol=1e-12):
            raise ValueError(
                "PPO_DECISION_INTERVAL_SECONDS must be divisible by SIM_DT"
            )
        if params.PPO_DECISION_SUBSTEPS != round(ratio):
            raise ValueError("PPO_DECISION_SUBSTEPS is inconsistent with the interval")
        if reset_position_jitter < 0.0:
            raise ValueError("reset_position_jitter cannot be negative")
        self.reset_position_jitter = float(reset_position_jitter)
        self.simulator = (
            parallel_env(max_cycles=params.MAX_RALLY_STEPS)
            if simulator is None
            else simulator
        )
        self.identity_to_team: dict[PPOIdentity, Team] = {
            "ppo_a": Team.A,
            "ppo_b": Team.B,
        }
        self.team_to_identity: dict[Team, PPOIdentity] = {
            Team.A: "ppo_a",
            Team.B: "ppo_b",
        }
        self.phase = MatchPhase.FIRST_FORMATION
        self.setup_order: list[PPOIdentity] = []
        self._formation_by_team: dict[Team, FormationSelection] = {}
        self._initial_ball_target: NDArray[np.float64] | None = None
        self._seed = 0
        self._initial_receiving_was_forced = False
        self.last_interval_substeps = 0
        self.last_interval_ball_trace: list[dict[str, Any]] = []
        self._interception_assignments: dict[Team, InterceptionAssignment] = {}
        self.last_reward_components: dict[PPOIdentity, RewardComponents] = {
            identity: RewardComponents() for identity in PPO_IDENTITIES
        }

    @property
    def initial_receiving_identity(self) -> PPOIdentity:
        return self.team_to_identity[self.simulator.initial_receiving_team]

    @property
    def setup_first_identity(self) -> PPOIdentity:
        return _other_identity(self.initial_receiving_identity)

    @property
    def serving_identity(self) -> PPOIdentity:
        """Deprecated compatibility alias for the setup-first identity."""

        return self.setup_first_identity

    @property
    def receiving_identity(self) -> PPOIdentity:
        """Deprecated compatibility alias for the initial receiving identity."""

        return self.initial_receiving_identity

    @property
    def current_setup_actor(self) -> PPOIdentity | None:
        if self.phase is MatchPhase.FIRST_FORMATION:
            return self.setup_first_identity
        if self.phase is MatchPhase.SECOND_FORMATION:
            return self.initial_receiving_identity
        return None

    @property
    def done(self) -> bool:
        return self.phase is MatchPhase.RALLY and not self.simulator.rally_active

    def reset(
        self,
        *,
        seed: int,
        initial_receiving_team: Team | str | None = None,
        serving_team: Team | str | None = None,
        identity_to_team: dict[PPOIdentity, Team] | None = None,
    ) -> dict[PPOIdentity, NDArray[np.float32]]:
        self._seed = int(seed)
        if initial_receiving_team is not None and serving_team is not None:
            raise ValueError(
                "Specify initial_receiving_team, not both it and legacy serving_team"
            )
        if serving_team is not None:
            initial_receiving_team = opponent(Team(serving_team))
        self._initial_receiving_was_forced = initial_receiving_team is not None
        options: dict[str, object] = {"initial_ball_mode": "center_free_ball"}
        if initial_receiving_team is not None:
            options["initial_receiving_team"] = Team(initial_receiving_team).value
        self.simulator.reset(seed=self._seed, options=options)
        self._initial_ball_target = self.simulator.initial_ball_target

        if identity_to_team is None:
            swapped = bool(self.simulator.np_random.integers(0, 2))
            self.identity_to_team = {
                "ppo_a": Team.B if swapped else Team.A,
                "ppo_b": Team.A if swapped else Team.B,
            }
        else:
            if set(identity_to_team) != set(PPO_IDENTITIES) or set(
                identity_to_team.values()
            ) != {Team.A, Team.B}:
                raise ValueError("identity_to_team must be a one-to-one A/B assignment")
            self.identity_to_team = dict(identity_to_team)
        self.team_to_identity = {
            team: identity for identity, team in self.identity_to_team.items()
        }
        self.phase = MatchPhase.FIRST_FORMATION
        self.setup_order = []
        self._formation_by_team = {}
        self._interception_assignments = {}
        self.last_interval_substeps = 0
        self.last_interval_ball_trace = []
        self.last_reward_components = {
            identity: RewardComponents() for identity in PPO_IDENTITIES
        }
        return self.observations()

    def _formation_from_action(
        self, action: NDArray[np.float32]
    ) -> FormationSelection:
        positions = []
        for player_index in range(params.PLAYERS_PER_TEAM):
            lateral = float(action[2 * player_index]) * params.COURT_WIDTH / 2.0
            forward_control = float(action[2 * player_index + 1])
            forward = (forward_control - 1.0) * params.HALF_COURT_LENGTH / 2.0
            positions.append(np.array([lateral, forward], dtype=np.float64))
        return legalize_formation(
            FormationSelection(tuple(positions), None), serving=False
        )

    def apply_setup_action(
        self, identity: PPOIdentity, action: ArrayLike
    ) -> dict[PPOIdentity, NDArray[np.float32]]:
        if self.current_setup_actor != identity:
            raise RuntimeError(
                f"{identity} cannot act during {self.phase.value}; "
                f"current actor is {self.current_setup_actor}"
            )
        value = _validated_action(action)
        first = self.phase is MatchPhase.FIRST_FORMATION
        team = self.identity_to_team[identity]
        self._formation_by_team[team] = self._formation_from_action(value)
        self.setup_order.append(identity)
        if first:
            self.phase = MatchPhase.SECOND_FORMATION
        else:
            self._commit_formations()
            self.phase = MatchPhase.RALLY
            self._refresh_interception_assignment()
        return self.observations()

    def _commit_formations(self) -> None:
        receiving_team = self.simulator.initial_receiving_team
        other_team = opponent(receiving_team)
        formations: dict[str, NDArray[np.float64]] = {}
        for team, selection in (
            (other_team, self._formation_by_team[other_team]),
            (receiving_team, self._formation_by_team[receiving_team]),
        ):
            formations[team.value] = np.asarray(
                [
                    team_local_position_to_global(position, team)
                    for position in selection.positions
                ],
                dtype=np.float64,
            )
        self.simulator.reset(
            seed=self._seed,
            options={
                "initial_ball_mode": "center_free_ball",
                "initial_receiving_team": receiving_team.value,
                "initial_ball_target": self._initial_ball_target,
                "formations": formations,
                "reset_position_jitter": self.reset_position_jitter,
            },
        )
        if self.simulator.initial_receiving_team is not receiving_team:
            raise RuntimeError("Seeded initial-receiving-team replay changed during setup")

    def _setup_positions(
        self, identity: PPOIdentity
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        own = [np.zeros(2, dtype=np.float64) for _ in range(params.PLAYERS_PER_TEAM)]
        opponents = [
            np.zeros(2, dtype=np.float64) for _ in range(params.PLAYERS_PER_TEAM)
        ]
        if self.phase is MatchPhase.SECOND_FORMATION:
            first_team = opponent(self.simulator.initial_receiving_team)
            selection = self._formation_by_team[first_team]
            viewing_team = self.identity_to_team[identity]
            locked = [
                global_position_to_team_local(
                    team_local_position_to_global(position, first_team), viewing_team
                )
                for position in selection.positions
            ]
            if viewing_team is first_team:
                own = locked
            else:
                opponents = locked
        return own, opponents

    @staticmethod
    def _position_features(position: NDArray[np.float64]) -> list[float]:
        return [
            float(position[0] / (params.COURT_WIDTH / 2.0)),
            float(position[1] / params.HALF_COURT_LENGTH),
        ]

    @staticmethod
    def _capability_features(player: Any) -> list[float]:
        capability = player.capabilities
        speed_scale = 2.0 * params.PLAYER_FORWARD_SPEED
        values = [
            capability.forward_speed / speed_scale,
            capability.lateral_speed / speed_scale,
            capability.backward_speed / speed_scale,
        ]
        for profile in (capability.pass_profile, capability.attack_profile):
            values.extend(
                directional_reach(angle, profile) / params.MAX_COURT_REACH
                for angle in (0.0, 90.0, 180.0)
            )
        return [float(np.clip(value, 0.0, 1.0)) for value in values]

    def observation(self, identity: PPOIdentity) -> NDArray[np.float32]:
        team = self.identity_to_team[identity]
        other_team = opponent(team)
        own_ids = team_agent_ids(team)
        opponent_ids = team_agent_ids(other_team)
        features: list[float] = []

        if self.phase is MatchPhase.RALLY:
            own_positions = [
                global_position_to_team_local(
                    self.simulator.players[player_id].position, team
                )
                for player_id in own_ids
            ]
            opponent_positions = [
                global_position_to_team_local(
                    self.simulator.players[player_id].position, team
                )
                for player_id in opponent_ids
            ]
        else:
            own_positions, opponent_positions = self._setup_positions(identity)
        for position in own_positions:
            features.extend(self._position_features(position))

        speed_scale = 2.0 * params.PLAYER_FORWARD_SPEED
        for player_id in own_ids:
            velocity = (
                global_vector_to_team_local(
                    self.simulator.players[player_id].velocity, team
                )
                if self.phase is MatchPhase.RALLY
                else np.zeros(2, dtype=np.float64)
            )
            features.extend(np.clip(velocity / speed_scale, -1.0, 1.0).tolist())
        for player_id in own_ids:
            features.extend(
                self._capability_features(self.simulator.players[player_id])
            )

        for position in opponent_positions:
            features.extend(self._position_features(position))
        for player_id in opponent_ids:
            velocity = (
                global_vector_to_team_local(
                    self.simulator.players[player_id].velocity, team
                )
                if self.phase is MatchPhase.RALLY
                else np.zeros(2, dtype=np.float64)
            )
            features.extend(np.clip(velocity / speed_scale, -1.0, 1.0).tolist())

        if self.phase is MatchPhase.RALLY:
            ball_position = global_position_to_team_local(
                self.simulator.ball.position, team
            )
            ball_velocity = global_vector_to_team_local(
                self.simulator.ball.velocity, team
            )
            predicted = global_position_to_team_local(
                predict_ball_contact(self.simulator.ball).position, team
            )
        else:
            ball_position = np.zeros(2, dtype=np.float64)
            ball_velocity = np.zeros(2, dtype=np.float64)
            predicted = np.zeros(2, dtype=np.float64)
        features.extend(self._position_features(ball_position))
        features.extend(
            np.clip(ball_velocity / params.ATTACK_BALL_SPEED, -1.0, 1.0).tolist()
        )
        features.extend(self._position_features(predicted))

        receiving_team = self._flight_receiving_team()
        effective_possession = (
            self.simulator.team_in_possession
            if receiving_team is None
            else receiving_team
        )
        effective_contacts = (
            self.simulator.contacts_used
            if receiving_team is None
            or receiving_team is self.simulator.team_in_possession
            else 0
        )
        possession = 1.0 if effective_possession is team else -1.0
        contacts = effective_contacts / 3.0
        features.extend([possession, contacts, *_phase_vector(self.phase)])
        features.append(
            1.0 if self.simulator.initial_receiving_team is team else -1.0
        )

        designated_receiver = [0.0] * params.PLAYERS_PER_TEAM
        assignment = self._interception_assignments.get(team)
        if self.phase is MatchPhase.RALLY and assignment is not None:
            designated_receiver[own_ids.index(assignment.player_id)] = 1.0
        features.extend(designated_receiver)

        last_touch = [0.0] * (2 * params.PLAYERS_PER_TEAM)
        if (
            self.phase is MatchPhase.RALLY
            and self.simulator.last_touch_player is not None
        ):
            if self.simulator.last_touch_player in own_ids:
                last_touch[own_ids.index(self.simulator.last_touch_player)] = 1.0
            elif self.simulator.last_touch_player in opponent_ids:
                index = opponent_ids.index(self.simulator.last_touch_player)
                last_touch[params.PLAYERS_PER_TEAM + index] = 1.0
        features.extend(last_touch)
        local_ball_velocity = global_vector_to_team_local(
            self.simulator.ball.velocity, team
        )
        features.append(float(np.sign(local_ball_velocity[1])))

        observation = np.asarray(features, dtype=np.float32)
        if observation.shape != (OBSERVATION_DIM,):
            raise RuntimeError(
                f"Observation layout produced {observation.shape}, expected ({OBSERVATION_DIM},)"
            )
        if not np.isfinite(observation).all():
            raise RuntimeError("Observation contains NaN or infinity")
        return np.clip(observation, -1.0, 1.0).astype(np.float32)

    def observations(self) -> dict[PPOIdentity, NDArray[np.float32]]:
        return {identity: self.observation(identity) for identity in PPO_IDENTITIES}

    def _flight_receiving_team(self) -> Team | None:
        if not self.simulator.ball.airborne:
            return None
        prediction = predict_ball_contact(self.simulator.ball)
        x, y = prediction.position
        if not (0.0 <= x <= params.COURT_WIDTH and 0.0 <= y <= params.COURT_LENGTH):
            return None
        return prediction.receiving_team

    def _refresh_interception_assignment(self) -> None:
        receiving_team = self._flight_receiving_team()
        if not params.ENABLE_INTERCEPTION_ASSIST or receiving_team is None:
            self._interception_assignments = {}
            return
        ball = self.simulator.ball
        existing = self._interception_assignments.get(receiving_team)
        if existing is not None and existing.flight_id == ball.flight_id:
            self._interception_assignments = {receiving_team: existing}
            return
        target = predict_ball_contact(ball).position
        candidates: list[tuple[float, int, str]] = []
        for index, player_id in enumerate(team_agent_ids(receiving_team)):
            if (
                not params.ALLOW_CONSECUTIVE_PLAYER_CONTACTS
                and ball.last_touch_team is receiving_team
                and player_id == ball.last_touch_player
            ):
                continue
            player = self.simulator.players[player_id]
            distance = float(np.linalg.norm(target - player.position))
            candidates.append((distance, index, player_id))
        if not candidates:
            self._interception_assignments = {}
            return
        distance, _, selected = min(candidates)
        player = self.simulator.players[selected]
        self._interception_assignments = {
            receiving_team: InterceptionAssignment(
                flight_id=ball.flight_id,
                player_id=selected,
                target=target.copy(),
                initial_distance=distance,
                estimated_travel_time=estimated_travel_time(player, target),
            )
        }

    def interception_assignment(self, team: Team) -> InterceptionAssignment | None:
        """Expose the current locked receiver for observations and diagnostics."""

        return self._interception_assignments.get(team)

    def _decode_rally_action(
        self, identity: PPOIdentity, action: NDArray[np.float32]
    ) -> dict[str, dict[str, object]]:
        team = self.identity_to_team[identity]
        target = np.array(
            [
                float(action[6]) * params.COURT_WIDTH / 2.0,
                float(action[7]) * params.HALF_COURT_LENGTH,
            ],
            dtype=np.float64,
        )
        aggression = (
            params.PPO_MIN_TARGET_AGGRESSION
            + (1.0 - params.PPO_MIN_TARGET_AGGRESSION) * (float(action[8]) + 1.0) / 2.0
        )
        selected_ball_action = (
            ATTACK_ACTION if target[1] > 0.0 else PASS_ACTION
        )
        receiving_team = self._flight_receiving_team()
        effective_contacts = (
            self.simulator.contacts_used
            if receiving_team is self.simulator.team_in_possession
            else 0
        )
        decoded: dict[str, dict[str, object]] = {}
        for index, player_id in enumerate(team_agent_ids(team)):
            player = self.simulator.players[player_id]
            player_local = global_position_to_team_local(player.position, team)
            realized_request = player_local + aggression * (target - player_local)
            assignment = self._interception_assignments.get(team)
            movement = action[index * 2 : index * 2 + 2].copy()
            if assignment is not None and assignment.player_id == player_id:
                movement = movement_toward_interception(
                    player,
                    assignment.target,
                    dt=params.SIM_DT,
                )
            ball_action = NO_BALL_ACTION
            if self.simulator.ball.airborne and receiving_team is team:
                ball_action = (
                    selected_ball_action
                    if effective_contacts < 2
                    else ATTACK_ACTION
                )
            decoded[player_id] = {
                "movement": movement,
                "ball_action": ball_action,
                "target": team_local_position_to_global(realized_request, team).astype(
                    np.float32
                ),
            }
        return decoded

    def trajectory_sample(self) -> dict[str, Any]:
        """Return one world-coordinate ball/player sample for diagnostics."""

        return {
            "time": float(self.simulator.time),
            "x": float(self.simulator.ball.position[0]),
            "y": float(self.simulator.ball.position[1]),
            "players": {
                player_id: {
                    "x": float(player.position[0]),
                    "y": float(player.position[1]),
                    "team": player.team.value,
                }
                for player_id, player in self.simulator.players.items()
            },
            "designated_receivers": {
                team.value: assignment.player_id
                for team, assignment in self._interception_assignments.items()
            },
        }

    def step_interval(self, actions: dict[PPOIdentity, ArrayLike]) -> PairedStepResult:
        if self.phase is not MatchPhase.RALLY:
            raise RuntimeError("Rally actions cannot be applied during formation setup")
        if not self.simulator.rally_active:
            raise RuntimeError("The rally is finished; reset before stepping")
        if set(actions) != set(PPO_IDENTITIES):
            raise ValueError("Both PPO-A and PPO-B actions are required")
        held = {
            identity: _validated_action(actions[identity])
            for identity in PPO_IDENTITIES
        }
        contact_counts: dict[PPOIdentity, int] = {
            identity: 0 for identity in PPO_IDENTITIES
        }
        self.last_interval_substeps = 0
        self.last_interval_ball_trace = []

        for _ in range(params.PPO_DECISION_SUBSTEPS):
            self._refresh_interception_assignment()
            simulator_actions: dict[str, dict[str, object]] = {}
            for identity in PPO_IDENTITIES:
                simulator_actions.update(
                    self._decode_rally_action(identity, held[identity])
                )
            self.simulator.step(simulator_actions)
            self._refresh_interception_assignment()
            self.last_interval_substeps += 1
            self.last_interval_ball_trace.append(self.trajectory_sample())
            for event in self.simulator._step_events:
                if event["event"] == "contact":
                    team = Team(str(event["team"]))
                    contact_counts[self.team_to_identity[team]] += 1
            if not self.simulator.rally_active:
                break

        components: dict[PPOIdentity, RewardComponents] = {}
        for identity in PPO_IDENTITIES:
            scoring = 0.0
            conceded = 0.0
            timeout = 0.0
            if not self.simulator.rally_active:
                winning_team = self.simulator.rally_winner
                if winning_team is None:
                    timeout = params.REWARD_TIMEOUT
                elif winning_team is self.identity_to_team[identity]:
                    scoring = params.REWARD_SCORE
                else:
                    conceded = params.REWARD_CONCEDE
            components[identity] = RewardComponents(
                scoring=scoring,
                successful_contact=(
                    contact_counts[identity] * params.REWARD_SUCCESSFUL_CONTACT
                ),
                conceded=conceded,
                timeout=timeout,
            )
        self.last_reward_components = components
        terminated = (
            not self.simulator.rally_active and self.simulator.rally_winner is not None
        )
        truncated = (
            not self.simulator.rally_active and self.simulator.rally_winner is None
        )
        infos = {
            identity: {
                "identity": identity,
                "physical_team": self.identity_to_team[identity].value,
                "phase": self.phase.value,
                "reward_components": components[identity].as_dict(),
                "termination_reason": self.simulator.termination_reason,
                "simulator_time": self.simulator.time,
                "physics_substeps": self.last_interval_substeps,
                "successful_contacts": contact_counts[identity],
                "events": list(self.simulator._step_events),
            }
            for identity in PPO_IDENTITIES
        }
        return PairedStepResult(
            observations=self.observations(),
            rewards={
                identity: components[identity].total for identity in PPO_IDENTITIES
            },
            terminated=terminated,
            truncated=truncated,
            infos=infos,
        )

    def close(self) -> None:
        self.simulator.close()
