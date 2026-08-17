"""Deterministic fixed-step 3v3 tactical rally simulator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, cast

import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray
from pettingzoo import ParallelEnv

from volleyball_rl import params
from volleyball_rl.ball import Ball, BallActionType
from volleyball_rl.ball_actions import (
    ActionType,
    BallTargetResult,
    maximum_target_distance,
    resolve_target,
)
from volleyball_rl.geometry import Team, signed_directional_angle
from volleyball_rl.player import Player, PlayerCapabilities
from volleyball_rl.rally import RallyState, opponent

NO_BALL_ACTION = 0
PASS_ACTION = 1
CONTROLLED_PASS_ACTION = PASS_ACTION
ATTACK_ACTION = 2
SERVE_ACTION = 3


class Volleyball3v3Env(ParallelEnv):
    """Simplified deterministic rally simulation using Prompt-2 geometry.

    Ball flights are straight tactical segments with configured travel speeds.
    Player movement still goes exclusively through ``Player.apply_movement``;
    every semantic ball target still goes through ``resolve_target`` from the
    Prompt-2 directional reach model before optional execution noise is added.
    """

    metadata: ClassVar[dict[str, object]] = {
        "name": "volleyball_tactical_3v3_v0",
        "render_modes": [],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        *,
        max_cycles: int = params.MAX_RALLY_STEPS,
        capabilities: Mapping[str, PlayerCapabilities] | None = None,
        serving_team: Team | str = Team.A,
        initial_ball_mode: str = params.INITIAL_BALL_MODE,
        reset_position_jitter: float | None = None,
        enable_target_noise: bool | None = None,
        allow_consecutive_player_contacts: bool | None = None,
    ) -> None:
        if max_cycles <= 0:
            raise ValueError("max_cycles must be positive")
        self.max_cycles = max_cycles
        self.default_serving_team = Team(serving_team)
        if initial_ball_mode not in {"center_free_ball", "legacy_serve"}:
            raise ValueError(
                "initial_ball_mode must be 'center_free_ball' or 'legacy_serve'"
            )
        self.initial_ball_mode = initial_ball_mode
        self.reset_position_jitter = (
            params.RESET_POSITION_JITTER
            if reset_position_jitter is None
            else float(reset_position_jitter)
        )
        if self.reset_position_jitter < 0.0:
            raise ValueError("reset_position_jitter cannot be negative")
        self.enable_target_noise = (
            params.ENABLE_TARGET_NOISE
            if enable_target_noise is None
            else bool(enable_target_noise)
        )
        self.allow_consecutive_player_contacts = (
            params.ALLOW_CONSECUTIVE_PLAYER_CONTACTS
            if allow_consecutive_player_contacts is None
            else bool(allow_consecutive_player_contacts)
        )

        self.possible_agents = [
            *(f"team_a_{index}" for index in range(1, params.PLAYERS_PER_TEAM + 1)),
            *(f"team_b_{index}" for index in range(1, params.PLAYERS_PER_TEAM + 1)),
        ]
        self.agents = self.possible_agents[:]
        self._agent_indices = {
            agent: index for index, agent in enumerate(self.possible_agents)
        }
        self._capability_overrides = dict(capabilities or {})
        unknown_agents = set(self._capability_overrides) - set(self.possible_agents)
        if unknown_agents:
            raise ValueError(
                f"Capabilities supplied for unknown agents: {sorted(unknown_agents)}"
            )

        def make_action_space() -> spaces.Dict:
            return spaces.Dict(
                {
                    "movement": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
                    "ball_action": spaces.Discrete(4),
                    "target": spaces.Box(
                        low=np.array([0.0, 0.0], dtype=np.float32),
                        high=np.array(
                            [params.COURT_WIDTH, params.COURT_LENGTH], dtype=np.float32
                        ),
                        dtype=np.float32,
                    ),
                }
            )

        all_capabilities = [PlayerCapabilities(), *self._capability_overrides.values()]
        max_speed = max(
            max(
                capability.forward_speed,
                capability.lateral_speed,
                capability.backward_speed,
            )
            for capability in all_capabilities
        )
        observation_low = np.array(
            [0.0, 0.0] * len(self.possible_agents) + [-max_speed, -max_speed, -1.0],
            dtype=np.float32,
        )
        observation_high = np.array(
            [params.COURT_WIDTH, params.COURT_LENGTH] * len(self.possible_agents)
            + [max_speed, max_speed, 1.0],
            dtype=np.float32,
        )
        self._action_spaces = {
            agent: make_action_space() for agent in self.possible_agents
        }
        self._observation_spaces = {
            agent: spaces.Box(observation_low, observation_high, dtype=np.float32)
            for agent in self.possible_agents
        }

        self.players: dict[str, Player] = {}
        self.ball = Ball()
        self.rally = RallyState(self.default_serving_team, self.default_serving_team)
        self._serving_player = "team_a_1"
        self._initial_receiving_team = Team.B
        self._initial_ball_target: NDArray[np.float64] | None = None
        self.event_log: list[dict[str, object]] = []
        self._step_events: list[dict[str, object]] = []
        self.cycle = 0
        self.time = 0.0
        self.np_random = np.random.default_rng()

    @property
    def serving_team(self) -> Team:
        return self.rally.serving_team

    @property
    def team_in_possession(self) -> Team:
        return self.rally.team_in_possession

    @property
    def contacts_used(self) -> int:
        return self.rally.contacts_used

    @property
    def last_touch_player(self) -> str | None:
        return self.rally.last_touch_player

    @property
    def rally_active(self) -> bool:
        return self.rally.rally_active

    @property
    def rally_winner(self) -> Team | None:
        return self.rally.rally_winner

    @property
    def termination_reason(self) -> str | None:
        return self.rally.termination_reason

    @property
    def serving_player(self) -> str:
        return self._serving_player

    @property
    def initial_receiving_team(self) -> Team:
        """Team toward which the neutral opening ball is travelling."""

        return self._initial_receiving_team

    @property
    def initial_ball_target(self) -> NDArray[np.float64] | None:
        return (
            None
            if self._initial_ball_target is None
            else self._initial_ball_target.copy()
        )

    def action_space(self, agent: str) -> spaces.Space[Any]:
        return self._action_spaces[agent]

    def observation_space(self, agent: str) -> spaces.Space[Any]:
        return self._observation_spaces[agent]

    def _initial_players(
        self,
        jitter: float,
        formations: Mapping[Team | str, ArrayLike] | None = None,
    ) -> dict[str, Player]:
        players: dict[str, Player] = {}
        for team, default_positions in (
            (Team.A, params.TEAM_A_START_POSITIONS),
            (Team.B, params.TEAM_B_START_POSITIONS),
        ):
            positions: ArrayLike = default_positions
            if formations is not None:
                supplied = None
                for key in (team, team.value, team.value.lower()):
                    if key in formations:
                        supplied = formations[key]
                        break
                if supplied is None:
                    raise ValueError(f"Missing formation for Team {team.value}")
                positions_array = np.asarray(supplied, dtype=np.float64)
                if positions_array.shape != (params.PLAYERS_PER_TEAM, 2):
                    raise ValueError(
                        f"Team {team.value} formation must have shape "
                        f"({params.PLAYERS_PER_TEAM}, 2)"
                    )
                if not np.isfinite(positions_array).all():
                    raise ValueError("Formation positions must be finite")
                positions = positions_array
            for index, base_position in enumerate(positions, start=1):
                agent = f"team_{team.value.lower()}_{index}"
                position = np.asarray(base_position, dtype=np.float64).copy()
                y_min, y_max = (
                    (0.0, params.NET_Y)
                    if team is Team.A
                    else (params.NET_Y, params.COURT_LENGTH)
                )
                if formations is not None and not (
                    0.0 <= position[0] <= params.COURT_WIDTH
                    and y_min <= position[1] <= y_max
                ):
                    raise ValueError(
                        f"Formation places {agent} outside its legal court side"
                    )
                if jitter > 0.0:
                    position += self.np_random.uniform(-jitter, jitter, size=2)
                position[0] = np.clip(position[0], 0.0, params.COURT_WIDTH)
                position[1] = np.clip(position[1], y_min, y_max)
                players[agent] = Player(
                    player_id=agent,
                    team=team,
                    position=position,
                    capabilities=self._capability_overrides.get(
                        agent, PlayerCapabilities()
                    ),
                )
        return players

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict[str, object]]]:
        options = options or {}
        self.np_random = np.random.default_rng(seed)
        initial_ball_mode = str(options.get("initial_ball_mode", self.initial_ball_mode))
        if initial_ball_mode not in {"center_free_ball", "legacy_serve"}:
            raise ValueError(
                "initial_ball_mode must be 'center_free_ball' or 'legacy_serve'"
            )
        if initial_ball_mode == "center_free_ball":
            if "initial_receiving_team" in options:
                initial_receiving_team = Team(options["initial_receiving_team"])
            else:
                initial_receiving_team = sample_serving_team(self.np_random)
            serving_team = opponent(initial_receiving_team)
            if "initial_ball_target" in options:
                initial_target = self._validated_initial_ball_target(
                    options["initial_ball_target"], initial_receiving_team
                )
            else:
                initial_target = self._sample_initial_ball_target(
                    initial_receiving_team
                )
        else:
            if bool(options.get("randomize_serving_team", False)):
                serving_team = sample_serving_team(self.np_random)
            else:
                serving_team = Team(
                    options.get("serving_team", self.default_serving_team)
                )
            initial_receiving_team = opponent(serving_team)
            initial_target = None
        jitter = float(options.get("reset_position_jitter", self.reset_position_jitter))
        if jitter < 0.0:
            raise ValueError("reset_position_jitter cannot be negative")
        self.agents = self.possible_agents[:]
        formations = options.get("formations")
        if formations is not None and not isinstance(formations, Mapping):
            raise ValueError("formations must map team names to three global positions")
        self.players = self._initial_players(jitter, formations)
        possession = (
            initial_receiving_team
            if initial_ball_mode == "center_free_ball"
            else serving_team
        )
        self.rally = RallyState(serving_team, possession)
        self._initial_receiving_team = initial_receiving_team
        self._initial_ball_target = (
            None if initial_target is None else initial_target.copy()
        )
        self.cycle = 0
        self.time = 0.0
        default_server = f"team_{serving_team.value.lower()}_1"
        server = str(options.get("serving_player", default_server))
        if server not in self.players or self.players[server].team is not serving_team:
            raise ValueError(
                "serving_player must identify a player on the serving team"
            )
        self._serving_player = server
        if formations is not None and initial_ball_mode == "legacy_serve":
            backline_y = 0.0 if serving_team is Team.A else params.COURT_LENGTH
            self.players[server].position[1] = backline_y
            self.players[server].velocity = np.zeros(2, dtype=np.float64)
        self.event_log = []
        self._step_events = []
        if initial_ball_mode == "center_free_ball":
            assert initial_target is not None
            self._initialize_center_free_ball(initial_receiving_team, initial_target)
            self._log(
                "rally_start",
                initial_ball_mode=initial_ball_mode,
                initial_receiving_team=initial_receiving_team.value,
            )
            self._log(
                "initial_ball_launch",
                position=self.ball.position.tolist(),
                target=initial_target.tolist(),
                receiving_team=initial_receiving_team.value,
                speed=params.INITIAL_FREE_BALL_SPEED,
            )
        else:
            self.ball = Ball(
                position=self.players[server].position.copy(),
                owning_team=serving_team,
            )
            self._log("rally_start", serving_team=serving_team.value, server=server)
        if seed is not None:
            for index, agent in enumerate(self.possible_agents):
                self.action_space(agent).seed(seed + index)
                self.observation_space(agent).seed(seed + index)
        observations = self._observations(self.agents)
        infos = self._infos(self.agents)
        return observations, infos

    def _sample_initial_ball_target(
        self, receiving_team: Team
    ) -> NDArray[np.float64]:
        back_third_depth = (
            params.HALF_COURT_LENGTH
            * params.INITIAL_FREE_BALL_BACK_THIRD_FRACTION
        )
        lateral_sample = self.np_random.uniform(0.0, params.COURT_WIDTH)
        baseline_depth = self.np_random.uniform(0.0, back_third_depth)
        # Mirrored targets for a fixed seed produce identical canonical-local
        # observations on Team A and Team B.
        target_x = (
            lateral_sample
            if receiving_team is Team.A
            else params.COURT_WIDTH - lateral_sample
        )
        target_y = (
            baseline_depth
            if receiving_team is Team.A
            else params.COURT_LENGTH - baseline_depth
        )
        return np.array(
            [
                target_x,
                target_y,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _validated_initial_ball_target(
        value: object, receiving_team: Team
    ) -> NDArray[np.float64]:
        target = np.asarray(value, dtype=np.float64)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise ValueError("initial_ball_target must be a finite 2D point")
        back_third_depth = (
            params.HALF_COURT_LENGTH
            * params.INITIAL_FREE_BALL_BACK_THIRD_FRACTION
        )
        legal_y = (
            0.0 <= target[1] <= back_third_depth
            if receiving_team is Team.A
            else params.COURT_LENGTH - back_third_depth
            <= target[1]
            <= params.COURT_LENGTH
        )
        if not 0.0 <= target[0] <= params.COURT_WIDTH or not legal_y:
            raise ValueError(
                "initial_ball_target must lie in the receiving team's back third"
            )
        return target.copy()

    def _initialize_center_free_ball(
        self,
        receiving_team: Team,
        target: NDArray[np.float64],
    ) -> None:
        center = np.array(
            [params.COURT_WIDTH / 2.0, params.NET_Y], dtype=np.float64
        )
        displacement = target - center
        distance = float(np.linalg.norm(displacement))
        if distance <= 1e-12:
            raise RuntimeError("Initial free-ball target cannot equal court center")
        source_team = opponent(receiving_team)
        self.ball = Ball(
            position=center,
            velocity=(
                displacement / distance * params.INITIAL_FREE_BALL_SPEED
            ),
            airborne=True,
            owning_team=receiving_team,
            last_touch_team=source_team,
            last_touch_player=None,
            requested_target=target.copy(),
            realized_target=target.copy(),
            action_type=BallActionType.FREE_BALL,
            flight_time_remaining=distance / params.INITIAL_FREE_BALL_SPEED,
            crossed_net_this_flight=True,
            launch_position=center.copy(),
            flight_id=1,
        )

    def step(
        self,
        actions: Mapping[str, Mapping[str, Any]],
    ) -> tuple[
        dict[str, NDArray[np.float32]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, object]],
    ]:
        if not self.agents:
            raise RuntimeError(
                "step() called after the environment finished; call reset()"
            )
        stepping_agents = self.agents[:]
        if set(actions) != set(stepping_agents):
            raise ValueError("Actions must be supplied for every active agent")
        self._step_events = []

        for agent in stepping_agents:
            self.players[agent].apply_movement(
                actions[agent]["movement"], dt=params.SIM_DT
            )

        self.time += params.SIM_DT
        pre_evaluated = self._pre_evaluate_actions(actions)
        if self.rally_active:
            if self.ball.airborne:
                self._advance_ball(actions)
            elif self.ball.last_touch_team is None:
                self._attempt_serve(actions)

        self.cycle += 1
        timed_out_by_steps = self.rally_active and self.cycle >= self.max_cycles
        timed_out_by_seconds = (
            self.rally_active and self.time >= params.MAX_RALLY_SECONDS - 1e-12
        )
        timed_out = timed_out_by_steps or timed_out_by_seconds
        if timed_out:
            reason = "max_rally_steps" if timed_out_by_steps else "max_rally_seconds"
            self._end_rally(None, reason, completed_steps=self.cycle)

        observations = self._observations(stepping_agents)
        rewards = {agent: 0.0 for agent in stepping_agents}
        normal_termination = not self.rally_active and not timed_out
        terminations = {agent: normal_termination for agent in stepping_agents}
        truncations = {agent: timed_out for agent in stepping_agents}
        infos = self._infos(stepping_agents, pre_evaluated)
        if not self.rally_active:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def evaluate_ball_target(
        self,
        agent: str,
        target: NDArray[np.float64],
        action_type: str,
    ) -> BallTargetResult:
        """Expose the unchanged Prompt-2 target geometry for diagnostics."""
        if action_type not in {"pass", "attack"}:
            raise ValueError("action_type must be 'pass' or 'attack'")
        return resolve_target(
            self.players[agent], target, cast(ActionType, action_type)
        )

    def _attempt_serve(self, actions: Mapping[str, Mapping[str, Any]]) -> None:
        server = self.serving_player
        if int(actions[server]["ball_action"]) != SERVE_ACTION:
            self.ball.position = self.players[server].position.copy()
            return
        launch = self._launch_ball_action(
            self.players[server],
            BallActionType.SERVE,
            actions[server]["target"],
        )
        if launch is not None and self.rally_active:
            self._log("serve", team=self.serving_team.value, player=server, **launch)

    def _advance_ball(self, actions: Mapping[str, Mapping[str, Any]]) -> None:
        if self.ball.realized_target is None:
            self._fault("invalid_ball_state", self.ball.last_touch_team)
            return
        previous = self.ball.position.copy()
        if params.SIM_DT + 1e-12 >= self.ball.flight_time_remaining:
            self.ball.position = self.ball.realized_target.copy()
            self.ball.flight_time_remaining = 0.0
            arrived = True
        else:
            self.ball.position = self.ball.position + self.ball.velocity * params.SIM_DT
            self.ball.flight_time_remaining -= params.SIM_DT
            arrived = False
        self._detect_net_crossing(previous, self.ball.position)
        if arrived and self.rally_active:
            self._handle_ball_arrival(actions)

    def _detect_net_crossing(
        self, previous: NDArray[np.float64], current: NDArray[np.float64]
    ) -> None:
        if self.ball.crossed_net_this_flight:
            return
        delta_y = current[1] - previous[1]
        crossed_toward_b = delta_y > 0.0 and previous[1] < params.NET_Y <= current[1]
        crossed_toward_a = delta_y < 0.0 and previous[1] > params.NET_Y >= current[1]
        if not (crossed_toward_a or crossed_toward_b):
            return
        fraction = (params.NET_Y - previous[1]) / (current[1] - previous[1])
        crossing_x = previous[0] + fraction * (current[0] - previous[0])
        receiving_team = Team.B if crossed_toward_b else Team.A
        self.ball.crossed_net_this_flight = True
        self.ball.owning_team = receiving_team
        self.rally.team_in_possession = receiving_team
        self.rally.contacts_used = 0
        self._log(
            "ball_crossed_net",
            position=[float(crossing_x), params.NET_Y],
            receiving_team=receiving_team.value,
            contacts_reset_to=0,
        )

    def _handle_ball_arrival(self, actions: Mapping[str, Mapping[str, Any]]) -> None:
        self.ball.airborne = False
        self.ball.velocity = np.zeros(2, dtype=np.float64)
        action_type = self.ball.action_type
        if action_type is None or self.ball.last_touch_team is None:
            self._fault("invalid_ball_state", self.ball.last_touch_team)
            return

        if not self._inside_court(self.ball.position):
            self._log(
                "ball_landed",
                position=self.ball.position.tolist(),
                in_bounds=False,
            )
            self._fault(f"{action_type.value}_out", self.ball.last_touch_team)
            return

        if action_type in {BallActionType.SERVE, BallActionType.ATTACK} and not (
            self.ball.crossed_net_this_flight
        ):
            self._log(
                "ball_landed", position=self.ball.position.tolist(), in_bounds=True
            )
            self._fault(
                f"{action_type.value}_failed_to_cross_net", self.ball.last_touch_team
            )
            return

        physical_candidates = self._contact_candidates(self.rally.team_in_possession)
        actionable: list[tuple[float, int, str]] = []
        consecutive_attempt: str | None = None
        for distance, index, agent in physical_candidates:
            action_code = int(actions[agent]["ball_action"])
            if action_code not in {PASS_ACTION, ATTACK_ACTION}:
                continue
            if (
                not self.allow_consecutive_player_contacts
                and agent == self.rally.last_touch_player
            ):
                consecutive_attempt = agent
                continue
            actionable.append((distance, index, agent))

        candidate_log = [
            {"player": agent, "distance": float(distance)}
            for distance, _, agent in physical_candidates
        ]
        if actionable:
            _, _, selected = min(actionable)
            self._perform_contact(selected, actions[selected], candidate_log)
            return
        if consecutive_attempt is not None:
            self._fault(
                "consecutive_player_contact",
                self.rally.team_in_possession,
                candidate_players=candidate_log,
                player=consecutive_attempt,
            )
            return

        self._log(
            "ball_landed",
            position=self.ball.position.tolist(),
            in_bounds=True,
            candidate_players=candidate_log,
        )
        self._end_rally(
            opponent(self.rally.team_in_possession),
            "ball_landed_in",
        )

    def _contact_candidates(self, team: Team) -> list[tuple[float, int, str]]:
        maximum_distance = params.PLAYER_CONTACT_RADIUS + params.PLAYER_REACTION_MARGIN
        candidates: list[tuple[float, int, str]] = []
        for agent in self.possible_agents:
            player = self.players[agent]
            if player.team is not team:
                continue
            distance = float(np.linalg.norm(player.position - self.ball.position))
            if distance <= maximum_distance + 1e-12:
                candidates.append((distance, self._agent_indices[agent], agent))
        return sorted(candidates)

    def _perform_contact(
        self,
        agent: str,
        action: Mapping[str, Any],
        candidate_players: list[dict[str, object]],
    ) -> None:
        player = self.players[agent]
        contact_number = self.rally.contacts_used + 1
        if contact_number > 3:
            self._fault(
                "fourth_contact",
                player.team,
                player=agent,
                contact_number=contact_number,
                candidate_players=candidate_players,
            )
            return
        action_code = int(action["ball_action"])
        # The third consecutive team contact is always a return/attack. Enforce
        # this in the simulator itself so direct policies cannot bypass the PPO
        # adapter's equivalent action decoding rule.
        semantic = (
            BallActionType.ATTACK
            if contact_number == 3 or action_code == ATTACK_ACTION
            else BallActionType.CONTROLLED_PASS
        )
        self.rally.contacts_used = contact_number
        self.rally.last_touch_player = agent
        launch = self._launch_ball_action(player, semantic, action["target"])
        if launch is None:
            return
        self._log(
            "contact",
            team=player.team.value,
            player=agent,
            contact_number=contact_number,
            action_type=semantic.value,
            player_position=player.position.tolist(),
            candidate_players=candidate_players,
            **launch,
        )

    def _launch_ball_action(
        self,
        player: Player,
        semantic: BallActionType,
        requested_target: ArrayLike,
    ) -> dict[str, object] | None:
        requested = np.asarray(requested_target, dtype=np.float64)
        geometry_action: ActionType = (
            "pass" if semantic is BallActionType.CONTROLLED_PASS else "attack"
        )
        local_requested = player.global_to_local(requested - player.position)
        directional_angle = signed_directional_angle(local_requested)
        allowed_reach = maximum_target_distance(player, requested, geometry_action)
        actual_distance = float(np.linalg.norm(requested - player.position))
        resolved = resolve_target(player, requested, geometry_action)
        self._log(
            "requested_ball_target",
            team=player.team.value,
            player=player.player_id,
            action_type=semantic.value,
            target=requested.tolist(),
            directional_angle=directional_angle,
            allowed_reach=allowed_reach,
            actual_distance=actual_distance,
        )
        if resolved.resolved_target is None:
            self._log(
                "realized_ball_target",
                team=player.team.value,
                player=player.player_id,
                action_type=semantic.value,
                target=None,
            )
            self._fault("unreachable_target", player.team, player=player.player_id)
            return None

        realized = resolved.resolved_target.copy()
        if self.enable_target_noise:
            realized += self.np_random.normal(
                0.0, self._target_noise_std(semantic), size=2
            )
        self._log(
            "realized_ball_target",
            team=player.team.value,
            player=player.player_id,
            action_type=semantic.value,
            target=realized.tolist(),
            reach_clipped=resolved.clipped,
        )

        displacement = realized - player.position
        distance = float(np.linalg.norm(displacement))
        if distance <= 1e-12:
            self._fault("zero_length_ball_action", player.team, player=player.player_id)
            return None
        speed = self._ball_speed(semantic)
        self.ball.position = player.position.copy()
        self.ball.velocity = displacement / distance * speed
        self.ball.airborne = True
        self.ball.owning_team = player.team
        self.ball.last_touch_team = player.team
        self.ball.last_touch_player = player.player_id
        self.ball.requested_target = requested.copy()
        self.ball.realized_target = realized
        self.ball.action_type = semantic
        self.ball.flight_time_remaining = distance / speed
        self.ball.crossed_net_this_flight = False
        self.ball.launch_position = player.position.copy()
        self.ball.flight_id += 1
        return {
            "requested_target": requested.tolist(),
            "realized_target": realized.tolist(),
            "directional_angle": directional_angle,
            "allowed_reach": allowed_reach,
            "actual_distance": actual_distance,
            "reach_clipped": resolved.clipped,
        }

    def _pre_evaluate_actions(
        self, actions: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, BallTargetResult]:
        """Preserve Prompt-2 diagnostic info without treating every action as contact."""
        evaluated: dict[str, BallTargetResult] = {}
        for agent, action in actions.items():
            code = int(action["ball_action"])
            if code == PASS_ACTION:
                evaluated[agent] = resolve_target(
                    self.players[agent], action["target"], "pass"
                )
            elif code in {ATTACK_ACTION, SERVE_ACTION}:
                evaluated[agent] = resolve_target(
                    self.players[agent], action["target"], "attack"
                )
        return evaluated

    def _target_noise_std(self, action_type: BallActionType) -> float:
        if action_type is BallActionType.SERVE:
            return params.SERVE_TARGET_STD
        if action_type is BallActionType.CONTROLLED_PASS:
            return params.PASS_TARGET_STD
        return params.ATTACK_TARGET_STD

    @staticmethod
    def _ball_speed(action_type: BallActionType) -> float:
        if action_type is BallActionType.SERVE:
            return params.SERVE_BALL_SPEED
        if action_type is BallActionType.CONTROLLED_PASS:
            return params.PASS_BALL_SPEED
        return params.ATTACK_BALL_SPEED

    @staticmethod
    def _inside_court(position: NDArray[np.float64]) -> bool:
        return bool(
            0.0 <= position[0] <= params.COURT_WIDTH
            and 0.0 <= position[1] <= params.COURT_LENGTH
        )

    def _fault(
        self,
        reason: str,
        offending_team: Team | None,
        **details: object,
    ) -> None:
        self._log(
            "fault",
            reason=reason,
            offending_team=None if offending_team is None else offending_team.value,
            **details,
        )
        winner = None if offending_team is None else opponent(offending_team)
        self._end_rally(winner, reason)

    def _end_rally(
        self,
        winner: Team | None,
        reason: str,
        *,
        completed_steps: int | None = None,
    ) -> None:
        if not self.rally.rally_active:
            return
        self.rally.rally_active = False
        self.rally.rally_winner = winner
        self.rally.termination_reason = reason
        self.ball.airborne = False
        self.ball.velocity = np.zeros(2, dtype=np.float64)
        self.ball.flight_time_remaining = 0.0
        self._log(
            "rally_end",
            winner=None if winner is None else winner.value,
            reason=reason,
            steps=self.cycle + 1 if completed_steps is None else completed_steps,
        )

    def _log(self, event: str, **payload: object) -> None:
        record: dict[str, object] = {
            "event": event,
            "time": float(self.time),
            **payload,
        }
        self.event_log.append(record)
        self._step_events.append(record)

    def _infos(
        self,
        agents: list[str],
        evaluated: Mapping[str, BallTargetResult] | None = None,
    ) -> dict[str, dict[str, object]]:
        evaluated = evaluated or {}
        infos: dict[str, dict[str, object]] = {}
        for agent in agents:
            info: dict[str, object] = {
                "team": self.players[agent].team.value,
                "rally": self.rally.snapshot(),
                "ball": self.ball.snapshot(),
                "events": list(self._step_events),
            }
            if agent in evaluated:
                info["ball_target"] = evaluated[agent].as_info()
            infos[agent] = info
        return infos

    def _observations(self, agents: list[str]) -> dict[str, NDArray[np.float32]]:
        # Preserve the Prompt-2 observation contract while rally mechanics mature.
        all_positions = np.concatenate(
            [self.players[agent].position for agent in self.possible_agents]
        )
        observations: dict[str, NDArray[np.float32]] = {}
        for agent in agents:
            player = self.players[agent]
            team_indicator = 1.0 if player.team is Team.A else -1.0
            observations[agent] = np.concatenate(
                [all_positions, player.velocity, np.array([team_indicator])]
            ).astype(np.float32)
        return observations

    def close(self) -> None:
        """No graphical resources exist in this headless simulator."""


def parallel_env(**kwargs: Any) -> Volleyball3v3Env:
    """PettingZoo-style constructor for the parallel rally environment."""
    return Volleyball3v3Env(**kwargs)


def sample_serving_team(rng: np.random.Generator) -> Team:
    """Sample a serving side uniformly from an explicitly owned RNG."""

    return Team.A if int(rng.integers(0, 2)) == 0 else Team.B
