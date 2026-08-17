"""Explicit receive -> set -> attack rally state machine."""

from __future__ import annotations

from enum import Enum

import numpy as np

from volleyball_rl.geometry import Team
from volleyball_rl.rally import opponent

from . import params
from .attack_grid import AttackGrid, AttackSelection
from .ball_controller import BallController, FlightKind
from .models import CinemaPlayer, RoleAssignment
from .movement_controller import MovementController
from .role_assignment import assign_roles, contact_failure_probability
from .smart_defence import SmartDefencePlanner


class RallyPhase(str, Enum):
    INITIAL_DELAY = "INITIAL DELAY"
    START_BALL = "START BALL / RECEIVE PREPARATION"
    ATTACK = "ATTACK / ALL DEFENDERS PREPARE"
    RECEIVE = "RECEIVE"
    PASS_TO_SETTER = "PASS TO SETTER"
    SET_TO_ATTACKER = "SET TO ATTACKER"
    POINT = "POINT"
    RESET = "RESET TO DEFAULT"


class RallyController:
    """Own all high-level transitions; player integration remains separate."""

    def __init__(
        self,
        teams: dict[Team, list[CinemaPlayer]],
        movement: MovementController,
        ball: BallController,
        rng: np.random.Generator,
        starting_team: Team = Team.A,
        *,
        smart_defence: bool = False,
    ) -> None:
        self.teams = teams
        self.movement = movement
        self.ball = ball
        self.rng = rng
        self.smart_defence = bool(smart_defence)
        self.smart_defence_planner = SmartDefencePlanner()
        self.phase = RallyPhase.INITIAL_DELAY
        self.phase_elapsed = 0.0
        self.opening_receiving_team = Team(starting_team)
        self.next_receiving_team = Team(starting_team)
        self.receiving_team = self.next_receiving_team
        self.attacking_team = opponent(self.receiving_team)
        self.assignment: RoleAssignment | None = None
        self.last_selection: AttackSelection | None = None
        self.last_attack_duration: float | None = None
        self.impact_position: np.ndarray | None = None
        self.score = {Team.A: 0, Team.B: 0}
        self.last_point_winner: Team | None = None
        self.completed_attacks = 0
        self.started_rallies = 0
        self.successful_receives = 0
        self.event_log: list[dict[str, object]] = []
        self.pending_home_returns: dict[str, tuple[CinemaPlayer, float]] = {}
        self.smart_defence_waypoints: dict[
            str, tuple[CinemaPlayer, np.ndarray]
        ] = {}
        self.ball.ball.position = np.array(
            [
                *self._initial_ball_source(self.receiving_team),
                params.INITIAL_BALL_START_HEIGHT,
            ],
            dtype=np.float64,
        )

    def _record(self, event: str, **details: object) -> None:
        self.event_log.append({"event": event, "phase": self.phase.value, **details})

    def _transition(self, phase: RallyPhase) -> None:
        self.phase = phase
        self.phase_elapsed = 0.0
        self._record("state", state=phase.value)

    def _return_team_home(
        self,
        team: Team,
        threat_position: np.ndarray | None = None,
    ) -> None:
        threat = (
            self.ball.ball.position[:2]
            if threat_position is None
            else np.asarray(threat_position, dtype=np.float64)
        )
        planned = (
            self.smart_defence_planner.plan(self.teams[team], threat)
            if self.smart_defence
            else {}
        )
        for player in self.teams[team]:
            self.pending_home_returns.pop(player.player_id, None)
            self._start_home_return(player, planned.get(player.player_id))

    def _return_player_home(self, player: CinemaPlayer) -> None:
        threat = (
            self.impact_position
            if player.team is self.receiving_team and self.impact_position is not None
            else self.ball.ball.position[:2]
        )
        planned = (
            self.smart_defence_planner.plan(
                self.teams[player.team], threat
            ).get(player.player_id)
            if self.smart_defence
            else None
        )
        self._start_home_return(player, planned)

    def _start_home_return(
        self, player: CinemaPlayer, smart_target: np.ndarray | None
    ) -> None:
        player.return_home()
        self.smart_defence_waypoints.pop(player.player_id, None)
        if not self.smart_defence or smart_target is None:
            self.movement.set_target(player, player.default_position)
            return
        final_target = self.movement.clamp_target(smart_target, player.team)
        home_displacement = player.position - player.default_position
        distance_from_home = float(np.linalg.norm(home_displacement))
        if distance_from_home > params.SMART_DEFENCE_HOME_RADIUS:
            waypoint = player.default_position + (
                home_displacement
                / distance_from_home
                * params.SMART_DEFENCE_HOME_RADIUS
            )
            self.movement.set_target(player, waypoint)
            self.smart_defence_waypoints[player.player_id] = (
                player,
                final_target,
            )
            self._record(
                "smart_defence_radius_entry",
                player=player.player_id,
                waypoint=player.target_position.tolist(),
                final_target=final_target.tolist(),
            )
        else:
            self.movement.set_target(player, final_target)
            self._record(
                "smart_defence_target",
                player=player.player_id,
                target=player.target_position.tolist(),
            )

    def _cancel_smart_return(self, player: CinemaPlayer) -> None:
        self.smart_defence_waypoints.pop(player.player_id, None)

    def _update_smart_defence_waypoints(self) -> None:
        for player_id, (player, final_target) in tuple(
            self.smart_defence_waypoints.items()
        ):
            if (
                float(np.linalg.norm(player.position - player.target_position))
                <= params.TARGET_POSITION_TOLERANCE
            ):
                self.movement.set_target(player, final_target)
                del self.smart_defence_waypoints[player_id]
                self._record(
                    "smart_defence_final_target",
                    player=player.player_id,
                    target=player.target_position.tolist(),
                )

    def _all_players_home(self) -> bool:
        if self.smart_defence:
            return not self.smart_defence_waypoints and all(
                float(np.linalg.norm(player.position - player.target_position))
                <= params.TARGET_POSITION_TOLERANCE
                for players in self.teams.values()
                for player in players
            )
        return all(
            float(np.linalg.norm(player.position - player.default_position))
            <= params.TARGET_POSITION_TOLERANCE
            for players in self.teams.values()
            for player in players
        )

    def _hold_then_return_home(self, player: CinemaPlayer) -> None:
        """Hold a toucher for the configured delay, then redirect it home."""
        self._cancel_smart_return(player)
        self.movement.set_target(player, player.position)
        self.pending_home_returns[player.player_id] = (
            player,
            params.PLAYER_RETURN_DELAY,
        )
        self._record(
            "home_return_scheduled",
            player=player.player_id,
            delay=params.PLAYER_RETURN_DELAY,
        )

    def _update_delayed_home_returns(self, dt: float) -> None:
        for player_id, (player, remaining) in tuple(self.pending_home_returns.items()):
            remaining -= dt
            if remaining <= 0.0:
                self._return_player_home(player)
                del self.pending_home_returns[player_id]
                self._record("home_return_started", player=player.player_id)
            else:
                self.pending_home_returns[player_id] = (player, remaining)

    def _preparation_position(
        self, player: CinemaPlayer, distance: float, x_offset: float
    ) -> np.ndarray:
        y = (
            params.NET_Y - distance
            if player.team is Team.A
            else params.NET_Y + distance
        )
        target = np.array([player.default_position[0] + x_offset, y], dtype=np.float64)
        return self.movement.clamp_target(target, player.team)

    def _assign_defense(self, team: Team, impact: np.ndarray) -> RoleAssignment:
        # Before the receive, only the receiver leaves formation. The other two
        # recover toward their homes until the receiver actually contacts the ball.
        self._return_team_home(team, impact)
        assignment = assign_roles(self.teams[team], impact)
        self._cancel_smart_return(assignment.receiver)
        self.movement.set_target(assignment.receiver, impact)
        self.assignment = assignment
        self._record(
            "roles_assigned",
            team=team.value,
            receiver=assignment.receiver.player_id,
            setter=assignment.setter.player_id,
            attacker=assignment.attacker.player_id,
            impact=impact.tolist(),
        )
        return assignment

    def _start_setter_preparation(self, assignment: RoleAssignment) -> None:
        """Start only the setter when the receiver contacts the ball."""
        setter_target = self._preparation_position(
            assignment.setter,
            params.SETTER_DISTANCE_FROM_NET,
            params.SETTER_HORIZONTAL_OFFSET,
        )
        self._cancel_smart_return(assignment.setter)
        self.movement.set_target(assignment.setter, setter_target)
        self._cancel_smart_return(assignment.attacker)
        self.movement.set_target(
            assignment.attacker, assignment.attacker.default_position
        )
        self._record(
            "setter_preparation_started",
            team=assignment.receiver.team.value,
            setter=assignment.setter.player_id,
            trigger="receiver_contact",
        )

    def _start_attacker_preparation(self, assignment: RoleAssignment) -> None:
        """Start the untouched attacker when the setter contacts the ball."""
        attacker_target = self._preparation_position(
            assignment.attacker,
            params.ATTACK_PREP_DISTANCE_FROM_NET,
            params.ATTACKER_HORIZONTAL_OFFSET,
        )
        self._cancel_smart_return(assignment.attacker)
        setter_contact = assignment.setter.position
        if (
            float(np.linalg.norm(setter_contact - attacker_target))
            < params.MIN_PLAYER_SEPARATION
        ):
            direction = -1.0 if attacker_target[0] <= params.COURT_WIDTH / 2.0 else 1.0
            attacker_target[0] += direction * params.MIN_PLAYER_SEPARATION
        self.movement.set_target(assignment.attacker, attacker_target)
        self._record(
            "attacker_preparation_started",
            team=assignment.receiver.team.value,
            attacker=assignment.attacker.player_id,
            trigger="setter_contact",
        )

    @staticmethod
    def _initial_ball_source(receiving_team: Team) -> np.ndarray:
        y = (
            params.NET_Y + params.INITIAL_BALL_START_DISTANCE_FROM_NET
            if receiving_team is Team.A
            else params.NET_Y - params.INITIAL_BALL_START_DISTANCE_FROM_NET
        )
        return np.array([params.INITIAL_BALL_START_X, y], dtype=np.float64)

    def launch_start_ball(self, receiving_team: Team) -> None:
        """Feed an incoming ball so the rally begins with receive, set, attack."""
        self.receiving_team = Team(receiving_team)
        self.next_receiving_team = opponent(self.receiving_team)
        self.attacking_team = opponent(self.receiving_team)
        grid = AttackGrid(self.receiving_team)
        selection = grid.select_target(
            (player.position for player in self.teams[self.receiving_team]),
            self.rng,
            jitter=0.0,
        )
        source = self._initial_ball_source(self.receiving_team)
        self.last_selection = selection
        self.last_attack_duration = params.START_BALL_FLIGHT_DURATION
        self.impact_position = selection.target.copy()
        self.ball.launch(
            source,
            selection.target,
            start_height=params.INITIAL_BALL_START_HEIGHT,
            end_height=params.BALL_RADIUS,
            duration=params.START_BALL_FLIGHT_DURATION,
            arc_height=params.INITIAL_BALL_ARC_HEIGHT,
            kind=FlightKind.START_BALL,
        )
        self._return_team_home(self.attacking_team)
        self._assign_defense(self.receiving_team, selection.target)
        self.started_rallies += 1
        self._transition(RallyPhase.START_BALL)
        self._record(
            "start_ball_launched",
            receiving_team=self.receiving_team.value,
            source=source.tolist(),
            target_cell=selection.cell.index,
            target=selection.target.tolist(),
            duration=params.START_BALL_FLIGHT_DURATION,
            fallback=selection.fallback_level,
        )

    def launch_attack(
        self,
        team: Team,
        attacker: CinemaPlayer,
        contact_position: np.ndarray | None = None,
    ) -> None:
        """Choose open court at contact time, launch, assign all defenders."""
        self.attacking_team = Team(team)
        self.receiving_team = opponent(self.attacking_team)
        grid = AttackGrid(self.receiving_team)
        selection = grid.select_target(
            (player.position for player in self.teams[self.receiving_team]), self.rng
        )
        self.last_selection = selection
        self.last_attack_duration = params.ATTACK_FLIGHT_DURATION
        self.impact_position = selection.target.copy()
        launch_position = (
            attacker.position
            if contact_position is None
            else np.asarray(contact_position, dtype=np.float64)
        )
        self.ball.launch(
            launch_position,
            selection.target,
            start_height=params.ATTACK_CONTACT_HEIGHT,
            end_height=params.BALL_RADIUS,
            duration=params.ATTACK_FLIGHT_DURATION,
            arc_height=params.ATTACK_ARC_HEIGHT,
            kind=FlightKind.ATTACK,
        )
        for teammate in self.teams[self.attacking_team]:
            if (
                teammate is not attacker
                and teammate.player_id not in self.pending_home_returns
            ):
                self._return_player_home(teammate)
        self._hold_then_return_home(attacker)
        self._assign_defense(self.receiving_team, selection.target)
        self.completed_attacks += 1
        self._transition(RallyPhase.ATTACK)
        self._record(
            "attack_launched",
            team=self.attacking_team.value,
            attacker=attacker.player_id,
            target_cell=selection.cell.index,
            target=selection.target.tolist(),
            duration=params.ATTACK_FLIGHT_DURATION,
            fallback=selection.fallback_level,
        )

    def _contact_outcome(
        self, player: CinemaPlayer, contact_position: np.ndarray
    ) -> tuple[float, float, bool]:
        distance = float(np.linalg.norm(player.position - contact_position))
        probability = contact_failure_probability(
            distance,
            good_distance=player.contact_distance_good,
            fail_distance=player.contact_distance_fail,
        )
        return distance, probability, bool(self.rng.random() < probability)

    def _award_missed_contact_point(
        self,
        *,
        missed_by: Team,
        player: CinemaPlayer,
        contact_type: str,
        distance: float,
    ) -> None:
        self._award_point(
            winner=opponent(missed_by),
            reason=f"missed_{contact_type}",
            player=player,
            distance=distance,
        )

    def _award_point(
        self,
        *,
        winner: Team,
        reason: str,
        player: CinemaPlayer,
        distance: float,
    ) -> None:
        scoring_impact = self.ball.ball.position[:2].copy()
        self.score[winner] += 1
        self.last_point_winner = winner
        self.ball.clear_flight()
        self.ball.ball.position[2] = params.BALL_RADIUS
        for team in Team:
            self._return_team_home(team)
        self._transition(RallyPhase.POINT)
        self._record(
            "point",
            winner=winner.value,
            score=self.score.copy(),
            reason=reason,
            player=player.player_id,
            reach_profile=player.reach_profile.value,
            distance=distance,
            impact=scoring_impact.tolist(),
        )

    def _resolve_receive(self) -> None:
        if self.assignment is None or self.impact_position is None:
            raise RuntimeError("An incoming ball ended without a role assignment")
        incoming_kind = self.ball.flight.kind if self.ball.flight is not None else None
        self._transition(RallyPhase.RECEIVE)
        distance, probability, failed = self._contact_outcome(
            self.assignment.receiver, self.impact_position
        )
        attack_landed_out = (
            incoming_kind is FlightKind.ATTACK
            and AttackGrid(self.receiving_team).coordinate_to_cell(self.impact_position)
            is None
        )
        self._record(
            "receive",
            team=self.receiving_team.value,
            player=self.assignment.receiver.player_id,
            reach_profile=self.assignment.receiver.reach_profile.value,
            distance=distance,
            fail_probability=probability,
            success=not failed,
            attack_landed_out=attack_landed_out,
        )
        if failed:
            if attack_landed_out:
                self._award_point(
                    winner=self.receiving_team,
                    reason="attack_out",
                    player=self.assignment.receiver,
                    distance=distance,
                )
                return
            self._award_missed_contact_point(
                missed_by=self.receiving_team,
                player=self.assignment.receiver,
                contact_type="receive",
                distance=distance,
            )
            return

        self.successful_receives += 1
        receiver = self.assignment.receiver
        setter = self.assignment.setter
        self._hold_then_return_home(receiver)
        self._start_setter_preparation(self.assignment)
        self.ball.launch(
            self.ball.ball.position[:2],
            setter.target_position,
            start_height=params.RECEIVE_CONTACT_HEIGHT,
            end_height=params.SET_CONTACT_HEIGHT,
            duration=params.PASS_FLIGHT_DURATION,
            arc_height=params.PASS_ARC_HEIGHT,
            kind=FlightKind.PASS,
        )
        self._transition(RallyPhase.PASS_TO_SETTER)

    def _resolve_setter_contact(self) -> None:
        if self.assignment is None:
            raise RuntimeError("A pass ended without assigned roles")
        contact_position = self.ball.ball.position[:2].copy()
        distance, probability, failed = self._contact_outcome(
            self.assignment.setter, contact_position
        )
        self._record(
            "setter_contact",
            team=self.receiving_team.value,
            player=self.assignment.setter.player_id,
            reach_profile=self.assignment.setter.reach_profile.value,
            distance=distance,
            fail_probability=probability,
            success=not failed,
        )
        if failed:
            self._award_missed_contact_point(
                missed_by=self.receiving_team,
                player=self.assignment.setter,
                contact_type="set",
                distance=distance,
            )
            return
        self._hold_then_return_home(self.assignment.setter)
        self._start_attacker_preparation(self.assignment)
        self.ball.launch(
            contact_position,
            self.assignment.attacker.target_position,
            start_height=params.SET_CONTACT_HEIGHT,
            end_height=params.ATTACK_CONTACT_HEIGHT,
            duration=params.SET_FLIGHT_DURATION,
            arc_height=params.SET_ARC_HEIGHT,
            kind=FlightKind.SET,
        )
        self._transition(RallyPhase.SET_TO_ATTACKER)

    def _resolve_attacker_contact(self) -> None:
        if self.assignment is None:
            raise RuntimeError("A set ended without an attacker")
        contact_position = self.ball.ball.position[:2].copy()
        distance, probability, failed = self._contact_outcome(
            self.assignment.attacker, contact_position
        )
        self._record(
            "attacker_contact",
            team=self.receiving_team.value,
            player=self.assignment.attacker.player_id,
            reach_profile=self.assignment.attacker.reach_profile.value,
            distance=distance,
            fail_probability=probability,
            success=not failed,
        )
        if failed:
            self._award_missed_contact_point(
                missed_by=self.receiving_team,
                player=self.assignment.attacker,
                contact_type="attack",
                distance=distance,
            )
            return
        self.launch_attack(
            self.receiving_team,
            self.assignment.attacker,
            contact_position=contact_position,
        )

    def update(self, dt: float, flight_ended: bool) -> None:
        """Advance exactly one branch of the explicit state machine."""
        self._update_smart_defence_waypoints()
        self._update_delayed_home_returns(dt)
        self.phase_elapsed += dt
        if self.phase is RallyPhase.INITIAL_DELAY:
            if self.phase_elapsed >= params.INITIAL_RALLY_DELAY:
                self.launch_start_ball(self.next_receiving_team)
        elif self.phase in (RallyPhase.START_BALL, RallyPhase.ATTACK):
            if flight_ended:
                self._resolve_receive()
        elif self.phase is RallyPhase.PASS_TO_SETTER:
            if flight_ended:
                self._resolve_setter_contact()
        elif self.phase is RallyPhase.SET_TO_ATTACKER:
            if flight_ended:
                self._resolve_attacker_contact()
        elif self.phase is RallyPhase.POINT:
            if self.phase_elapsed >= params.POINT_DISPLAY_DURATION:
                self.ball.clear_flight()
                self._transition(RallyPhase.RESET)
        elif self.phase is RallyPhase.RESET:
            if (
                self.phase_elapsed >= params.RALLY_RESET_DURATION
                and self._all_players_home()
            ):
                self.launch_start_ball(self.next_receiving_team)
        elif self.phase is RallyPhase.RECEIVE:
            # RECEIVE is intentionally visible in the transition log but resolves
            # atomically into PASS or POINT in _resolve_receive().
            raise RuntimeError("RECEIVE must resolve atomically")
