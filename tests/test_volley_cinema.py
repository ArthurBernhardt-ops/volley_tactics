from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from volleyball_rl.geometry import Team
from volley_cinema import params
from volley_cinema.analysis import analyze_games, save_analysis
from volley_cinema.attack_grid import AttackGrid
from volley_cinema.ball_controller import FlightKind
from volley_cinema.coverage import CoverageTracker, total_reach_profile_outline
from volley_cinema.interactive import (
    BestOfResult,
    CompletedGame,
    ConfigurationScreen,
    HeatmapAccumulator,
    InteractiveConfiguration,
    KingOfHillState,
    SeriesScoreboard,
    TournamentPlacementScreen,
    TournamentState,
    interactive_position_to_tile,
    interactive_tile_to_position,
    interactive_game_is_complete,
    mirrored_interactive_tile,
    neighbouring_interactive_tiles,
    random_game_seeds,
    random_tournament_tile,
    run_best_of_games,
    run_king_of_the_hill,
    run_tournament,
    snap_interactive_position,
    show_ball_impact_heatmap,
    show_position_heatmap,
    tournament_summary,
)
from volley_cinema.main import main as cinema_main
from volley_cinema.models import CinemaPlayer, ReachProfile, reach_bounds
from volley_cinema.optimization import (
    OptimizationHeatmaps,
    create_optimization_directory,
    evaluate_position_game,
    optimize_team_a_positions,
    save_optimization,
)
from volley_cinema.role_assignment import assign_roles, contact_failure_probability
from volley_cinema.run_output import create_run_directory, save_run
from volley_cinema.simulation import VolleyballCinema
from volley_cinema.smart_defence import SmartDefencePlanner
from volley_cinema.visualization import CinemaRenderer, RealtimeStepper, gradient_trajectory


def test_nine_by_nine_grid_has_81_cells_and_correct_centres() -> None:
    grid_a = AttackGrid(Team.A)
    grid_b = AttackGrid(Team.B)
    assert len(grid_a.cells) == len(grid_b.cells) == 81
    assert grid_a.coordinate_to_cell(grid_a.cell((4, 6)).center) == (4, 6)
    assert grid_b.coordinate_to_cell(grid_b.cell((4, 6)).center) == (4, 6)
    assert grid_a.cell((4, 6)).distance_from_net == pytest.approx(
        grid_b.cell((4, 6)).distance_from_net
    )


def test_grid_excludes_occupied_cell_and_all_eight_neighbours() -> None:
    grid = AttackGrid(Team.B)
    occupied = {(4, 4)}
    excluded = grid.excluded_cells(occupied)
    assert excluded == {(ix, iy) for ix in range(3, 6) for iy in range(3, 6)}


def test_boundary_and_overlapping_grid_exclusions() -> None:
    grid = AttackGrid(Team.A)
    assert grid.excluded_cells({(0, 0)}) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    excluded = grid.excluded_cells({(4, 4), (5, 4)})
    assert len(excluded) == 12


def test_attack_target_jitter_is_not_clipped_at_court_boundary() -> None:
    class EdgeJitterRng:
        @staticmethod
        def integers(_high: int) -> int:
            return 0

        @staticmethod
        def uniform(_low: float, _high: float, size: int) -> np.ndarray:
            assert size == 2
            return np.array([-0.75, 0.0])

    grid = AttackGrid(Team.A)
    selection = grid.select_target([], EdgeJitterRng(), jitter=0.75)

    assert selection.cell.index == (0, 0)
    assert selection.target[0] == pytest.approx(-0.25)
    assert grid.coordinate_to_cell(selection.target) is None


def test_grid_fallback_levels_never_fail() -> None:
    rng = np.random.default_rng(3)
    one_cell = AttackGrid(Team.B, size=1)
    selection = one_cell.select_target([(4.5, 13.5)], rng)
    assert selection.fallback_level == 2
    assert selection.cell.index == (0, 0)

    two_cell = AttackGrid(Team.B, size=2)
    selection = two_cell.select_target(
        [two_cell.cell((0, 0)).center], rng, exclusion_radius=10
    )
    assert selection.fallback_level == 1
    assert selection.cell.index != (0, 0)


def test_each_ball_flight_uses_its_explicit_duration() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assignment = simulation.rally.assignment
    impact = simulation.rally.impact_position
    assert assignment is not None and impact is not None
    assignment.receiver.position = impact.copy()
    assignment.receiver.velocity.fill(0.0)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.ATTACK
    assert simulation.ball.flight.duration == pytest.approx(
        params.ATTACK_FLIGHT_DURATION
    )

    simulation.run_for(params.ATTACK_FLIGHT_DURATION + 0.05)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.PASS
    assert simulation.ball.flight.duration == pytest.approx(params.PASS_FLIGHT_DURATION)

    assignment.setter.position = assignment.setter.target_position.copy()
    assignment.setter.velocity.fill(0.0)
    simulation.run_for(params.PASS_FLIGHT_DURATION + 0.05)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.SET
    assert simulation.ball.flight.duration == pytest.approx(params.SET_FLIGHT_DURATION)


def test_initial_ball_starts_off_net_and_forces_receive_set_before_attack() -> None:
    simulation = VolleyballCinema(seed=42, starting_team=Team.A)
    assert simulation.ball.ball.position[1] == pytest.approx(
        params.NET_Y + params.INITIAL_BALL_START_DISTANCE_FROM_NET
    )
    assert simulation.ball.ball.position[1] != pytest.approx(params.NET_Y)

    simulation.run_for(params.INITIAL_RALLY_DELAY + 0.1)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.START_BALL
    assert simulation.ball.flight.duration == pytest.approx(
        params.START_BALL_FLIGHT_DURATION
    )
    assert simulation.rally.completed_attacks == 0

    simulation.run_for(params.START_BALL_FLIGHT_DURATION + 0.05)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.PASS
    assert simulation.rally.completed_attacks == 0

    assignment = simulation.rally.assignment
    assert assignment is not None
    assignment.setter.position = assignment.setter.target_position.copy()
    assignment.setter.velocity.fill(0.0)
    simulation.run_for(params.PASS_FLIGHT_DURATION + 0.05)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.SET
    assert simulation.rally.completed_attacks == 0

    assignment.attacker.position = assignment.attacker.target_position.copy()
    assignment.attacker.velocity.fill(0.0)
    simulation.run_for(params.SET_FLIGHT_DURATION + 0.05)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.ATTACK
    assert simulation.rally.completed_attacks == 1
    events = [event["event"] for event in simulation.rally.event_log]
    assert events.index("start_ball_launched") < events.index("receive")
    assert events.index("receive") < events.index("attack_launched")


def test_default_formation_places_player_two_front_and_one_three_back() -> None:
    simulation = VolleyballCinema(seed=4)
    for team in Team:
        depths = [
            abs(player.default_position[1] - params.NET_Y)
            for player in simulation.players[team]
        ]
        assert depths[1] < depths[0]
        assert depths[1] < depths[2]


def test_smart_defence_targets_follow_strike_arcs_and_cover_court_thirds() -> None:
    simulation = VolleyballCinema(seed=4, smart_defence=True)
    planner = SmartDefencePlanner()
    left_threat = planner.plan(simulation.players[Team.A], [1.0, 15.0])
    right_threat = planner.plan(simulation.players[Team.A], [8.0, 15.0])
    projected_left_threat = np.array([1.0, 3.0])
    front_player = min(
        simulation.players[Team.A],
        key=lambda player: abs(player.default_position[1] - params.NET_Y),
    )

    assert any(
        not np.allclose(left_threat[player_id], right_threat[player_id])
        for player_id in left_threat
    )
    for player in simulation.players[Team.A]:
        target = left_threat[player.player_id]
        assert np.linalg.norm(target - player.default_position) <= (
            params.SMART_DEFENCE_HOME_RADIUS + 1.0e-9
        )
        assert np.linalg.norm(target - projected_left_threat) == pytest.approx(
            np.linalg.norm(player.default_position - projected_left_threat)
        )
        if player is front_player:
            assert target[1] >= 2.0 * params.NET_Y / 3.0
        else:
            assert target[1] <= params.NET_Y / 3.0
    targets = tuple(left_threat.values())
    assert all(
        np.linalg.norm(targets[first] - targets[second])
        >= params.MIN_PLAYER_SEPARATION
        for first in range(3)
        for second in range(first + 1, 3)
    )


def test_assign_defense_plans_around_predicted_strike_position(monkeypatch) -> None:
    simulation = VolleyballCinema(seed=4, smart_defence=True)
    impact = np.array([7.25, 13.5])
    planned_threats: list[np.ndarray] = []

    def capture_plan(players, threat):
        planned_threats.append(np.asarray(threat).copy())
        return {
            player.player_id: player.default_position.copy() for player in players
        }

    monkeypatch.setattr(simulation.rally.smart_defence_planner, "plan", capture_plan)
    simulation.rally._assign_defense(Team.B, impact)

    assert len(planned_threats) == 1
    assert planned_threats[0] == pytest.approx(impact)


def test_smart_defence_enters_home_radius_before_final_coverage_target() -> None:
    simulation = VolleyballCinema(seed=4, smart_defence=True)
    player = simulation.players[Team.A][0]
    player.position = np.array([8.7, 8.7])
    player.velocity.fill(0.0)

    simulation.rally._return_player_home(player)

    assert player.player_id in simulation.rally.smart_defence_waypoints
    assert np.linalg.norm(player.target_position - player.default_position) == pytest.approx(
        params.SMART_DEFENCE_HOME_RADIUS
    )
    _stored_player, final_target = simulation.rally.smart_defence_waypoints[
        player.player_id
    ]
    assert np.linalg.norm(final_target - player.default_position) <= (
        params.SMART_DEFENCE_HOME_RADIUS + 1.0e-9
    )

    player.position = player.target_position.copy()
    simulation.rally._update_smart_defence_waypoints()
    assert player.player_id not in simulation.rally.smart_defence_waypoints
    assert player.target_position == pytest.approx(final_target)


def test_default_return_is_unchanged_without_smart_defence() -> None:
    simulation = VolleyballCinema(seed=4)
    player = simulation.players[Team.A][0]
    player.position = np.array([8.0, 8.0])
    simulation.rally._return_player_home(player)

    assert player.target_position == pytest.approx(player.default_position)
    assert simulation.rally.smart_defence_waypoints == {}


def test_smart_defence_point_resets_continue_into_new_rallies() -> None:
    simulation = VolleyballCinema(
        seed=42,
        smart_defence=True,
        record_trajectories=False,
    )
    simulation.run_for(45.0)

    assert sum(simulation.rally.score.values()) >= 2
    assert simulation.rally.started_rallies >= 3
    assert any(
        event["event"] == "smart_defence_target"
        for event in simulation.rally.event_log
    )


def test_default_players_are_normal_and_instance_can_override_reach_profiles() -> None:
    simulation = VolleyballCinema(seed=4)
    for team in Team:
        assert all(
            player.reach_profile is ReachProfile.NORMAL
            for player in simulation.players[team]
        )

    selected_profiles = {
        team: [ReachProfile.SMALL, ReachProfile.LONG, ReachProfile.NORMAL]
        for team in Team
    }
    customized = VolleyballCinema(seed=4, reach_profiles=selected_profiles)
    for team in Team:
        small, long, normal = customized.players[team]
        assert [player.reach_profile for player in customized.players[team]] == list(
            selected_profiles[team]
        )
        assert (
            small.contact_distance_good
            < normal.contact_distance_good
            < long.contact_distance_good
        )
        assert (
            small.contact_distance_fail
            < normal.contact_distance_fail
            < long.contact_distance_fail
        )


def test_reach_profiles_produce_ordered_failure_risk_at_same_distance() -> None:
    simulation = VolleyballCinema(
        seed=4,
        reach_profiles={
            team: [ReachProfile.SMALL, ReachProfile.LONG, ReachProfile.NORMAL]
            for team in Team
        },
    )
    small, long, normal = simulation.players[Team.A]
    distance = 0.75

    def probability(player: CinemaPlayer) -> float:
        return contact_failure_probability(
            distance,
            good_distance=player.contact_distance_good,
            fail_distance=player.contact_distance_fail,
        )

    assert probability(small) > probability(normal) > probability(long)


def test_interactive_configuration_defaults_and_custom_simulation() -> None:
    configuration = InteractiveConfiguration.defaults()
    assert all(
        profile is ReachProfile.NORMAL
        for profiles in configuration.profiles.values()
        for profile in profiles
    )
    configuration.profiles[Team.A][0] = ReachProfile.SMALL
    configuration.profiles[Team.B][1] = ReachProfile.LONG
    configuration.positions[Team.A][0] = np.array([1.25, 2.5])

    simulation = configuration.create_simulation(7, record_trajectories=False)

    assert simulation.players[Team.A][0].reach_profile is ReachProfile.SMALL
    assert simulation.players[Team.B][1].reach_profile is ReachProfile.LONG
    assert np.allclose(simulation.players[Team.A][0].default_position, [1.25, 2.5])


def test_interactive_editor_stages_players_left_and_moves_by_arrow_step() -> None:
    import matplotlib.pyplot as plt

    configuration = InteractiveConfiguration.staged()
    assert configuration.placed is not None
    assert not configuration.all_players_placed
    assert all(
        position[0] < 0.0
        for team_positions in configuration.positions.values()
        for position in team_positions
    )
    with pytest.raises(ValueError, match="Place all six players"):
        configuration.create_simulation(1, record_trajectories=False)

    screen = ConfigurationScreen(configuration)
    screen._finish("animate")
    assert screen.action is None
    initial = configuration.positions[Team.A][0].copy()
    screen._move_selected(SimpleNamespace(key="right"))
    assert configuration.positions[Team.A][0][0] - initial[0] == pytest.approx(
        params.INTERACTIVE_POSITION_KEY_STEP
    )
    screen._move_selected(SimpleNamespace(key="right"))
    screen._move_selected(SimpleNamespace(key="right"))
    assert configuration.placed[Team.A][0]
    assert configuration.positions[Team.A][0][0] == pytest.approx(
        params.INTERACTIVE_POSITION_KEY_STEP / 2.0
    )
    placed = configuration.positions[Team.A][0].copy()
    screen._move_selected(SimpleNamespace(key="right"))
    screen._move_selected(SimpleNamespace(key="up"))
    assert configuration.positions[Team.A][0] == pytest.approx(
        placed + params.INTERACTIVE_POSITION_KEY_STEP
    )
    plt.close(screen.figure)


def test_interactive_editor_click_places_selected_player() -> None:
    import matplotlib.pyplot as plt

    configuration = InteractiveConfiguration.staged()
    screen = ConfigurationScreen(configuration)
    screen._place_player(SimpleNamespace(inaxes=screen.axis, xdata=4.0, ydata=3.0))

    assert configuration.placed is not None
    assert configuration.placed[Team.A][0]
    assert configuration.positions[Team.A][0] == pytest.approx(
        snap_interactive_position(np.array([4.0, 3.0]), Team.A)
    )
    tile_step = params.INTERACTIVE_POSITION_KEY_STEP
    tile_offset = tile_step / 2.0
    tile_indices = (configuration.positions[Team.A][0] - tile_offset) / tile_step
    assert tile_indices == pytest.approx(np.rint(tile_indices))

    screen._select_player("B1")
    screen._place_player(SimpleNamespace(inaxes=screen.axis, xdata=9.0, ydata=18.0))
    assert configuration.positions[Team.B][0] == pytest.approx(
        snap_interactive_position(np.array([9.0, 18.0]), Team.B)
    )
    plt.close(screen.figure)


def _legal_tournament_placements() -> dict[tuple[Team, int], tuple[int, int]]:
    return {
        (Team.A, 0): (0, 0),
        (Team.A, 1): (3, 0),
        (Team.A, 2): (6, 0),
        (Team.B, 0): (0, 0),
        (Team.B, 1): (3, 0),
        (Team.B, 2): (6, 0),
    }


def _tournament_result(
    configuration: InteractiveConfiguration, winner: Team
) -> BestOfResult:
    loser = Team.B if winner is Team.A else Team.A
    wins = {winner: 4, loser: 1}
    return BestOfResult(
        wins=wins,
        winner=winner,
        heatmaps=HeatmapAccumulator(configuration),
        next_seed=2,
        games=(),
        game_seeds=(),
    )


def test_tournament_tile_round_trip_mirror_and_neighbour_ring() -> None:
    assert params.INTERACTIVE_PLACEMENT_TILES_PER_METRE == 2
    assert params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS == 18
    assert params.INTERACTIVE_POSITION_KEY_STEP == pytest.approx(0.5)
    for team in Team:
        position = interactive_tile_to_position((4, 12), team)
        assert interactive_position_to_tile(position, team) == (4, 12)
    last = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS - 1
    assert mirrored_interactive_tile((4, 12)) == (last - 4, last - 12)
    assert neighbouring_interactive_tiles([(0, 0)]) == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }


def test_tournament_can_open_from_staging_and_re_stages_every_player() -> None:
    import matplotlib.pyplot as plt

    configuration = InteractiveConfiguration.staged()
    menu = ConfigurationScreen(configuration)
    menu._finish("tournament")
    assert menu.action == "tournament"

    state = TournamentState(configuration)
    screen = TournamentPlacementScreen(state)
    assert screen.selections == {}
    assert screen.axis.get_xlim()[0] < 0.0
    single_point_collections = [
        collection
        for collection in screen.axis.collections
        if np.asarray(collection.get_offsets()).shape == (1, 2)
    ]
    assert len(single_point_collections) >= 6
    assert all(
        float(collection.get_offsets()[0, 0]) < 0.0
        for collection in single_point_collections[-6:]
    )
    plt.close(screen.figure)


def test_king_of_the_hill_can_open_directly_from_staging() -> None:
    import matplotlib.pyplot as plt

    configuration = InteractiveConfiguration.staged()
    menu = ConfigurationScreen(configuration)
    menu._finish("king_of_the_hill")
    assert menu.action == "king_of_the_hill"
    state = KingOfHillState(configuration)
    screen = TournamentPlacementScreen(state)
    assert screen.selections == {}
    assert screen.start_button.label.get_text() == "Play to 2"
    assert "KING OF THE HILL" in screen.history_text.get_text()
    plt.close(screen.figure)


def _king_formation(row: int) -> dict[tuple[Team, int], tuple[int, int]]:
    return {
        (team, index): (index * 4, row)
        for team in Team
        for index in range(3)
    }


def test_king_of_the_hill_accumulates_only_during_one_winning_streak() -> None:
    configuration = InteractiveConfiguration.staged()
    state = KingOfHillState(configuration)

    first = _king_formation(0)
    state.apply_placements(first)
    state.complete_round({Team.A: 2, Team.B: 1})
    assert state.blocked_team is Team.A
    assert len(state.blocked_positions) == 3
    assert (2, 2) in state.blocked_tiles(Team.A)
    assert state.blocked_tiles(Team.B) == set()

    second = _king_formation(4)
    assert state.placements_are_complete_and_legal(second)
    state.apply_placements(second)
    state.complete_round({Team.A: 2, Team.B: 1})
    assert len(state.blocked_positions) == 6
    assert (0, 0) in state.blocked_tiles(Team.A)
    assert (0, 4) in state.blocked_tiles(Team.A)

    third = _king_formation(8)
    state.apply_placements(third)
    state.complete_round({Team.A: 1, Team.B: 2})
    assert state.blocked_team is Team.B
    assert state.blocked_positions == tuple(
        third[(Team.B, index)] for index in range(3)
    )
    assert (0, 0) not in state.blocked_tiles(Team.A)
    assert (0, 8) in state.blocked_tiles(Team.B)


def test_king_of_the_hill_has_no_mirrored_opponent_block() -> None:
    state = KingOfHillState(InteractiveConfiguration.staged())
    opponent = (2, 2)
    selections = {(Team.B, 0): opponent}
    mirrored = mirrored_interactive_tile(opponent)
    assert mirrored in state.legal_tiles(
        Team.A, selections, player_index=0
    )


def test_king_of_the_hill_runs_one_animated_game_to_two(monkeypatch) -> None:
    configuration = InteractiveConfiguration.staged()

    class FakePlacementScreen:
        def __init__(self, _state: KingOfHillState) -> None:
            pass

        def show(self) -> dict[tuple[Team, int], tuple[int, int]]:
            return _king_formation(0)

    class FakeRenderer:
        def __init__(self, simulation: VolleyballCinema) -> None:
            self.simulation = simulation

        def show_game(self, target_score: int, *, win_by: int) -> None:
            assert target_score == 2
            assert win_by == 1
            self.simulation.rally.score[Team.A] = 2
            self.simulation.rally.score[Team.B] = 1

    class FakeResultScreen:
        def __init__(self, _summary: str, **_kwargs: object) -> None:
            pass

        def show(self) -> str:
            return "new_game"

    monkeypatch.setattr(
        "volley_cinema.interactive.TournamentPlacementScreen", FakePlacementScreen
    )
    monkeypatch.setattr("volley_cinema.interactive.CinemaRenderer", FakeRenderer)
    monkeypatch.setattr(
        "volley_cinema.interactive.TournamentResultScreen", FakeResultScreen
    )
    monkeypatch.setattr(
        "volley_cinema.interactive.random_game_seeds", lambda *_args, **_kwargs: (9,)
    )

    used_seeds: set[int] = set()
    assert run_king_of_the_hill(configuration, used_seeds)
    assert used_seeds == {9}


def test_live_score_is_large_and_positioned_beside_the_court() -> None:
    import matplotlib.pyplot as plt

    renderer = CinemaRenderer(VolleyballCinema(seed=1))
    renderer.draw()
    assert renderer.live_score_text is not None
    assert renderer.live_score_text.get_position()[0] > 1.0
    assert renderer.live_score_text.get_fontsize() >= 18
    assert "BLUE" in renderer.live_score_text.get_text()
    assert "RED" in renderer.live_score_text.get_text()
    plt.close(renderer.figure)


def test_tournament_requires_six_legal_positions_and_accumulates_blocks() -> None:
    configuration = InteractiveConfiguration.staged()
    state = TournamentState(configuration)
    placements = _legal_tournament_placements()
    assert state.placements_are_complete_and_legal(placements)

    state.apply_placements(placements)
    assert configuration.all_players_placed
    assert state.histories[Team.A] == [(0, 0), (3, 0), (6, 0)]
    assert (1, 1) in state.blocked_tiles(Team.A)
    state.complete_session(_tournament_result(configuration, Team.A))
    assert state.wins == {Team.A: 1, Team.B: 0}

    current = {(Team.B, 0): (10, 10)}
    mirrored = mirrored_interactive_tile((10, 10))
    assert mirrored in state.blocked_tiles(Team.A, current)
    assert neighbouring_interactive_tiles([mirrored]) <= state.blocked_tiles(
        Team.A, current
    )


def test_tournament_random_position_never_uses_a_blocked_tile() -> None:
    state = TournamentState(InteractiveConfiguration.staged())
    state.histories[Team.A] = [(0, 0), (3, 3)]
    selections = {(Team.A, 1): (8, 8), (Team.B, 0): (10, 10)}
    selected = random_tournament_tile(state, Team.A, 0, selections)
    assert selected is not None
    assert selected in state.legal_tiles(
        Team.A, selections, player_index=0
    )
    assert selected not in state.blocked_tiles(
        Team.A, selections, player_index=0
    )

    size = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS
    state.histories[Team.A] = [
        (ix, iy) for iy in range(size) for ix in range(size)
    ]
    assert random_tournament_tile(state, Team.A, 0, {}) is None


def test_tournament_stops_at_three_sessions_and_summarizes_every_formation() -> None:
    configuration = InteractiveConfiguration.staged()
    state = TournamentState(configuration)
    session_positions = (
        _legal_tournament_placements(),
        {
            (Team.A, 0): (0, 3),
            (Team.A, 1): (3, 3),
            (Team.A, 2): (6, 3),
            (Team.B, 0): (0, 3),
            (Team.B, 1): (3, 3),
            (Team.B, 2): (6, 3),
        },
        {
            (Team.A, 0): (0, 6),
            (Team.A, 1): (3, 6),
            (Team.A, 2): (6, 6),
            (Team.B, 0): (0, 6),
            (Team.B, 1): (3, 6),
            (Team.B, 2): (6, 6),
        },
    )
    for placements in session_positions:
        state.apply_placements(placements)
        state.complete_session(_tournament_result(configuration, Team.A))
    assert state.is_complete
    assert state.wins == {Team.A: 3, Team.B: 0}
    summary = tournament_summary(state)
    assert "BLUE WINS THE TOURNAMENT" in summary
    assert "Final sessions: BLUE 3 : 0 RED" in summary
    assert all(f"Session {number}" in summary for number in (1, 2, 3))


def test_tournament_integrates_three_best_of_seven_sessions(monkeypatch) -> None:
    configuration = InteractiveConfiguration.staged()
    formation_rows = iter((0, 3, 6))
    best_of_calls: list[int] = []

    class FakePlacementScreen:
        def __init__(self, _state: TournamentState) -> None:
            self.row = next(formation_rows)

        def show(self) -> dict[tuple[Team, int], tuple[int, int]]:
            return {
                (team, index): (index * 3, self.row)
                for team in Team
                for index in range(3)
            }

    class FakeResultScreen:
        def __init__(self, _summary: str, *, final: bool) -> None:
            self.final = final

        def show(self) -> str:
            return "new_game" if self.final else "continue"

    def fake_best_of(
        selected_configuration: InteractiveConfiguration,
        _used_seeds: set[int],
        *,
        game_count: int,
    ) -> BestOfResult:
        best_of_calls.append(game_count)
        return _tournament_result(selected_configuration, Team.A)

    monkeypatch.setattr(
        "volley_cinema.interactive.TournamentPlacementScreen", FakePlacementScreen
    )
    monkeypatch.setattr(
        "volley_cinema.interactive.TournamentResultScreen", FakeResultScreen
    )
    monkeypatch.setattr(
        "volley_cinema.interactive._best_of_with_progress", fake_best_of
    )

    assert run_tournament(configuration, set())
    assert best_of_calls == [7, 7, 7]
    assert configuration.all_players_placed
    assert all(
        interactive_position_to_tile(configuration.positions[team][index], team)
        == (index * 3, 6)
        for team in Team
        for index in range(3)
    )


def test_interactive_best_of_collects_heatmaps_and_uses_consecutive_seeds() -> None:
    assert params.INTERACTIVE_BEST_OF_GAMES == 7
    configuration = InteractiveConfiguration.defaults()
    result = run_best_of_games(
        configuration, first_seed=5, game_count=3, target_score=1
    )

    assert max(result.wins.values()) == 2
    assert sum(result.wins.values()) == len(result.games)
    assert 2 <= len(result.games) <= 3
    assert result.next_seed == result.game_seeds[-1] + 1
    assert result.game_seeds == tuple(range(5, 5 + len(result.games)))
    assert all(
        len(game.point_winners) == sum(game.score.values()) for game in result.games
    )
    assert all(
        interactive_game_is_complete(game.score, target_score=1)
        and abs(game.score[Team.A] - game.score[Team.B]) >= 2
        for game in result.games
    )
    assert result.winner in (Team.A, Team.B)
    assert (
        sum(
            histogram.sum()
            for histogram in result.heatmaps.position_histograms.values()
        )
        > 0
    )
    assert result.heatmaps.impact_histogram.sum() >= len(result.games)


@pytest.mark.parametrize(
    ("score_a", "score_b", "complete"),
    (
        (20, 19, False),
        (21, 19, True),
        (20, 21, False),
        (21, 20, False),
        (22, 20, True),
        (23, 21, True),
    ),
)
def test_interactive_games_require_21_and_a_two_point_lead(
    score_a: int, score_b: int, complete: bool
) -> None:
    assert interactive_game_is_complete({Team.A: score_a, Team.B: score_b}) is complete


def test_interactive_random_game_seeds_are_unique(monkeypatch) -> None:
    candidates = iter((10, 10, 11, 12, 13))
    monkeypatch.setattr(
        "volley_cinema.interactive.secrets.randbits", lambda _bits: next(candidates)
    )

    assert random_game_seeds(3, exclude={10}) == (11, 12, 13)


def test_series_scoreboard_replays_actual_points_without_blocking(monkeypatch) -> None:
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    scoreboard = SeriesScoreboard(game_count=7)
    game = CompletedGame(
        seed=123,
        winner=Team.A,
        score={Team.A: 3, Team.B: 1},
        point_winners=(Team.A, Team.B, Team.A, Team.A),
    )

    scoreboard.animate_game(
        1,
        7,
        {Team.A: 1, Team.B: 0},
        game,
        point_interval=0.0,
        win_duration=0.0,
    )

    assert scoreboard.score_texts[Team.A].get_text() == "3"
    assert scoreboard.score_texts[Team.B].get_text() == "1"
    assert scoreboard.series_text.get_text() == "BLUE  1   —   0  RED"
    assert "BLUE WINS GAME 1" == scoreboard.status_text.get_text()
    scoreboard.animate_series_winner(Team.A, {Team.A: 4, Team.B: 2}, duration=0.0)
    assert scoreboard.celebration_text.get_text() == "BLUE WINS!"
    assert scoreboard.game_text.get_text() == "SERIES COMPLETE  ·  6 GAMES PLAYED"
    scoreboard.close()


def test_interactive_heatmap_figures_render_without_blocking(monkeypatch) -> None:
    import matplotlib.pyplot as plt

    configuration = InteractiveConfiguration.defaults()
    heatmaps = HeatmapAccumulator(configuration)
    simulation = configuration.create_simulation(3, record_trajectories=False)
    heatmaps.sample(simulation)
    simulation.run_for(params.INITIAL_RALLY_DELAY + 0.1)
    heatmaps.add_impacts(simulation.rally.event_log)
    monkeypatch.setattr(plt, "show", lambda: None)

    position_figure = show_position_heatmap(heatmaps)
    impact_figure = show_ball_impact_heatmap(heatmaps)

    assert position_figure.axes
    assert impact_figure.axes
    coverage = heatmaps.coverage.report_all()
    assert coverage["A"]["coverage_model"]["movement_horizon_seconds"] == 1.0
    plt.close(position_figure)
    plt.close(impact_figure)


def test_area_coverage_uses_reach_and_one_second_velocity_envelope(
    monkeypatch,
) -> None:
    small = VolleyballCinema(
        seed=1,
        record_trajectories=False,
        reach_profiles={team: [ReachProfile.SMALL] * 3 for team in Team},
    )
    long = VolleyballCinema(
        seed=1,
        record_trajectories=False,
        reach_profiles={team: [ReachProfile.LONG] * 3 for team in Team},
    )

    for team in Team:
        small_report = small.coverage.report(team)
        long_report = long.coverage.report(team)
        assert (
            long_report["average_covered_area_m2"]
            > small_report["average_covered_area_m2"]
        )
        assert 0.0 < long_report["average_coverage_fraction"] <= 1.0
        assert long_report["coverage_model"] == {
            "movement_horizon_seconds": 1.0,
            "forward_speed_mps": params.PLAYER_FORWARD_SPEED,
            "lateral_speed_mps": (
                params.PLAYER_FORWARD_SPEED * params.PLAYER_LATERAL_SPEED_RATIO
            ),
            "backward_speed_mps": (
                params.PLAYER_FORWARD_SPEED * params.PLAYER_BACKWARD_SPEED_RATIO
            ),
            "reach": "player maximum contact radius",
        }

    monkeypatch.setattr(params, "PLAYER_FORWARD_SPEED", 0.5)
    slow = CoverageTracker()
    slow.observe(small.players)
    monkeypatch.setattr(params, "PLAYER_FORWARD_SPEED", 4.0)
    fast = CoverageTracker()
    fast.observe(small.players)
    assert (
        fast.report(Team.A)["average_covered_area_m2"]
        > slow.report(Team.A)["average_covered_area_m2"]
    )


def test_total_reach_profile_outline_uses_directional_speeds_and_team_facing() -> None:
    position_a = np.array([4.5, 4.5])
    position_b = np.array([4.5, 13.5])
    _, maximum_reach = reach_bounds(ReachProfile.NORMAL)
    outline_a = total_reach_profile_outline(position_a, Team.A, maximum_reach)
    outline_b = total_reach_profile_outline(position_b, Team.B, maximum_reach)
    forward_radius = (
        params.PLAYER_FORWARD_SPEED * params.COVERAGE_MOVEMENT_HORIZON + maximum_reach
    )
    backward_radius = (
        params.PLAYER_FORWARD_SPEED
        * params.PLAYER_BACKWARD_SPEED_RATIO
        * params.COVERAGE_MOVEMENT_HORIZON
        + maximum_reach
    )
    lateral_radius = (
        params.PLAYER_FORWARD_SPEED
        * params.PLAYER_LATERAL_SPEED_RATIO
        * params.COVERAGE_MOVEMENT_HORIZON
        + maximum_reach
    )

    assert outline_a[len(outline_a) // 2] == pytest.approx(
        position_a + [0.0, forward_radius]
    )
    assert outline_a[0] == pytest.approx(position_a + [0.0, -backward_radius])
    assert outline_a[3 * (len(outline_a) - 1) // 4] == pytest.approx(
        position_a + [lateral_radius, 0.0]
    )
    assert outline_b[len(outline_b) // 2] == pytest.approx(
        position_b + [0.0, -forward_radius]
    )


def test_interactive_profile_mode_draws_total_profile_polygons() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    configuration = InteractiveConfiguration.defaults(show_total_profile=True)
    screen = ConfigurationScreen(configuration)

    assert configuration.show_total_profile
    assert sum(isinstance(patch, Polygon) for patch in screen.axis.patches) == 6
    assert "1 s movement + reach" in screen.axis.get_title()
    plt.close(screen.figure)


def test_simulation_samples_area_coverage_during_play() -> None:
    simulation = VolleyballCinema(seed=4, record_trajectories=False)
    assert simulation.coverage.report(Team.A)["samples"] == 1

    simulation.run_for(params.COVERAGE_SAMPLE_INTERVAL + params.SIMULATION_DT)

    assert simulation.coverage.report(Team.A)["samples"] >= 2


def test_seeded_opening_ball_randomly_uses_both_courts() -> None:
    openings = [
        VolleyballCinema(
            seed=seed, record_trajectories=False
        ).rally.opening_receiving_team
        for seed in range(20)
    ]
    repeated = [
        VolleyballCinema(
            seed=seed, record_trajectories=False
        ).rally.opening_receiving_team
        for seed in range(20)
    ]

    assert set(openings) == {Team.A, Team.B}
    assert repeated == openings


@pytest.mark.parametrize("opening_team", [Team.A, Team.B])
def test_start_ball_receiving_team_alternates_after_random_opening(
    opening_team: Team,
) -> None:
    simulation = VolleyballCinema(
        seed=8,
        starting_team=opening_team,
        record_trajectories=False,
    )
    simulation.run_game(target_score=4)
    starts = [
        Team(event["receiving_team"])
        for event in simulation.rally.event_log
        if event["event"] == "start_ball_launched"
    ]

    assert starts[0] is opening_team
    assert len(starts) >= 4
    assert all(
        current is (Team.B if previous is Team.A else Team.A)
        for previous, current in zip(starts, starts[1:])
    )


def test_run_only_game_prints_only_final_score(monkeypatch, capsys) -> None:
    def finish_game(simulation: VolleyballCinema, target_score: int) -> Team:
        assert target_score == 21
        assert simulation.record_trajectories is False
        assert simulation.smart_defence
        simulation.rally.score[Team.A] = 17
        simulation.rally.score[Team.B] = 21
        return Team.B

    def reject_run_directory(*_args, **_kwargs):
        raise AssertionError("game-only mode must not create a run directory")

    monkeypatch.setattr(VolleyballCinema, "run_game", finish_game)
    monkeypatch.setattr("volley_cinema.main.create_run_directory", reject_run_directory)

    assert cinema_main(["--run_only_game", "--smartdefence", "--seed", "7"]) == 0
    assert capsys.readouterr().out == "BLUE 17 : 21 RED\n"


def test_interactive_cli_launches_editor_with_optional_total_profile(
    monkeypatch,
) -> None:
    launched: list[tuple[bool, bool]] = []
    monkeypatch.setattr(
        "volley_cinema.interactive.run_interactive",
        lambda *, show_total_profile, smart_defence: launched.append(
            (show_total_profile, smart_defence)
        ),
    )

    assert cinema_main(["--interactive", "--seed", "9"]) == 0
    assert cinema_main(["--interactive", "--profile", "--smartdefence"]) == 0
    assert launched == [(False, False), (True, True)]


def test_profile_flag_requires_interactive() -> None:
    with pytest.raises(SystemExit):
        cinema_main(["--profile"])


def test_optim_evaluation_varies_only_team_a_and_runs_to_requested_score(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeSimulation:
        def __init__(
            self,
            *,
            seed: int,
            record_trajectories: bool,
            default_positions: dict[Team, object],
            reach_profiles: dict[Team, object],
        ) -> None:
            captured["seed"] = seed
            captured["record_trajectories"] = record_trajectories
            captured["default_positions"] = default_positions
            captured["reach_profiles"] = reach_profiles
            self.rally = type("Rally", (), {"score": {Team.A: 500, Team.B: 412}})()
            self.time = 12_345.0
            self.coverage = CoverageTracker()

        def run_game(self, *, target_score: int, max_simulated_seconds: float) -> Team:
            captured["target_score"] = target_score
            captured["deadline"] = max_simulated_seconds
            return Team.A

    monkeypatch.setattr("volley_cinema.optimization.VolleyballCinema", FakeSimulation)
    candidate = np.array(((1.0, 2.0), (4.0, 7.0), (8.0, 3.0)))

    evaluation = evaluate_position_game(
        candidate,
        seed=17,
        team_a_profiles=("small", "normal", "tall"),
        team_b_profiles=("tall", "small", "normal"),
    )

    configured = captured["default_positions"]
    assert isinstance(configured, dict)
    assert np.allclose(configured[Team.A], candidate)
    assert configured[Team.B] == params.OPTIM_ENEMY_TEAM_B_POSITIONS
    reach_profiles = captured["reach_profiles"]
    assert isinstance(reach_profiles, dict)
    assert reach_profiles[Team.A] == (
        ReachProfile.SMALL,
        ReachProfile.NORMAL,
        ReachProfile.LONG,
    )
    assert reach_profiles[Team.B] == (
        ReachProfile.LONG,
        ReachProfile.SMALL,
        ReachProfile.NORMAL,
    )
    assert captured["seed"] == 17
    assert captured["record_trajectories"] is False
    assert captured["target_score"] == 500
    assert captured["deadline"] == params.OPTIM_MAX_SIMULATED_SECONDS
    assert evaluation["score_difference"] == 88


def test_optimization_heatmap_uses_only_scoring_impacts() -> None:
    heatmaps = OptimizationHeatmaps.empty()
    heatmaps.add_scoring_impacts(
        [
            {"event": "attack_launched", "impact": [1.0, 2.0]},
            {"event": "point", "impact": [-0.2, 3.0]},
            {"event": "setter_contact", "impact": [3.0, 4.0]},
            {"event": "point", "impact": [4.0, 5.0]},
        ]
    )

    assert heatmaps.scoring_impact_histogram.sum() == 2
    assert isinstance(heatmaps.coverage, CoverageTracker)


def test_least_squares_optim_smoke_and_report_save(tmp_path) -> None:
    pytest.importorskip("scipy")
    output_directory = create_optimization_directory(seed=2, root=tmp_path)
    completed_progress: list[dict[str, object]] = []
    score_progress: list[dict[str, object]] = []
    report = optimize_team_a_positions(
        seed=2,
        target_score=1,
        epochs=1,
        finite_difference_step=0.5,
        team_a_profiles=("small", "normal", "tall"),
        team_b_profiles=("tall", "normal", "small"),
        plot_directory=output_directory,
        progress=completed_progress.append,
        score_progress=score_progress.append,
    )

    assert report["algorithm"] == "scipy.optimize.least_squares"
    assert report["target_score"] == 1
    assert report["epochs"] == 1
    assert report["team_a_profiles"] == ["small", "normal", "tall"]
    assert report["team_b_profiles"] == ["tall", "normal", "small"]
    assert report["team_b_positions"] == [
        list(position) for position in params.OPTIM_ENEMY_TEAM_B_POSITIONS
    ]
    assert report["initial_team_a_positions"] == [
        list(position) for position in params.OPTIM_INITIAL_TEAM_A_POSITIONS
    ]
    assert report["game_evaluations"] >= 7
    assert len(report["optimized_team_a_positions"]) == 3
    assert report["optimized_score_difference"] >= report["initial_score_difference"]
    assert report["epoch_results"][0]["scoring_impacts"] >= 1
    assert set(report["epoch_results"][0]["area_coverage"]) == {"A", "B"}
    assert completed_progress[0]["epoch"] == 0
    assert completed_progress[0]["step"] == 1
    assert any(status["epoch"] == 1 for status in score_progress)
    assert all("score" in status for status in score_progress)
    assert (output_directory / "epoch_001.png").is_file()

    path = save_optimization(report, root=output_directory)
    assert path.parent == output_directory
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_optim_cli_prints_result_and_saves_report(
    monkeypatch, capsys, tmp_path
) -> None:
    report = {
        "optimized_score": {"A": 500, "B": 421},
        "optimized_score_difference": 79,
        "optimized_team_a_positions": [[1.0, 2.0], [4.0, 7.0], [8.0, 2.0]],
    }
    output = tmp_path / "optimization.json"

    def fake_optim(
        seed: int,
        *,
        epochs: int,
        team_a_profiles,
        team_b_profiles,
        plot_directory,
        progress,
        score_progress,
        epoch_progress,
    ) -> dict[str, object]:
        assert seed == 11
        assert epochs == 5
        assert team_a_profiles == ["small", "normal", "tall"]
        assert team_b_profiles == ["tall", "small", "normal"]
        assert plot_directory == tmp_path
        score_progress(
            {
                "epoch": 1,
                "total_epochs": 5,
                "step": 2,
                "evaluation": 1,
                "score": {"A": 300, "B": 280},
            }
        )
        progress(
            {
                "epoch": 1,
                "total_epochs": 5,
                "step": 2,
                "evaluation": 1,
                "score": {"A": 500, "B": 450},
                "score_difference": 50,
            }
        )
        epoch_progress(
            {
                "epoch": 1,
                "current_score_difference": 50,
                "best_score_difference": 50,
                "plot": "epoch_001.png",
            }
        )
        return report

    monkeypatch.setattr(
        "volley_cinema.optimization.optimize_team_a_positions", fake_optim
    )
    monkeypatch.setattr(
        "volley_cinema.optimization.create_optimization_directory",
        lambda seed: tmp_path,
    )
    monkeypatch.setattr(
        "volley_cinema.optimization.save_optimization",
        lambda selected, *, root: output,
    )

    assert (
        cinema_main(
            [
                "--optim",
                "--seed",
                "11",
                "--epoch",
                "5",
                "--team-a",
                "small",
                "normal",
                "tall",
                "--team-b",
                "tall",
                "small",
                "normal",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "epoch=1/5 step=2 evaluation=1 standing: BLUE 300 : 280 RED" in printed
    assert "evaluation=1 BLUE 500 : 450 RED difference=50" in printed
    assert "epoch=1/5 complete difference=50 best=50" in printed
    assert "optimized: BLUE 500 : 421 RED difference=79" in printed
    assert f"Saved optimization: {output}" in printed


def test_analysis_collects_contact_failures_and_saves_per_game_data(tmp_path) -> None:
    report = analyze_games(first_seed=0, game_count=3, target_score=1)

    assert report["game_count"] == 3
    assert report["seed_start"] == 0
    assert report["seed_end"] == 2
    assert sum(report["opening_courts"].values()) == 3
    assert sum(report["winners"].values()) == 3
    assert len(report["games"]) == 3
    assert sum(report["point_reasons"].values()) == 3
    assert set(report["failed_contacts"]) == {"receiver", "setter", "attacker"}
    profile_metrics = report["contact_metrics_by_reach_profile"]
    assert set(profile_metrics) == {"small", "normal", "long"}
    assert sum(metrics["attempts"] for metrics in profile_metrics.values()) >= 3
    assert report["contact_metrics_by_player"]
    area_coverage = report["area_coverage"]
    assert set(area_coverage["by_team"]) == {"A", "B"}
    assert (
        area_coverage["higher_coverage_team_wins"]
        + area_coverage["higher_coverage_team_losses"]
        + area_coverage["coverage_ties"]
        == 3
    )
    assert (
        area_coverage["by_team"]["A"]["coverage_model"]["movement_horizon_seconds"]
        == 1.0
    )
    assert all("area_coverage" in game for game in report["games"])

    path = save_analysis(report, root=tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path.parent == tmp_path
    assert saved == report


def test_analysis_cli_prints_summary_and_saves_report(
    monkeypatch, capsys, tmp_path
) -> None:
    report = {
        "game_count": 50,
        "seed_start": 10,
        "seed_end": 59,
        "opening_courts": {"A": 24, "B": 26},
        "winners": {"A": 25, "B": 25},
        "opening_team_wins": 23,
        "opening_team_losses": 27,
        "opening_winner_correlation": -0.08,
        "failed_contacts": {"receiver": 10, "setter": 20, "attacker": 30},
        "contact_metrics_by_reach_profile": {
            "long": {"attempts": 100, "failures": 10, "failure_rate": 0.1},
            "normal": {"attempts": 100, "failures": 20, "failure_rate": 0.2},
            "small": {"attempts": 100, "failures": 30, "failure_rate": 0.3},
        },
        "area_coverage": {
            "by_team": {
                "A": {
                    "average_covered_area_m2": 12.5,
                    "average_coverage_fraction": 0.15432,
                },
                "B": {
                    "average_covered_area_m2": 11.0,
                    "average_coverage_fraction": 0.13580,
                },
            },
            "higher_coverage_team_wins": 31,
            "higher_coverage_team_losses": 18,
            "coverage_ties": 1,
            "higher_coverage_team_win_rate": 31 / 49,
            "coverage_advantage_winner_correlation": 0.24,
        },
        "attack_out_points": 4,
    }
    output = tmp_path / "analysis.json"
    monkeypatch.setattr(
        "volley_cinema.analysis.analyze_games",
        lambda seed, *, smart_defence: report,
    )
    monkeypatch.setattr("volley_cinema.analysis.save_analysis", lambda selected: output)

    assert cinema_main(["--analysis", "--seed", "10"]) == 0
    printed = capsys.readouterr().out
    assert "games=50 seeds=10-59" in printed
    assert "failed_contacts: receiver=10 setter=20 attacker=30" in printed
    assert "reach_profile_small: attempts=100 failures=30 failure_rate=0.3" in printed
    assert "area_coverage: BLUE=12.500m2 (15.4%) RED=11.000m2 (13.6%)" in printed
    assert "coverage_and_winner: wins=31 losses=18 ties=1" in printed
    assert f"Saved analysis: {output}" in printed


def test_contact_staging_and_configured_home_return_delays(monkeypatch) -> None:
    monkeypatch.setattr(params, "PLAYER_RETURN_DELAY", 0.20)
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assignment = simulation.rally.assignment
    assert assignment is not None
    receiver = assignment.receiver
    setter = assignment.setter
    attacker = assignment.attacker
    assert simulation.rally.impact_position is not None
    receiver.position = simulation.rally.impact_position.copy()
    receiver.velocity.fill(0.0)

    simulation.run_for(params.ATTACK_FLIGHT_DURATION + 0.05)
    assert receiver.player_id in simulation.rally.pending_home_returns
    assert abs(setter.target_position[1] - params.NET_Y) == pytest.approx(
        params.SETTER_DISTANCE_FROM_NET
    )
    assert np.allclose(attacker.target_position, attacker.default_position)

    simulation.run_for(0.10)
    assert receiver.player_id in simulation.rally.pending_home_returns
    simulation.run_for(0.15)
    assert receiver.player_id not in simulation.rally.pending_home_returns
    assert np.allclose(receiver.target_position, receiver.default_position)

    setter.position = setter.target_position.copy()
    setter.velocity.fill(0.0)
    simulation.run_for(params.PASS_FLIGHT_DURATION - 0.30 + 0.05)
    assert setter.player_id in simulation.rally.pending_home_returns
    assert abs(attacker.target_position[1] - params.NET_Y) == pytest.approx(
        params.ATTACK_PREP_DISTANCE_FROM_NET
    )

    simulation.run_for(0.10)
    assert setter.player_id in simulation.rally.pending_home_returns
    simulation.run_for(0.15)
    assert setter.player_id not in simulation.rally.pending_home_returns
    assert np.allclose(setter.target_position, setter.default_position)

    attacker.position = attacker.target_position.copy()
    attacker.velocity.fill(0.0)
    simulation.run_for(params.SET_FLIGHT_DURATION - 0.30 + 0.05)
    assert attacker.player_id in simulation.rally.pending_home_returns
    simulation.run_for(0.10)
    assert attacker.player_id in simulation.rally.pending_home_returns
    simulation.run_for(0.15)
    assert attacker.player_id not in simulation.rally.pending_home_returns
    assert np.allclose(attacker.target_position, attacker.default_position)


def test_roles_use_impact_nearest_receiver_net_nearest_setter_and_third_attacker() -> (
    None
):
    impact = np.array([1.0, 13.0])
    players = [
        CinemaPlayer("B1", Team.B, np.array([1.2, 13.0])),
        CinemaPlayer("B2", Team.B, np.array([3.0, 15.0])),
        CinemaPlayer("B3", Team.B, np.array([5.0, 10.0])),
    ]
    roles = assign_roles(players, impact)
    assert roles.receiver is players[0]
    assert roles.setter is players[2]
    assert roles.attacker is players[1]


def test_contact_probability_is_clamped_and_linear_for_every_role() -> None:
    good = params.CONTACT_DISTANCE_GOOD
    fail = params.CONTACT_DISTANCE_FAIL
    midpoint = (good + fail) / 2.0
    expected_midpoint = (
        params.CONTACT_MIN_FAIL_PROBABILITY + params.CONTACT_MAX_FAIL_PROBABILITY
    ) / 2.0
    assert contact_failure_probability(0.0) == pytest.approx(
        params.CONTACT_MIN_FAIL_PROBABILITY
    )
    assert contact_failure_probability(good) == pytest.approx(
        params.CONTACT_MIN_FAIL_PROBABILITY
    )
    assert contact_failure_probability(midpoint) == pytest.approx(expected_midpoint)
    assert contact_failure_probability(fail) == pytest.approx(
        params.CONTACT_MAX_FAIL_PROBABILITY
    )
    assert contact_failure_probability(fail + 10.0) == pytest.approx(
        params.CONTACT_MAX_FAIL_PROBABILITY
    )


def test_receiver_beyond_half_metre_drops_ball_and_concedes_point() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assignment = simulation.rally.assignment
    impact = simulation.rally.impact_position
    assert assignment is not None and impact is not None
    simulation.run_for(params.ATTACK_FLIGHT_DURATION - 0.10)
    assignment.receiver.position = impact + np.array([1.0, 0.0])
    assignment.receiver.velocity.fill(0.0)
    simulation.run_for(0.15)

    assert simulation.rally.phase.value == "POINT"
    assert simulation.rally.score[Team.A] == 1
    assert simulation.ball.flight is None
    assert simulation.ball.ball.position[2] == pytest.approx(params.BALL_RADIUS)
    assert simulation.rally.event_log[-1]["reason"] == "missed_receive"


def test_uncaught_attack_out_awards_point_to_defending_team() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assert simulation.ball.flight is not None
    outside_impact = np.array([-1.0, 13.0])
    simulation.ball.flight.end[:2] = outside_impact
    simulation.rally.impact_position = outside_impact

    simulation.run_for(params.ATTACK_FLIGHT_DURATION + 0.05)

    assert simulation.rally.phase.value == "POINT"
    assert simulation.rally.score == {Team.A: 0, Team.B: 1}
    assert simulation.rally.last_point_winner is Team.B
    assert simulation.rally.next_receiving_team is Team.A
    assert simulation.ball.ball.position[2] == pytest.approx(params.BALL_RADIUS)
    assert simulation.rally.event_log[-1]["reason"] == "attack_out"


def test_next_start_ball_waits_until_every_player_is_home() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assignment = simulation.rally.assignment
    impact = simulation.rally.impact_position
    assert assignment is not None and impact is not None
    simulation.run_for(params.ATTACK_FLIGHT_DURATION - 0.10)
    assignment.receiver.position = impact + np.array([1.0, 0.0])
    assignment.receiver.velocity.fill(0.0)
    simulation.run_for(0.15)
    assert simulation.rally.phase.value == "POINT"

    delayed_player = simulation.players[Team.A][0]
    delayed_player.position = np.array([8.88, 8.88])
    delayed_player.velocity.fill(0.0)
    starts_before_reset = simulation.rally.started_rallies
    simulation.run_for(
        params.POINT_DISPLAY_DURATION + params.RALLY_RESET_DURATION + 0.10
    )

    assert simulation.rally.phase.value == "RESET TO DEFAULT"
    assert simulation.ball.flight is None
    assert simulation.rally.started_rallies == starts_before_reset
    assert not np.allclose(delayed_player.position, delayed_player.default_position)

    for players in simulation.players.values():
        for player in players:
            player.position = player.default_position.copy()
            player.velocity.fill(0.0)
    simulation.step()

    assert simulation.rally.phase.value == "START BALL / RECEIVE PREPARATION"
    assert simulation.rally.started_rallies == starts_before_reset + 1
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.duration == pytest.approx(
        params.START_BALL_FLIGHT_DURATION
    )
    assert all(
        np.allclose(player.position, player.default_position)
        for players in simulation.players.values()
        for player in players
    )


def test_reachable_attack_out_can_still_be_caught() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assignment = simulation.rally.assignment
    assert assignment is not None and simulation.ball.flight is not None
    outside_impact = np.array([-0.05, 13.0])
    simulation.ball.flight.end[:2] = outside_impact
    simulation.rally.impact_position = outside_impact
    simulation.run_for(params.ATTACK_FLIGHT_DURATION - 0.10)
    assignment.receiver.position = np.array([0.12, 13.0])
    assignment.receiver.velocity.fill(0.0)
    simulation.rally.rng = np.random.default_rng(0)

    simulation.run_for(0.15)

    assert simulation.rally.phase.value == "PASS TO SETTER"
    assert simulation.rally.score == {Team.A: 0, Team.B: 0}
    receive = next(
        event
        for event in reversed(simulation.rally.event_log)
        if event["event"] == "receive"
    )
    assert receive["attack_landed_out"] is True
    assert receive["success"] is True


def test_setter_beyond_half_metre_cannot_launch_set() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assignment = simulation.rally.assignment
    impact = simulation.rally.impact_position
    assert assignment is not None and impact is not None
    assignment.receiver.position = impact.copy()
    assignment.receiver.velocity.fill(0.0)
    simulation.run_for(params.ATTACK_FLIGHT_DURATION + 0.05)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.PASS

    simulation.run_for(params.PASS_FLIGHT_DURATION - 0.10)
    assignment.setter.position = assignment.setter.target_position + np.array(
        [0.0, 1.0]
    )
    assignment.setter.velocity.fill(0.0)
    simulation.run_for(0.15)

    assert simulation.rally.phase.value == "POINT"
    assert simulation.rally.score[Team.A] == 1
    assert simulation.ball.flight is None
    assert simulation.rally.event_log[-1]["reason"] == "missed_set"


def test_attacker_beyond_half_metre_cannot_launch_attack() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.rally.launch_attack(Team.A, simulation.players[Team.A][1])
    assignment = simulation.rally.assignment
    impact = simulation.rally.impact_position
    assert assignment is not None and impact is not None
    assignment.receiver.position = impact.copy()
    assignment.receiver.velocity.fill(0.0)
    simulation.run_for(params.ATTACK_FLIGHT_DURATION + 0.05)
    assignment.setter.position = assignment.setter.target_position.copy()
    assignment.setter.velocity.fill(0.0)
    simulation.run_for(params.PASS_FLIGHT_DURATION + 0.05)
    assert simulation.ball.flight is not None
    assert simulation.ball.flight.kind is FlightKind.SET

    simulation.run_for(params.SET_FLIGHT_DURATION - 0.10)
    assignment.attacker.position = assignment.attacker.target_position + np.array(
        [0.0, 1.0]
    )
    assignment.attacker.velocity.fill(0.0)
    simulation.run_for(0.15)

    assert simulation.rally.phase.value == "POINT"
    assert simulation.rally.score[Team.A] == 1
    assert simulation.ball.flight is None
    assert simulation.rally.event_log[-1]["reason"] == "missed_attack"


@pytest.mark.parametrize("team", [Team.A, Team.B])
def test_preparation_and_grid_logic_are_mirrored(team: Team) -> None:
    simulation = VolleyballCinema(seed=9, starting_team=team)
    receiving = Team.B if team is Team.A else Team.A
    attacker = min(
        simulation.players[team],
        key=lambda player: abs(player.position[1] - params.NET_Y),
    )
    simulation.rally.launch_attack(team, attacker)
    assert simulation.rally.receiving_team is receiving
    assignment = simulation.rally.assignment
    assert assignment is not None
    assert np.allclose(
        assignment.setter.target_position, assignment.setter.default_position
    )
    assert np.allclose(
        assignment.attacker.target_position, assignment.attacker.default_position
    )

    simulation.run_for(params.ATTACK_FLIGHT_DURATION + 0.05)
    setter_depth = abs(assignment.setter.target_position[1] - params.NET_Y)
    assert setter_depth == pytest.approx(params.SETTER_DISTANCE_FROM_NET)
    assert np.allclose(
        assignment.attacker.target_position, assignment.attacker.default_position
    )

    simulation.run_for(params.PASS_FLIGHT_DURATION + 0.05)
    attacker_depth = abs(assignment.attacker.target_position[1] - params.NET_Y)
    assert attacker_depth == pytest.approx(params.ATTACK_PREP_DISTANCE_FROM_NET)
    assert simulation.rally.last_selection is not None
    assert (
        AttackGrid(receiving).coordinate_to_cell(simulation.rally.last_selection.target)
        is not None
    )


def test_seeded_simulation_runs_multiple_rallies_and_awards_missed_contacts() -> None:
    simulation = VolleyballCinema(seed=42)
    while simulation.rally.started_rallies < 3 and simulation.time < 120.0:
        simulation.step()
    points = [
        event for event in simulation.rally.event_log if event["event"] == "point"
    ]
    starts = [
        event
        for event in simulation.rally.event_log
        if event["event"] == "start_ball_launched"
    ]
    assert len(starts) >= 3
    assert len(points) >= 2
    assert all(str(event["reason"]).startswith("missed_") for event in points)


def test_default_positions_control_stored_home_and_horizontal_preparation(
    monkeypatch,
) -> None:
    changed = [(1.1, 4.0), (3.3, 4.5), (8.1, 4.0)]
    monkeypatch.setattr(params, "TEAM_A_DEFAULT_POSITIONS", changed)
    simulation = VolleyballCinema(seed=42)
    assert [
        tuple(player.default_position) for player in simulation.players[Team.A]
    ] == changed
    simulation.rally.launch_attack(Team.B, simulation.players[Team.B][0])
    assignment = simulation.rally.assignment
    assert assignment is not None
    assert np.allclose(
        assignment.setter.target_position, assignment.setter.default_position
    )
    assert np.allclose(
        assignment.attacker.target_position, assignment.attacker.default_position
    )
    assert simulation.rally.impact_position is not None
    assignment.receiver.position = simulation.rally.impact_position.copy()
    assignment.receiver.velocity.fill(0.0)
    simulation.run_for(params.ATTACK_FLIGHT_DURATION + 0.05)
    assert assignment.setter.target_position[0] == pytest.approx(
        assignment.setter.default_position[0]
    )
    assert np.allclose(
        assignment.attacker.target_position, assignment.attacker.default_position
    )
    assignment.setter.position = assignment.setter.target_position.copy()
    assignment.setter.velocity.fill(0.0)
    simulation.run_for(params.PASS_FLIGHT_DURATION + 0.05)
    assert assignment.attacker.target_position[0] == pytest.approx(
        assignment.attacker.default_position[0]
    )
    assert abs(assignment.attacker.target_position[1] - params.NET_Y) == pytest.approx(
        params.ATTACK_PREP_DISTANCE_FROM_NET
    )


def test_run_outputs_are_grouped_with_summary_events_and_params(tmp_path) -> None:
    simulation = VolleyballCinema(seed=17)
    simulation.run_for(3.0)
    run_directory = create_run_directory(simulation.seed, root=tmp_path)
    paths = save_run(simulation, run_directory)

    assert run_directory.parent == tmp_path
    assert set(paths) == {"summary", "events", "params"}
    assert all(
        path.parent == run_directory and path.is_file() for path in paths.values()
    )
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    parameter_snapshot = json.loads(paths["params"].read_text(encoding="utf-8"))
    assert summary["seed"] == 17
    assert summary["score"] == {"A": 0, "B": 0}
    assert all(
        player["reach_profile"] == "normal" for player in summary["players"].values()
    )
    assert set(summary["area_coverage"]) == {"A", "B"}
    assert (
        summary["area_coverage"]["A"]["coverage_model"]["movement_horizon_seconds"]
        == 1.0
    )
    assert parameter_snapshot["RUN_OUTPUT_FOLDER"] == "outputs"
    assert parameter_snapshot["ATTACK_FLIGHT_DURATION"] == pytest.approx(
        params.ATTACK_FLIGHT_DURATION
    )
    assert parameter_snapshot["PASS_FLIGHT_DURATION"] == pytest.approx(
        params.PASS_FLIGHT_DURATION
    )
    assert parameter_snapshot["SET_FLIGHT_DURATION"] == pytest.approx(
        params.SET_FLIGHT_DURATION
    )
    assert parameter_snapshot["START_BALL_FLIGHT_DURATION"] == pytest.approx(
        params.START_BALL_FLIGHT_DURATION
    )
    assert "BALL_FLIGHT_DURATION" not in parameter_snapshot
    assert "SET_FLIGHT_ADDITIONAL_DURATION" not in parameter_snapshot


def test_ball_and_player_trajectories_are_retained_for_final_plot() -> None:
    simulation = VolleyballCinema(seed=42)
    simulation.run_for(2.0)

    assert len(simulation.ball_trajectory) > 2
    assert set(simulation.player_trajectories) == {
        "A1",
        "A2",
        "A3",
        "B1",
        "B2",
        "B3",
    }
    for players in simulation.players.values():
        for player in players:
            trajectory = simulation.player_trajectories[player.player_id]
            assert len(trajectory) > 2
            assert np.allclose(trajectory[-1], player.position)


def test_trajectory_colours_use_configured_time_gradients() -> None:
    from matplotlib.colors import to_rgba

    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    ball = gradient_trajectory(
        points,
        params.BALL_TRAJECTORY_START_COLOR,
        params.BALL_TRAJECTORY_END_COLOR,
        linewidth=2.0,
        alpha=1.0,
        zorder=1,
    )
    team_a = gradient_trajectory(
        points,
        params.TEAM_A_COLOR,
        params.PLAYER_TRAJECTORY_END_COLOR,
        linewidth=1.0,
        alpha=1.0,
        zorder=1,
    )
    team_b = gradient_trajectory(
        points,
        params.TEAM_B_COLOR,
        params.PLAYER_TRAJECTORY_END_COLOR,
        linewidth=1.0,
        alpha=1.0,
        zorder=1,
    )
    assert ball is not None and team_a is not None and team_b is not None
    assert ball.cmap(0.0) == pytest.approx(to_rgba("#7030a0"))
    assert ball.cmap(1.0) == pytest.approx(to_rgba("#ffd400"))
    assert team_a.cmap(0.0) == pytest.approx(to_rgba(params.TEAM_A_COLOR))
    assert team_a.cmap(1.0) == pytest.approx(to_rgba("#111111"))
    assert team_b.cmap(0.0) == pytest.approx(to_rgba(params.TEAM_B_COLOR))
    assert team_b.cmap(1.0) == pytest.approx(to_rgba("#111111"))


def test_interactive_stepper_tracks_wall_clock_at_default_speed() -> None:
    stepper = RealtimeStepper(params.SIMULATION_DT, speed=1.0)
    assert params.RENDER_FPS == 20
    assert stepper.steps_for_elapsed(0.050) == 3
    assert stepper.steps_for_elapsed(0.025) == 1
    assert stepper.steps_for_elapsed(0.025) == 2
    assert stepper.accumulator == pytest.approx(0.0, abs=1.0e-12)
