from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from volleyball_rl import params
from volleyball_rl.environment import ATTACK_ACTION, NO_BALL_ACTION, parallel_env
from volleyball_rl.geometry import Team
from volleyball_rl.match import reset_with_policy_formations
from volleyball_rl.policies import BallChaserPolicy, RandomPolicy, Tactical3v3Policy
from volleyball_rl.policies.base import (
    FormationContext,
    build_team_observation,
    global_position_to_team_local,
    global_vector_to_team_local,
    team_action_to_global,
    team_agent_ids,
    team_local_position_to_global,
    team_local_vector_to_global,
)
from volleyball_rl.prediction import predict_ball_contact


@pytest.mark.parametrize("team", [Team.A, Team.B])
def test_canonical_position_velocity_and_target_round_trips(team: Team) -> None:
    position = np.array([2.25, 14.0])
    velocity = np.array([-1.5, 2.0])
    local_position = global_position_to_team_local(position, team)
    local_velocity = global_vector_to_team_local(velocity, team)
    assert team_local_position_to_global(local_position, team) == pytest.approx(
        position
    )
    assert team_local_vector_to_global(local_velocity, team) == pytest.approx(velocity)


def test_canonical_baseline_net_and_opponent_direction() -> None:
    for team, baseline in ((Team.A, [4.5, 0.0]), (Team.B, [4.5, 18.0])):
        assert global_position_to_team_local(baseline, team) == pytest.approx(
            [0.0, -9.0]
        )
        assert global_position_to_team_local([4.5, 9.0], team) == pytest.approx(
            [0.0, 0.0]
        )
    assert global_position_to_team_local([4.5, 18.0], Team.A)[1] > 0.0
    assert global_position_to_team_local([4.5, 0.0], Team.B)[1] > 0.0


def test_team_a_b_observations_are_mirrored_equivalent_and_ordered() -> None:
    env_a = parallel_env(reset_position_jitter=0.0)
    env_b = parallel_env(reset_position_jitter=0.0)
    env_a.reset(seed=5, options={"initial_receiving_team": Team.A.value})
    env_b.reset(seed=5, options={"initial_receiving_team": Team.B.value})
    obs_a = build_team_observation(env_a, Team.A)
    obs_b = build_team_observation(env_b, Team.B)

    for first, second in zip(obs_a.own_players, obs_b.own_players, strict=True):
        assert first.index == second.index
        assert first.position == pytest.approx(second.position)
        assert first.velocity == pytest.approx(second.velocity)
    for first, second in zip(obs_a.opponents, obs_b.opponents, strict=True):
        assert first.index == second.index
        assert first.position == pytest.approx(second.position)
    assert obs_a.ball_position == pytest.approx(obs_b.ball_position)
    assert tuple(player.player_id for player in obs_a.own_players) == team_agent_ids(
        Team.A
    )
    assert tuple(player.player_id for player in obs_b.own_players) == team_agent_ids(
        Team.B
    )


def test_action_adapter_preserves_local_movement_and_mirrors_target() -> None:
    policy = BallChaserPolicy()
    env = parallel_env()
    env.reset(seed=6, options={"initial_receiving_team": Team.A.value})
    action_a = policy.act(build_team_observation(env, Team.A))
    converted_a = team_action_to_global(action_a, Team.A)

    env.reset(seed=6, options={"initial_receiving_team": Team.B.value})
    action_b = policy.act(build_team_observation(env, Team.B))
    converted_b = team_action_to_global(action_b, Team.B)
    for index in range(1, 4):
        a = converted_a[f"team_a_{index}"]
        b = converted_b[f"team_b_{index}"]
        assert a["movement"] == pytest.approx(b["movement"])
        assert np.asarray(a["target"]) == pytest.approx(
            [params.COURT_WIDTH - b["target"][0], params.COURT_LENGTH - b["target"][1]]
        )


def test_random_policy_is_seed_reproducible_and_does_not_mutate_env() -> None:
    env = parallel_env()
    env.reset(seed=7)
    observation = build_team_observation(env, Team.A)
    before_players = {
        player_id: (player.position.copy(), player.velocity.copy())
        for player_id, player in env.players.items()
    }
    before_ball = deepcopy(env.ball.snapshot())
    first = RandomPolicy(seed=123).act(observation)
    second = RandomPolicy(seed=123).act(observation)
    for left, right in zip(first.players, second.players, strict=True):
        assert left.movement == pytest.approx(right.movement)
        assert left.target == pytest.approx(right.target)
        assert left.ball_action == right.ball_action
    assert all(player.ball_action != 3 for player in first.players)
    for player_id, player in env.players.items():
        assert player.position == pytest.approx(before_players[player_id][0])
        assert player.velocity == pytest.approx(before_players[player_id][1])
    assert env.ball.snapshot() == before_ball


def test_policy_formations_start_with_neutral_center_ball() -> None:
    policies = {Team.A: Tactical3v3Policy(), Team.B: Tactical3v3Policy()}
    env = parallel_env()
    reset_with_policy_formations(env, policies, seed=8)
    assert env.ball.position == pytest.approx(
        [params.COURT_WIDTH / 2.0, params.NET_Y]
    )
    assert np.linalg.norm(env.ball.velocity) == pytest.approx(2.0)
    assert not any(
        np.isclose(player.position[1], 0.0)
        or np.isclose(player.position[1], params.COURT_LENGTH)
        for player in env.players.values()
    )
    for player in env.players.values():
        if player.team is Team.A:
            assert 0.0 <= player.position[1] <= params.NET_Y
        else:
            assert params.NET_Y <= player.position[1] <= params.COURT_LENGTH


def test_shared_prediction_is_exact_straight_flight_endpoint() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=9)
    env.ball.airborne = True
    env.ball.realized_target = np.array([1.25, 15.5])
    env.ball.flight_time_remaining = 0.75
    prediction = predict_ball_contact(env.ball)
    assert prediction.position == pytest.approx([1.25, 15.5])
    assert prediction.time_remaining == pytest.approx(0.75)


def test_chaser_clusters_while_tactical_selects_one_contact_player() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=10, options={"serving_team": Team.A.value})
    env.ball.airborne = True
    env.ball.realized_target = env.players["team_b_1"].position.copy()
    env.ball.flight_time_remaining = 0.5
    env.ball.owning_team = Team.B
    env.rally.team_in_possession = Team.B
    observation = build_team_observation(env, Team.B)

    chaser = BallChaserPolicy().act(observation)
    assert all(intent.ball_action == ATTACK_ACTION for intent in chaser.players)
    assert all(np.linalg.norm(intent.movement) > 0.0 for intent in chaser.players[1:])

    tactical = Tactical3v3Policy().act(observation)
    assert sum(intent.ball_action != NO_BALL_ACTION for intent in tactical.players) == 1
    assert len(tactical.tactical_targets) == len(params.TACTICAL_ATTACK_TARGET_ZONES)


def test_receiving_formation_context_can_see_serving_formation() -> None:
    serving = Tactical3v3Policy().select_formation(
        FormationContext(team=Team.A, serving=True)
    )
    seen = tuple(-position for position in serving.positions)
    context = FormationContext(team=Team.B, serving=False, opponent_formation=seen)
    selection = Tactical3v3Policy().select_formation(context)
    assert context.opponent_formation is seen
    assert selection.server_index is None
