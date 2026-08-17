from __future__ import annotations

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from volleyball_rl import params
from volleyball_rl.environment import (
    ATTACK_ACTION,
    NO_BALL_ACTION,
    PASS_ACTION,
    parallel_env,
)
from volleyball_rl.geometry import Team
from volleyball_rl.player import PlayerCapabilities


def make_action(
    movement: tuple[float, float] = (0.0, 0.0),
    ball_action: int = NO_BALL_ACTION,
    target: tuple[float, float] = (4.5, 9.0),
) -> dict[str, object]:
    return {
        "movement": np.asarray(movement, dtype=np.float32),
        "ball_action": ball_action,
        "target": np.asarray(target, dtype=np.float32),
    }


def test_reset_creates_three_continuous_players_per_team() -> None:
    env = parallel_env()
    observations, infos = env.reset(seed=7)
    assert len(env.agents) == 6
    assert sum(player.team is Team.A for player in env.players.values()) == 3
    assert sum(player.team is Team.B for player in env.players.values()) == 3
    assert set(observations) == set(env.agents)
    assert all(observation.shape == (15,) for observation in observations.values())
    assert set(infos) == set(env.agents)
    env.close()


def test_player_specific_capabilities_are_applied() -> None:
    custom = PlayerCapabilities(
        forward_speed=3.0, lateral_ratio=0.8, backward_ratio=0.4
    )
    env = parallel_env(capabilities={"team_a_1": custom})
    env.reset(seed=8)
    assert env.players["team_a_1"].capabilities is custom
    assert env.players["team_a_2"].capabilities.forward_speed == pytest.approx(
        params.PLAYER_FORWARD_SPEED
    )
    env.close()


def test_local_forward_moves_teams_toward_each_other() -> None:
    env = parallel_env()
    env.reset(seed=1)
    before = {agent: player.position.copy() for agent, player in env.players.items()}
    actions = {agent: make_action(movement=(0.0, 1.0)) for agent in env.agents}
    env.step(actions)
    for agent, player in env.players.items():
        if player.team is Team.A:
            assert player.position[1] > before[agent][1]
        else:
            assert player.position[1] < before[agent][1]
    env.close()


def test_environment_keeps_players_on_their_own_side() -> None:
    env = parallel_env(max_cycles=20)
    env.reset(seed=2)
    for _ in range(10):
        if not env.agents:
            break
        actions = {agent: make_action(movement=(1.0, 1.0)) for agent in env.agents}
        env.step(actions)
    for player in env.players.values():
        assert 0.0 <= player.position[0] <= params.COURT_WIDTH
        if player.team is Team.A:
            assert 0.0 <= player.position[1] <= params.NET_Y
        else:
            assert params.NET_Y <= player.position[1] <= params.COURT_LENGTH
    env.close()


@pytest.mark.parametrize(
    "action_code, action_name", [(PASS_ACTION, "pass"), (ATTACK_ACTION, "attack")]
)
def test_step_evaluates_pass_and_attack_targets(
    action_code: int, action_name: str
) -> None:
    env = parallel_env()
    env.reset(seed=3)
    actions = {agent: make_action() for agent in env.agents}
    actions["team_a_1"] = make_action(ball_action=action_code, target=(4.5, 18.0))
    _, _, _, _, infos = env.step(actions)
    result = infos["team_a_1"]["ball_target"]
    assert isinstance(result, dict)
    assert result["action_type"] == action_name
    env.close()


def test_environment_truncates_at_max_cycles() -> None:
    env = parallel_env(max_cycles=2)
    env.reset(seed=4)
    actions = {agent: make_action() for agent in env.agents}
    _, _, _, first_truncations, _ = env.step(actions)
    assert not any(first_truncations.values())
    _, _, _, second_truncations, _ = env.step(actions)
    assert all(second_truncations.values())
    assert env.agents == []
    env.close()


def test_pettingzoo_parallel_api() -> None:
    parallel_api_test(parallel_env(max_cycles=50), num_cycles=25)
