from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from volleyball_rl import params
from volleyball_rl.ball import BallActionType
from volleyball_rl.environment import (
    ATTACK_ACTION,
    NO_BALL_ACTION,
    PASS_ACTION,
    SERVE_ACTION,
    Volleyball3v3Env,
)
from volleyball_rl.environment import (
    parallel_env as _parallel_env,
)
from volleyball_rl.geometry import Team

Action = dict[str, object]
Policy = Callable[[Volleyball3v3Env], dict[str, Action]]


def parallel_env(**kwargs: object) -> Volleyball3v3Env:
    """Legacy fixture for Prompt-3 contact-sequence regression tests."""

    return _parallel_env(initial_ball_mode="legacy_serve", **kwargs)


def make_action(
    movement: tuple[float, float] = (0.0, 0.0),
    ball_action: int = NO_BALL_ACTION,
    target: tuple[float, float] = (4.5, 9.0),
) -> Action:
    return {
        "movement": np.asarray(movement, dtype=np.float32),
        "ball_action": ball_action,
        "target": np.asarray(target, dtype=np.float32),
    }


def blank_actions(env: Volleyball3v3Env) -> dict[str, Action]:
    return {agent: make_action() for agent in env.agents}


def run_until_done(
    env: Volleyball3v3Env,
    policy: Policy,
    *,
    step_limit: int = 500,
) -> int:
    steps = 0
    while env.agents and steps < step_limit:
        env.step(policy(env))
        steps += 1
    assert not env.agents, "scripted rally exceeded its step limit"
    return steps


def unreturned_serve_policy(
    target: tuple[float, float] = (0.5, 17.5),
) -> Policy:
    def policy(env: Volleyball3v3Env) -> dict[str, Action]:
        actions = blank_actions(env)
        if env.ball.last_touch_team is None and not env.ball.airborne:
            actions[env.serving_player] = make_action(
                ball_action=SERVE_ACTION, target=target
            )
        return actions

    return policy


def scripted_contact_policy(contact_count: int) -> Policy:
    assert contact_count in {1, 2, 3}

    def policy(env: Volleyball3v3Env) -> dict[str, Action]:
        actions = blank_actions(env)
        if env.ball.last_touch_team is None and not env.ball.airborne:
            actions[env.serving_player] = make_action(
                ball_action=SERVE_ACTION,
                target=tuple(env.players["team_b_1"].position),
            )
        elif env.team_in_possession is Team.B:
            if env.contacts_used == 0:
                action = ATTACK_ACTION if contact_count == 1 else PASS_ACTION
                target = (
                    (0.5, 0.5)
                    if action == ATTACK_ACTION
                    else tuple(env.players["team_b_2"].position)
                )
                actions["team_b_1"] = make_action(ball_action=action, target=target)
            elif env.contacts_used == 1 and contact_count >= 2:
                action = ATTACK_ACTION if contact_count == 2 else PASS_ACTION
                target = (
                    (0.5, 0.5)
                    if action == ATTACK_ACTION
                    else tuple(env.players["team_b_3"].position)
                )
                actions["team_b_2"] = make_action(ball_action=action, target=target)
            elif env.contacts_used == 2 and contact_count == 3:
                actions["team_b_3"] = make_action(
                    ball_action=ATTACK_ACTION, target=(0.5, 0.5)
                )
        return actions

    return policy


def replay(seed: int) -> tuple[list[dict[str, object]], dict[str, object], int]:
    env = parallel_env(reset_position_jitter=0.15)
    env.reset(seed=seed)
    steps = run_until_done(env, unreturned_serve_policy())
    return env.event_log, env.rally.snapshot(), steps


def test_deterministic_replay() -> None:
    first_log, first_state, first_steps = replay(1234)
    second_log, second_state, second_steps = replay(1234)
    assert first_log == second_log
    assert first_state == second_state
    assert first_steps == second_steps


def test_default_rally_starts_with_seeded_center_free_ball() -> None:
    first = _parallel_env(reset_position_jitter=0.0)
    second = _parallel_env(reset_position_jitter=0.0)
    first.reset(seed=2026)
    second.reset(seed=2026)

    assert first.ball.airborne
    assert first.ball.action_type is not None
    assert first.ball.action_type.value == "free_ball"
    assert first.ball.position == pytest.approx(
        [params.COURT_WIDTH / 2.0, params.NET_Y]
    )
    assert np.linalg.norm(first.ball.velocity) == pytest.approx(
        params.INITIAL_FREE_BALL_SPEED
    )
    assert first.initial_receiving_team is second.initial_receiving_team
    assert first.initial_ball_target == pytest.approx(second.initial_ball_target)
    assert first.ball.velocity == pytest.approx(second.ball.velocity)

    target = first.initial_ball_target
    assert target is not None
    assert 0.0 <= target[0] <= params.COURT_WIDTH
    if first.initial_receiving_team is Team.A:
        assert 0.0 <= target[1] <= params.HALF_COURT_LENGTH / 3.0
    else:
        assert 2.0 * params.HALF_COURT_LENGTH - 3.0 <= target[1] <= params.COURT_LENGTH
    assert [event["event"] for event in first.event_log] == [
        "rally_start",
        "initial_ball_launch",
    ]


def test_default_free_ball_needs_no_serve_action() -> None:
    env = _parallel_env(reset_position_jitter=0.0)
    env.reset(seed=55)
    receiving = env.initial_receiving_team
    run_until_done(env, blank_actions)
    assert not any(event["event"] == "serve" for event in env.event_log)
    assert env.termination_reason == "ball_landed_in"
    assert env.rally_winner is (Team.B if receiving is Team.A else Team.A)


def test_target_noise_is_part_of_seeded_replay() -> None:
    def run() -> list[dict[str, object]]:
        env = parallel_env(
            reset_position_jitter=0.1,
            enable_target_noise=True,
        )
        env.reset(seed=4321)
        run_until_done(env, unreturned_serve_policy(target=(4.5, 17.0)))
        return env.event_log

    assert run() == run()


def test_reset_jitter_is_seeded_and_disableable() -> None:
    first = parallel_env(reset_position_jitter=0.2)
    second = parallel_env(reset_position_jitter=0.2)
    first.reset(seed=77)
    second.reset(seed=77)
    for agent in first.possible_agents:
        assert first.players[agent].position == pytest.approx(
            second.players[agent].position
        )

    fixed = parallel_env(reset_position_jitter=0.2)
    fixed.reset(seed=77, options={"reset_position_jitter": 0.0})
    assert fixed.players["team_a_1"].position == pytest.approx(
        params.TEAM_A_START_POSITIONS[0]
    )


@pytest.mark.parametrize("contact_count", [1, 2, 3])
def test_legal_contact_sequences(contact_count: int) -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=10)
    run_until_done(env, scripted_contact_policy(contact_count))
    contacts = [event for event in env.event_log if event["event"] == "contact"]
    assert [event["contact_number"] for event in contacts] == list(
        range(1, contact_count + 1)
    )
    assert contacts[-1]["action_type"] == "attack"
    if contact_count >= 2:
        assert contacts[1]["action_type"] in {"controlled_pass", "attack"}
    assert env.rally_winner is Team.B
    assert env.termination_reason == "ball_landed_in"


def test_complete_three_contact_script_logs_reception_set_and_attack() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=11)
    run_until_done(env, scripted_contact_policy(3))
    contacts = [event for event in env.event_log if event["event"] == "contact"]
    assert [event["action_type"] for event in contacts] == [
        "controlled_pass",
        "controlled_pass",
        "attack",
    ]
    assert all(
        key in event
        for event in contacts
        for key in (
            "time",
            "team",
            "player",
            "contact_number",
            "player_position",
            "requested_target",
            "realized_target",
            "directional_angle",
            "allowed_reach",
            "actual_distance",
            "candidate_players",
        )
    )
    event_names = {event["event"] for event in env.event_log}
    assert {
        "rally_start",
        "serve",
        "contact",
        "requested_ball_target",
        "realized_ball_target",
        "ball_crossed_net",
        "ball_landed",
        "rally_end",
    } <= event_names


def test_fourth_contact_is_a_fault() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=12)
    receiver = env.players["team_b_1"]
    env.ball.position = receiver.position.copy()
    env.ball.realized_target = receiver.position.copy()
    env.ball.velocity = np.zeros(2)
    env.ball.flight_time_remaining = params.SIM_DT
    env.ball.airborne = True
    env.ball.owning_team = Team.B
    env.ball.last_touch_team = Team.B
    env.ball.last_touch_player = "team_b_2"
    env.ball.action_type = BallActionType.CONTROLLED_PASS
    env.rally.team_in_possession = Team.B
    env.rally.contacts_used = 3
    actions = blank_actions(env)
    actions["team_b_1"] = make_action(
        ball_action=PASS_ACTION,
        target=tuple(env.players["team_a_1"].position),
    )
    env.step(actions)
    assert env.termination_reason == "fourth_contact"
    assert env.rally_winner is Team.A
    fault = next(event for event in env.event_log if event["event"] == "fault")
    assert fault["contact_number"] == 4


def test_consecutive_player_contact_rule() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=13)

    def policy(current: Volleyball3v3Env) -> dict[str, Action]:
        actions = blank_actions(current)
        if current.ball.last_touch_team is None and not current.ball.airborne:
            actions[current.serving_player] = make_action(
                ball_action=SERVE_ACTION,
                target=tuple(current.players["team_b_1"].position),
            )
        elif current.team_in_possession is Team.B and current.contacts_used == 0:
            position = current.players["team_b_1"].position
            actions["team_b_1"] = make_action(
                ball_action=PASS_ACTION,
                target=(float(position[0]), float(position[1] + 0.2)),
            )
        elif current.team_in_possession is Team.B and current.contacts_used == 1:
            actions["team_b_1"] = make_action(
                ball_action=PASS_ACTION,
                target=tuple(current.players["team_b_2"].position),
            )
        return actions

    run_until_done(env, policy)
    assert env.termination_reason == "consecutive_player_contact"
    assert env.rally_winner is Team.A


def test_contact_radius_is_exactly_thirty_centimetres() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=130)
    player = env.players["team_b_1"]
    env.ball.position = player.position + np.array([0.3, 0.0])
    assert [candidate[2] for candidate in env._contact_candidates(Team.B)] == [
        "team_b_1"
    ]
    env.ball.position = player.position + np.array([0.300_001, 0.0])
    assert env._contact_candidates(Team.B) == []


def test_third_contact_pass_request_is_forced_to_attack() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=131)
    receiver = env.players["team_b_1"]
    env.ball.position = receiver.position.copy()
    env.ball.realized_target = receiver.position.copy()
    env.ball.velocity = np.zeros(2)
    env.ball.flight_time_remaining = params.SIM_DT
    env.ball.airborne = True
    env.ball.owning_team = Team.B
    env.ball.last_touch_team = Team.B
    env.ball.last_touch_player = "team_b_2"
    env.ball.action_type = BallActionType.CONTROLLED_PASS
    env.rally.team_in_possession = Team.B
    env.rally.contacts_used = 2
    actions = blank_actions(env)
    actions["team_b_1"] = make_action(
        ball_action=PASS_ACTION,
        target=tuple(env.players["team_a_1"].position),
    )
    env.step(actions)
    contacts = [event for event in env.event_log if event["event"] == "contact"]
    assert contacts[-1]["contact_number"] == 3
    assert contacts[-1]["action_type"] == "attack"


def test_serve_crosses_net_and_resets_contact_counter() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=14)
    crossed = False
    for _ in range(100):
        env.step(unreturned_serve_policy()(env))
        if any(event["event"] == "ball_crossed_net" for event in env._step_events):
            crossed = True
            break
    assert crossed
    assert env.team_in_possession is Team.B
    assert env.contacts_used == 0


def test_contact_counter_resets_after_attack_crosses() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=15)
    policy = scripted_contact_policy(1)
    crossed_after_contact = False
    for _ in range(200):
        env.step(policy(env))
        if env.team_in_possession is Team.A and env.ball.last_touch_team is Team.B:
            crossed_after_contact = True
            break
    assert crossed_after_contact
    assert env.contacts_used == 0


def test_in_bounds_unreturned_ball_and_noisy_out_serve() -> None:
    in_env = parallel_env(reset_position_jitter=0.0)
    in_env.reset(seed=16)
    run_until_done(in_env, unreturned_serve_policy())
    assert in_env.termination_reason == "ball_landed_in"
    assert in_env.rally_winner is Team.A

    out_env = parallel_env(
        reset_position_jitter=0.0,
        enable_target_noise=True,
    )
    out_env.reset(seed=4)
    run_until_done(out_env, unreturned_serve_policy(target=(0.0, 17.5)))
    assert out_env.ball.realized_target is not None
    assert out_env.ball.realized_target[0] < 0.0
    assert out_env.termination_reason == "serve_out"
    assert out_env.rally_winner is Team.B
    requested_event = next(
        event
        for event in out_env.event_log
        if event["event"] == "requested_ball_target"
    )
    realized_event = next(
        event for event in out_env.event_log if event["event"] == "realized_ball_target"
    )
    assert requested_event["target"] != realized_event["target"]


def test_noisy_attack_out_loses_rally() -> None:
    env = parallel_env(reset_position_jitter=0.0, enable_target_noise=False)
    env.reset(seed=4)

    def policy(current: Volleyball3v3Env) -> dict[str, Action]:
        actions = blank_actions(current)
        if current.ball.last_touch_team is None and not current.ball.airborne:
            actions[current.serving_player] = make_action(
                ball_action=SERVE_ACTION,
                target=tuple(current.players["team_b_1"].position),
            )
        elif current.team_in_possession is Team.B and current.contacts_used == 0:
            current.enable_target_noise = True
            actions["team_b_1"] = make_action(
                ball_action=ATTACK_ACTION,
                target=(0.0, 0.5),
            )
        return actions

    run_until_done(env, policy)
    assert env.ball.realized_target is not None
    assert env.ball.realized_target[0] < 0.0
    assert env.termination_reason == "attack_out"
    assert env.rally_winner is Team.A


@pytest.mark.parametrize(
    "action_code, expected_type",
    [(PASS_ACTION, "controlled_pass"), (ATTACK_ACTION, "attack")],
)
def test_pass_and_attack_targets_use_directional_reach(
    action_code: int, expected_type: str
) -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=17)

    def policy(current: Volleyball3v3Env) -> dict[str, Action]:
        actions = blank_actions(current)
        if current.ball.last_touch_team is None and not current.ball.airborne:
            actions[current.serving_player] = make_action(
                ball_action=SERVE_ACTION,
                target=tuple(current.players["team_b_1"].position),
            )
        elif current.team_in_possession is Team.B and current.contacts_used == 0:
            actions["team_b_1"] = make_action(
                ball_action=action_code,
                target=(float(current.players["team_b_1"].position[0]), 30.0),
            )
        return actions

    run_until_done(env, policy)
    contact = next(event for event in env.event_log if event["event"] == "contact")
    assert contact["action_type"] == expected_type
    assert contact["actual_distance"] > contact["allowed_reach"]
    realized_distance = np.linalg.norm(
        np.asarray(contact["realized_target"]) - np.asarray(contact["player_position"])
    )
    assert realized_distance == pytest.approx(contact["allowed_reach"])
    assert contact["reach_clipped"] is True


def test_players_move_continuously_during_ball_flight() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=18)
    env.step(
        unreturned_serve_policy(target=tuple(env.players["team_b_1"].position))(env)
    )
    assert env.ball.airborne
    before = env.players["team_b_1"].position.copy()
    actions = blank_actions(env)
    actions["team_b_1"] = make_action(movement=(0.0, 1.0))
    env.step(actions)
    assert env.players["team_b_1"].position[1] < before[1]
    assert env.players["team_b_1"].velocity[1] < 0.0


def test_multiple_contact_candidates_use_distance_then_stable_index() -> None:
    env = parallel_env(reset_position_jitter=0.0)
    env.reset(seed=19)
    shared_target = np.array([4.5, 13.5])
    env.players["team_b_1"].position = shared_target.copy()
    env.players["team_b_2"].position = shared_target.copy()

    def policy(current: Volleyball3v3Env) -> dict[str, Action]:
        actions = blank_actions(current)
        if current.ball.last_touch_team is None and not current.ball.airborne:
            actions[current.serving_player] = make_action(
                ball_action=SERVE_ACTION, target=tuple(shared_target)
            )
        elif current.team_in_possession is Team.B:
            for agent in ("team_b_1", "team_b_2"):
                actions[agent] = make_action(
                    ball_action=ATTACK_ACTION, target=(0.5, 0.5)
                )
        return actions

    run_until_done(env, policy)
    contact = next(event for event in env.event_log if event["event"] == "contact")
    assert contact["player"] == "team_b_1"
    assert [candidate["player"] for candidate in contact["candidate_players"]][:2] == [
        "team_b_1",
        "team_b_2",
    ]


def test_team_a_and_b_rallies_are_mirrored() -> None:
    def run(team: Team, target: tuple[float, float]) -> tuple[Volleyball3v3Env, int]:
        env = parallel_env(serving_team=team, reset_position_jitter=0.0)
        env.reset(seed=20)
        steps = run_until_done(env, unreturned_serve_policy(target))
        return env, steps

    team_a, steps_a = run(Team.A, (0.5, 17.5))
    team_b, steps_b = run(Team.B, (8.5, 0.5))
    assert steps_a == steps_b
    assert team_a.rally_winner is Team.A
    assert team_b.rally_winner is Team.B
    crossing_a = next(
        event for event in team_a.event_log if event["event"] == "ball_crossed_net"
    )
    crossing_b = next(
        event for event in team_b.event_log if event["event"] == "ball_crossed_net"
    )
    assert crossing_b["position"][0] == pytest.approx(
        params.COURT_WIDTH - crossing_a["position"][0]
    )
    assert crossing_b["time"] == pytest.approx(crossing_a["time"])
