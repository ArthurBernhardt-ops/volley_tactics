from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from volleyball_rl import params
from volleyball_rl.ball import BallActionType
from volleyball_rl.environment import ATTACK_ACTION, PASS_ACTION
from volleyball_rl.geometry import Team
from volleyball_rl.gym_env import (
    Volleyball3v3TeamEnv,
    make_random_diagnostic_vector_env,
)
from volleyball_rl.paired_match import (
    ACTION_DIM,
    ACTION_INDEX_MAP,
    OBSERVATION_DIM,
    OBSERVATION_INDEX_MAP,
    FrozenPPOAdapter,
    MatchPhase,
    PairedTeamMatch,
    RandomTeamAgentAdapter,
)
from volleyball_rl.policies.base import global_position_to_team_local


def action(
    *,
    movements: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    lateral: float = 0.0,
    forward: float = 1.0,
    aggression: float = 1.0,
) -> np.ndarray:
    return np.asarray([*movements, lateral, forward, aggression], dtype=np.float32)


def finish_setup(match: PairedTeamMatch) -> None:
    while match.current_setup_actor is not None:
        match.apply_setup_action(
            match.current_setup_actor,
            action(),
        )


@pytest.mark.parametrize("identity", ["ppo_a", "ppo_b"])
def test_sb3_check_env_passes_for_both_perspectives(identity: str) -> None:
    env = Volleyball3v3TeamEnv(
        controlled_identity=identity,  # type: ignore[arg-type]
        opponent_adapter=RandomTeamAgentAdapter(10),
    )
    check_env(env, warn=True)
    env.close()


def test_observation_layout_is_documented_finite_and_bounded() -> None:
    match = PairedTeamMatch()
    observations = match.reset(seed=11)
    assert OBSERVATION_DIM == 73
    assert max(stop for _, stop, _ in OBSERVATION_INDEX_MAP.values()) == 73
    assert set(ACTION_INDEX_MAP) == {"rally", "formation_setup"}
    for observation in observations.values():
        assert observation.shape == (OBSERVATION_DIM,)
        assert observation.dtype == np.float32
        assert np.isfinite(observation).all()
        assert np.all((-1.0 <= observation) & (observation <= 1.0))


def test_sequential_setup_has_no_server_or_backline_constraint() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=12,
        initial_receiving_team=Team.B,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    initial_target = match.simulator.initial_ball_target
    first_action = np.array(
        [-1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.4, 0.4, -0.2],
        dtype=np.float32,
    )
    match.apply_setup_action("ppo_a", first_action)
    assert match.phase is MatchPhase.SECOND_FORMATION
    assert match.current_setup_actor == "ppo_b"
    second_observation = match.observation("ppo_b")
    opponent_positions = second_observation[
        slice(*OBSERVATION_INDEX_MAP["opponent_positions"][:2])
    ]
    assert np.any(opponent_positions != 0.0)

    match.apply_setup_action("ppo_b", np.full(ACTION_DIM, 1.0, dtype=np.float32))
    assert match.phase is MatchPhase.RALLY
    assert match.setup_order == ["ppo_a", "ppo_b"]
    reserved = match.observation("ppo_a")[
        slice(*OBSERVATION_INDEX_MAP["reserved_server_slots"][:2])
    ]
    assert reserved == pytest.approx([0.0, 0.0, 0.0])
    assert match.simulator.ball.airborne
    assert match.simulator.ball.action_type is BallActionType.FREE_BALL
    assert match.simulator.initial_ball_target == pytest.approx(initial_target)
    for player in match.simulator.players.values():
        if player.team is Team.A:
            assert 0.0 <= player.position[1] <= params.NET_Y
        else:
            assert params.NET_Y <= player.position[1] <= params.COURT_LENGTH


def test_paired_setup_jitter_is_seeded_and_legal_without_server() -> None:
    positions = []
    for seed in (400, 400, 401):
        match = PairedTeamMatch(reset_position_jitter=0.1)
        match.reset(
            seed=seed,
            initial_receiving_team=Team.B,
            identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
        )
        finish_setup(match)
        positions.append(
            np.asarray(
                [
                    match.simulator.players[player_id].position
                    for player_id in match.simulator.possible_agents
                ]
            )
        )
        assert all(
            0.0 <= player.position[1] <= params.NET_Y
            for player in match.simulator.players.values()
            if player.team is Team.A
        )
        assert all(
            params.NET_Y <= player.position[1] <= params.COURT_LENGTH
            for player in match.simulator.players.values()
            if player.team is Team.B
        )
        match.close()
    assert positions[0] == pytest.approx(positions[1])
    assert not np.allclose(positions[0], positions[2])


def test_action_is_held_for_exactly_half_second() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=13,
        initial_receiving_team=Team.B,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    setup = np.zeros(ACTION_DIM, dtype=np.float32)
    setup[8] = 1.0  # Reserved setup component is ignored.
    match.apply_setup_action("ppo_a", setup)
    match.apply_setup_action("ppo_b", setup)
    before = match.simulator.players["team_a_1"].position.copy()
    moving = action(movements=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    match.step_interval({"ppo_a": moving, "ppo_b": action()})
    after = match.simulator.players["team_a_1"].position
    assert match.last_interval_substeps == params.PPO_DECISION_SUBSTEPS == 1
    assert match.simulator.time == pytest.approx(params.PPO_DECISION_INTERVAL_SECONDS)
    assert after[0] - before[0] == pytest.approx(
        params.PLAYER_FORWARD_SPEED
        * params.PLAYER_LATERAL_SPEED_RATIO
        * params.PPO_DECISION_INTERVAL_SECONDS
    )


def test_team_b_local_forward_movement_is_applied_in_paired_match() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=132,
        initial_receiving_team=Team.A,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match)
    before = match.simulator.players["team_b_1"].position.copy()
    team_b_action = action(
        movements=(0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        forward=-0.5,
    )
    match.step_interval({"ppo_a": action(), "ppo_b": team_b_action})
    after = match.simulator.players["team_b_1"].position
    assert after[1] < before[1]


def test_team_b_receives_fast_attack_before_net_crossing_update() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=133,
        initial_receiving_team=Team.A,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match)
    simulator = match.simulator
    simulator.players["team_b_1"].position = np.array([7.0, 16.0])
    simulator.players["team_b_2"].position = np.array([2.0, 14.0])
    simulator.players["team_b_3"].position = np.array([4.5, 12.0])
    target = np.array([8.0, 17.0])
    start = np.array([4.5, 8.0])
    displacement = target - start
    simulator.ball.position = start
    simulator.ball.realized_target = target
    simulator.ball.velocity = displacement / np.linalg.norm(displacement) * 16.0
    simulator.ball.flight_time_remaining = np.linalg.norm(displacement) / 16.0
    simulator.ball.airborne = True
    simulator.ball.last_touch_team = Team.A
    simulator.ball.last_touch_player = "team_a_1"
    simulator.ball.action_type = BallActionType.ATTACK
    simulator.ball.flight_id += 1
    simulator.rally.team_in_possession = Team.A
    simulator.rally.contacts_used = 1

    match._refresh_interception_assignment()
    assignment = match.interception_assignment(Team.B)
    assert assignment is not None and assignment.player_id == "team_b_1"
    raw = action(
        movements=(0.0, 0.0, 0.25, -0.5, -0.75, 0.5),
        forward=-0.5,
    )
    decoded = match._decode_rally_action("ppo_b", raw)
    assert np.linalg.norm(decoded["team_b_1"]["movement"]) > 0.0
    assert decoded["team_b_1"]["ball_action"] == PASS_ACTION
    assert decoded["team_b_2"]["movement"] == pytest.approx(raw[2:4])
    assert decoded["team_b_3"]["movement"] == pytest.approx(raw[4:6])
    one_hot = match.observation("ppo_b")[
        slice(*OBSERVATION_INDEX_MAP["designated_receiver"][:2])
    ]
    assert one_hot == pytest.approx([1.0, 0.0, 0.0])

    before = simulator.players["team_b_1"].position.copy()
    match.step_interval({"ppo_a": action(), "ppo_b": raw})
    assert not np.allclose(simulator.players["team_b_1"].position, before)


@pytest.mark.parametrize("receiving_team", [Team.A, Team.B])
def test_interception_helper_enables_initial_reception(
    receiving_team: Team,
) -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=134,
        initial_receiving_team=receiving_team,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match)
    zero = action(forward=0.0)
    for _ in range(20):
        match.step_interval({"ppo_a": zero, "ppo_b": zero})
        contacts = [
            event
            for event in match.simulator.event_log
            if event["event"] == "contact"
        ]
        if contacts or match.done:
            break
    assert contacts
    assert contacts[0]["team"] == receiving_team.value
    assert (
        contacts[0]["candidate_players"][0]["distance"]
        <= params.PLAYER_CONTACT_RADIUS + 1e-12
    )


def test_neutral_ball_launch_replaces_player_serve() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=14,
        initial_receiving_team=Team.B,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match)
    for _ in range(10):
        result = match.step_interval({"ppo_a": action(), "ppo_b": action()})
        if result.terminated or result.truncated:
            break
    launch_events = [
        event
        for event in match.simulator.event_log
        if event["event"] == "initial_ball_launch"
    ]
    assert len(launch_events) == 1
    assert not any(
        event["event"] == "serve" for event in match.simulator.event_log
    )
    assert launch_events[0]["speed"] == pytest.approx(2.0)


def test_ppo_observation_contains_exact_predicted_ground_contact() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=140,
        initial_receiving_team=Team.B,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match)
    target = match.simulator.ball.realized_target
    assert target is not None
    start, stop, _ = OBSERVATION_INDEX_MAP["predicted_ball_position"]
    for identity in ("ppo_a", "ppo_b"):
        team = match.identity_to_team[identity]
        local = global_position_to_team_local(target, team)
        expected = np.array(
            [
                local[0] / (params.COURT_WIDTH / 2.0),
                local[1] / params.HALF_COURT_LENGTH,
            ]
        )
        assert match.observation(identity)[start:stop] == pytest.approx(expected)


def test_successful_contact_bonus_is_event_based() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=15,
        initial_receiving_team=Team.A,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    serving_setup = np.array([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0])
    receiving_setup = np.array([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    match.apply_setup_action("ppo_b", serving_setup)
    match.apply_setup_action("ppo_a", receiving_setup)

    simulator = match.simulator
    receiver = simulator.players["team_a_1"]
    simulator.ball.position = receiver.position.copy()
    simulator.ball.realized_target = receiver.position.copy()
    simulator.ball.velocity = np.zeros(2)
    simulator.ball.flight_time_remaining = params.SIM_DT
    simulator.ball.airborne = True
    simulator.ball.owning_team = Team.A
    simulator.ball.last_touch_team = Team.B
    simulator.ball.last_touch_player = "team_b_1"
    simulator.ball.action_type = BallActionType.ATTACK
    simulator.ball.crossed_net_this_flight = True
    simulator.rally.team_in_possession = Team.A
    simulator.rally.contacts_used = 0

    result = match.step_interval(
        {
            "ppo_a": action(lateral=1.0, forward=-0.5),
            "ppo_b": action(),
        }
    )
    assert result.rewards["ppo_a"] == pytest.approx(params.REWARD_SUCCESSFUL_CONTACT)
    components = result.infos["ppo_a"]["reward_components"]
    assert components["successful_contact"] == pytest.approx(0.02)
    assert result.infos["ppo_a"]["successful_contacts"] == 1
    assert sum(event["event"] == "contact" for event in simulator.event_log) == 1


def test_score_and_concede_rewards_and_terminal_reset() -> None:
    env = Volleyball3v3TeamEnv(
        controlled_identity="ppo_a",
        opponent_adapter=RandomTeamAgentAdapter(16),
    )
    env.reset(
        seed=16,
        options={
            "serving_team": Team.A.value,
            "identity_to_team": {"ppo_a": Team.A.value, "ppo_b": Team.B.value},
        },
    )
    env.step(action())  # Controlled serving formation; opponent setup is automatic.
    simulator = env.match.simulator
    target = np.array([0.25, params.COURT_LENGTH - 0.25])
    simulator.ball.position = target.copy()
    simulator.ball.realized_target = target.copy()
    simulator.ball.velocity = np.zeros(2)
    simulator.ball.flight_time_remaining = params.SIM_DT
    simulator.ball.airborne = True
    simulator.ball.owning_team = Team.B
    simulator.ball.last_touch_team = Team.A
    simulator.ball.last_touch_player = "team_a_1"
    simulator.ball.action_type = BallActionType.ATTACK
    simulator.ball.crossed_net_this_flight = True
    simulator.rally.team_in_possession = Team.B
    simulator.rally.contacts_used = 0
    for player_id in ("team_b_1", "team_b_2", "team_b_3"):
        simulator.players[player_id].position = np.array([8.5, 10.0])

    _, reward, terminated, truncated, info = env.step(action())
    assert terminated and not truncated
    assert reward == pytest.approx(1.0)
    assert info["reward_components"]["scoring"] == pytest.approx(1.0)
    assert env.match.last_reward_components["ppo_b"].conceded == pytest.approx(-0.5)
    observation, reset_info = env.reset(seed=17)
    assert env.observation_space.contains(observation)
    assert reset_info["simulator_time"] == 0.0
    env.close()


def test_timeout_at_120_seconds_is_zero_reward_truncation() -> None:
    env = Volleyball3v3TeamEnv(
        controlled_identity="ppo_a",
        opponent_adapter=RandomTeamAgentAdapter(18),
    )
    env.reset(seed=18)
    env.step(action())
    simulator = env.match.simulator
    simulator.time = params.MAX_RALLY_SECONDS - params.SIM_DT
    simulator.cycle = params.MAX_RALLY_STEPS - 1
    _, reward, terminated, truncated, info = env.step(action())
    assert not terminated and truncated
    assert reward == pytest.approx(0.0)
    assert simulator.time == pytest.approx(120.0)
    assert info["reward_components"]["timeout"] == pytest.approx(0.0)
    env.close()


def test_seeded_reset_reproduces_side_target_and_observation() -> None:
    def snapshot() -> tuple[np.ndarray, dict[str, Any]]:
        env = Volleyball3v3TeamEnv(
            controlled_identity="ppo_b",
            opponent_adapter=RandomTeamAgentAdapter(19),
        )
        observation, info = env.reset(seed=1_919)
        result = (observation.copy(), info)
        env.close()
        return result

    first_observation, first_info = snapshot()
    second_observation, second_info = snapshot()
    assert first_observation == pytest.approx(second_observation)
    for key in (
        "physical_team",
        "initial_receiving_identity",
        "phase",
        "setup_order",
    ):
        assert first_info[key] == second_info[key]


def test_seeded_resets_sample_both_initial_target_sides_and_physical_sides() -> None:
    match = PairedTeamMatch()
    receiving: set[Team] = set()
    ppo_a_sides: set[Team] = set()
    for seed in range(30):
        match.reset(seed=seed)
        receiving.add(match.simulator.initial_receiving_team)
        ppo_a_sides.add(match.identity_to_team["ppo_a"])
    assert receiving == {Team.A, Team.B}
    assert ppo_a_sides == {Team.A, Team.B}


def test_canonical_perspectives_use_identical_bounds_and_mirrored_positions() -> None:
    match_a = PairedTeamMatch()
    match_a.reset(
        seed=20,
        initial_receiving_team=Team.A,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match_a)
    match_b = PairedTeamMatch()
    match_b.reset(
        seed=20,
        initial_receiving_team=Team.B,
        identity_to_team={"ppo_a": Team.B, "ppo_b": Team.A},
    )
    finish_setup(match_b)
    assert match_a.observation("ppo_a") == pytest.approx(match_b.observation("ppo_a"))


def test_vector_env_workers_have_isolated_adapters_and_state() -> None:
    vector_env = make_random_diagnostic_vector_env(n_envs=2, seed=21)
    observations = vector_env.reset()
    assert observations.shape == (2, OBSERVATION_DIM)
    assert (
        vector_env.envs[0].opponent_adapter is not vector_env.envs[1].opponent_adapter
    )
    assert vector_env.envs[0].match is not vector_env.envs[1].match
    actions = np.zeros((2, ACTION_DIM), dtype=np.float32)
    observations, rewards, dones, infos = vector_env.step(actions)
    assert observations.shape == (2, OBSERVATION_DIM)
    assert np.isfinite(rewards).all()
    assert dones.shape == (2,)
    assert len(infos) == 2
    vector_env.close()


def test_frozen_ppo_adapter_only_calls_predict() -> None:
    class Model:
        def __init__(self) -> None:
            self.calls = 0

        def predict(
            self, observation: np.ndarray, deterministic: bool
        ) -> tuple[np.ndarray, None]:
            self.calls += 1
            assert observation.shape == (OBSERVATION_DIM,)
            assert deterministic
            return np.zeros(ACTION_DIM, dtype=np.float32), None

    model = Model()
    adapter = FrozenPPOAdapter(model)
    predicted = adapter.predict(
        np.zeros(OBSERVATION_DIM, dtype=np.float32), deterministic=True
    )
    assert predicted == pytest.approx(np.zeros(ACTION_DIM))
    assert model.calls == 1


def test_player_positions_remain_finite_after_random_team_decisions() -> None:
    env = Volleyball3v3TeamEnv(
        controlled_identity="ppo_a",
        opponent_adapter=RandomTeamAgentAdapter(22),
    )
    observation, _ = env.reset(seed=22)
    rng = np.random.default_rng(23)
    for _ in range(100):
        observation, reward, terminated, truncated, _ = env.step(
            rng.uniform(-1.0, 1.0, ACTION_DIM).astype(np.float32)
        )
        assert env.observation_space.contains(observation)
        assert np.isfinite(reward)
        assert all(
            np.isfinite(player.position).all()
            for player in env.match.simulator.players.values()
        )
        if terminated or truncated:
            observation, _ = env.reset()
    env.close()


def test_team_local_target_is_mirrored_by_physical_side() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=24,
        initial_receiving_team=Team.B,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match)
    shared = action(lateral=0.5, forward=0.75)
    decoded_a = match._decode_rally_action("ppo_a", shared)
    decoded_b = match._decode_rally_action("ppo_b", shared)
    target_a = np.asarray(decoded_a["team_a_1"]["target"])
    target_b = np.asarray(decoded_b["team_b_1"]["target"])
    local_a = global_position_to_team_local(target_a, Team.A)
    local_b = global_position_to_team_local(target_b, Team.B)
    assert local_a == pytest.approx(local_b)


def test_target_side_selects_pass_or_attack_and_third_contact_forces_attack() -> None:
    match = PairedTeamMatch()
    match.reset(
        seed=141,
        initial_receiving_team=Team.A,
        identity_to_team={"ppo_a": Team.A, "ppo_b": Team.B},
    )
    finish_setup(match)
    match.simulator.rally.team_in_possession = Team.A
    match.simulator.rally.contacts_used = 0
    own_side = match._decode_rally_action("ppo_a", action(forward=-0.5))
    opponent_side = match._decode_rally_action("ppo_a", action(forward=0.5))
    assert {intent["ball_action"] for intent in own_side.values()} == {PASS_ACTION}
    assert {intent["ball_action"] for intent in opponent_side.values()} == {
        ATTACK_ACTION
    }

    match.simulator.rally.contacts_used = 2
    third = match._decode_rally_action("ppo_a", action(forward=-0.5))
    assert {intent["ball_action"] for intent in third.values()} == {ATTACK_ACTION}
