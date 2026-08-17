"""Validation gates for recurrent one-policy historical self-play."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from volleyball_rl.paired_match import ACTION_DIM, OBSERVATION_DIM
from volleyball_rl.self_play import OpponentPool
from volleyball_rl.training.config import TrainingConfig
from volleyball_rl.training.recurrent_ppo import (
    FrozenRecurrentPolicyAdapter,
    TruncatedRecurrentRolloutBuffer,
)
from volleyball_rl.training.self_play_trainer import SelfPlayTrainer
from volleyball_rl.visualization import plot_ball_trajectory


def recurrent_config(output: Path, *, epochs: int = 1) -> TrainingConfig:
    n_steps = 16
    return TrainingConfig(
        n_steps=n_steps,
        batch_size=16,
        n_epochs=1,
        n_envs=1,
        total_timesteps=n_steps * epochs,
        network_arch=(16,),
        lstm_hidden_size=16,
        actor_encoder_size=16,
        critic_encoder_size=16,
        actor_hidden_sizes=(16,),
        critic_hidden_sizes=(16,),
        opponent_snapshot_interval=5,
        max_opponent_snapshots=5,
        self_play_eval_interval=10,
        self_play_eval_rallies=4,
        trajectory_plot_interval=10,
        evaluation_rallies=4,
        scripted_evaluation_rallies=4,
        output_root=output,
        device="cpu",
        use_lstm=True,
        use_self_play=True,
    )


def test_recurrent_timing_and_sampling_validation(tmp_path: Path) -> None:
    config = recurrent_config(tmp_path)
    assert config.history_physics_steps == 20
    assert config.bptt_physics_steps == 20
    assert config.bptt_sequence_steps == 20
    assert config.bptt_sequence_steps * config.decision_interval_seconds == 10.0
    with pytest.raises(ValueError, match="sum to 1.0"):
        TrainingConfig(
            opponent_prob_latest=0.7,
            opponent_prob_historical=0.3,
            opponent_prob_current=0.1,
            opponent_prob_random=0.1,
        )


def test_policy_has_independent_actor_critic_lstm_and_encoders(
    tmp_path: Path,
) -> None:
    trainer = SelfPlayTrainer(recurrent_config(tmp_path))
    model = trainer._new_model(seed=11)
    policy = model.policy
    assert policy.lstm_actor is not policy.lstm_critic
    assert policy.pi_features_extractor is not policy.vf_features_extractor
    assert policy.lstm_actor.hidden_size == 16
    assert policy.lstm_actor.num_layers == 1


def test_rollout_buffer_uses_bounded_episode_safe_sequences_and_real_states() -> None:
    observation_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    buffer = TruncatedRecurrentRolloutBuffer(
        6,
        observation_space,
        action_space,
        (6, 1, 1, 4),
        "cpu",
        n_envs=1,
        sequence_length=2,
    )
    for timestep in range(6):
        state_value = float(timestep + 1)
        state = th.full((1, 1, 4), state_value)
        states = RNNStates((state, state.clone()), (state.clone(), state.clone()))
        buffer.record_step_metadata(
            buffer.pos,
            [
                {
                    "physical_team": "A",
                    "opponent_id": "snapshot_0",
                    "opponent_type": "latest_snapshot",
                    "episode_id": 0 if timestep < 3 else 1,
                }
            ],
        )
        buffer.add(
            np.full((1, 3), timestep, dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            np.asarray([timestep in {0, 3}], dtype=np.float32),
            th.zeros(1),
            th.zeros(1),
            lstm_states=states,
        )

    samples = list(buffer.get(batch_size=6))
    assert len(samples) == 1
    assert all(len(sequence) <= 2 for sequence in buffer.last_sequence_indices)
    assert sum(len(sequence) for sequence in buffer.last_sequence_indices) == 6
    for sequence in buffer.last_sequence_indices:
        assert not np.any(buffer.episode_starts[sequence[1:]])
    expected_states = [
        float(sequence[0] + 1) for sequence in buffer.last_sequence_indices
    ]
    actual_states = samples[0].lstm_states.pi[0][0, :, 0].cpu().tolist()
    assert actual_states == pytest.approx(expected_states)
    assert float(samples[0].mask.sum()) == pytest.approx(6.0)


def test_opponent_pool_sampling_pruning_and_performance_metadata(
    tmp_path: Path,
) -> None:
    class Model:
        def save(self, path: Path) -> None:
            path.with_suffix(".zip").write_bytes(b"checkpoint")

    probabilities = {
        "latest_snapshot": 0.50,
        "historical_snapshot": 0.30,
        "current_policy": 0.10,
        "random_policy": 0.10,
    }
    pool = OpponentPool(
        tmp_path / "pool",
        max_snapshots=5,
        sampling_probabilities=probabilities,
        seed=13,
    )
    for epoch in range(8):
        pool.save_snapshot(
            Model(), epoch=epoch, training_steps=epoch * 10, config={}
        )
    assert len(pool.snapshots) == 5
    assert pool.latest is not None and pool.latest.epoch == 7
    assert min(record.epoch for record in pool.snapshots) == 0

    for _ in range(4_000):
        pool.sample_opponent(current_epoch=8)
    total = sum(pool.sample_counts.values())
    for category, probability in probabilities.items():
        assert pool.sample_counts[category] / total == pytest.approx(
            probability, abs=0.035
        )
    pool.record_result(
        "snapshot_epoch_0007",
        won=True,
        lost=False,
        draw=False,
        points_scored=1,
        points_conceded=0,
        rally_seconds=4.0,
    )
    pool.save_metadata()
    restored = OpponentPool(
        tmp_path / "pool",
        max_snapshots=5,
        sampling_probabilities=probabilities,
        seed=14,
    )
    assert restored.performance["snapshot_epoch_0007"].win_rate == 1.0


def test_frozen_opponents_have_independent_recurrent_state(tmp_path: Path) -> None:
    trainer = SelfPlayTrainer(recurrent_config(tmp_path))
    model = trainer._new_model(seed=15)
    first = FrozenRecurrentPolicyAdapter(
        model.policy, opponent_id="first", opponent_type="current_policy"
    )
    second = FrozenRecurrentPolicyAdapter(
        model.policy, opponent_id="second", opponent_type="current_policy"
    )
    observation = np.zeros(OBSERVATION_DIM, dtype=np.float32)
    first.reset()
    second.reset()
    first.predict(observation, deterministic=True)
    second.predict(observation, deterministic=True)
    assert first.actor_state is not second.actor_state
    first.predict(observation, deterministic=True)
    assert first.actor_state is not None and second.actor_state is not None
    assert not np.allclose(first.actor_state[0], second.actor_state[0])
    assert all(not parameter.requires_grad for parameter in first.policy.parameters())
    assert first.predict(observation).shape == (ACTION_DIM,)
    first.reset()
    assert first.actor_state is None


def test_headless_trajectory_plot_has_fixed_court_bounds(tmp_path: Path) -> None:
    trajectory = [
        {
            "time": 0.0,
            "x": 4.5,
            "y": 9.0,
            "players": {
                "team_a_1": {"x": 2.0, "y": 4.0, "team": "A"},
                "team_b_1": {"x": 7.0, "y": 14.0, "team": "B"},
            },
        },
        {
            "time": 1.0,
            "x": 5.0,
            "y": 12.0,
            "players": {
                "team_a_1": {"x": 2.5, "y": 5.0, "team": "A"},
                "team_b_1": {"x": 6.5, "y": 13.0, "team": "B"},
            },
        },
        {
            "time": 2.0,
            "x": 6.0,
            "y": 16.0,
            "players": {
                "team_a_1": {"x": 3.0, "y": 6.0, "team": "A"},
                "team_b_1": {"x": 6.0, "y": 12.0, "team": "B"},
            },
        },
    ]
    path = plot_ball_trajectory(
        trajectory, epoch=10, output_path=tmp_path / "trajectory_epoch_010.png"
    )
    assert path.exists() and path.stat().st_size > 1_000


@pytest.mark.parametrize(
    ("use_lstm", "use_self_play"),
    [(False, True), (True, False)],
)
def test_single_policy_backward_compatibility_modes(
    tmp_path: Path, use_lstm: bool, use_self_play: bool
) -> None:
    config = replace(
        recurrent_config(tmp_path / f"{use_lstm}_{use_self_play}"),
        use_lstm=use_lstm,
        use_self_play=use_self_play,
        trajectory_plot_initial=False,
        trajectory_plot_final=False,
    )
    result = SelfPlayTrainer(config).train()
    assert result["training_steps"] == config.rollout_size
    assert Path(result["final_model"]).exists()


def test_ten_epoch_recurrent_self_play_smoke(tmp_path: Path) -> None:
    trainer = SelfPlayTrainer(recurrent_config(tmp_path, epochs=10))
    result = trainer.train()
    output = Path(result["output_directory"])
    assert result["main_policy_reset"] is False
    assert result["training_steps"] == 160
    assert (output / "final_main.zip").exists()
    assert (output / "trajectories" / "trajectory_epoch_000.png").exists()
    assert (output / "trajectories" / "trajectory_epoch_010.png").exists()
    assert (output / "opponent_pool" / "snapshot_epoch_0000.zip").exists()
    assert (output / "opponent_pool" / "snapshot_epoch_0005.zip").exists()
    assert (output / "opponent_pool" / "snapshot_epoch_0010.zip").exists()
    assert trainer.model is not None
    assert trainer.model.policy.lstm_actor is not trainer.model.policy.lstm_critic
    assert trainer.epoch_metrics[-1]["actor_lstm_gradient_norm"] > 0.0
    assert trainer.epoch_metrics[-1]["critic_lstm_gradient_norm"] > 0.0
    assert trainer.episodes
    assert sum(record.successful_contacts for record in trainer.episodes) > 0
    assert (output / "self_play_evaluation.json").exists()
    assert (output / "self_play_evaluation.csv").exists()
    assert (output / "epoch_metrics.csv").exists()
