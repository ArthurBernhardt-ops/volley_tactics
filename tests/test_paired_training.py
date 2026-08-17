"""Small validation gates for the paired PPO curriculum."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from volleyball_rl.geometry import Team
from volleyball_rl.paired_match import OBSERVATION_INDEX_MAP
from volleyball_rl.policies import FormationContext
from volleyball_rl.training.config import TrainingConfig
from volleyball_rl.training.diagnostics import (
    detect_exploits,
    robust_pair_score,
    robustness_components,
)
from volleyball_rl.training.paired_curriculum import PairedCurriculumTrainer
from volleyball_rl.training.ppo_team_adapter import _setup_observation


def tiny_config(output: Path) -> TrainingConfig:
    return TrainingConfig(
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        n_envs=1,
        total_timesteps=16,
        alternating_block_steps=8,
        network_arch=(16,),
        evaluation_rallies=4,
        scripted_evaluation_rallies=4,
        output_root=output,
        device="cpu",
        use_self_play=False,
        legacy_paired_mode=True,
    )


def test_config_round_trip_and_alignment(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    path = config.save(tmp_path / "config.json")
    restored = TrainingConfig.from_json(path)
    assert restored == config
    assert restored.timesteps_per_policy == 8
    assert restored.paired_rounds == 1

    with pytest.raises(ValueError, match="divisible by n_steps"):
        TrainingConfig(
            n_steps=8,
            n_envs=1,
            batch_size=8,
            alternating_block_steps=9,
            total_timesteps=18,
            use_self_play=False,
            legacy_paired_mode=True,
        )


def test_model_initializer_matches_vector_count(tmp_path: Path) -> None:
    config = TrainingConfig(
        n_steps=4,
        n_envs=2,
        batch_size=8,
        n_epochs=1,
        alternating_block_steps=8,
        total_timesteps=16,
        network_arch=(16,),
        evaluation_rallies=4,
        scripted_evaluation_rallies=4,
        output_root=tmp_path,
        device="cpu",
        use_self_play=False,
        legacy_paired_mode=True,
    )
    trainer = PairedCurriculumTrainer(config)
    model = trainer._new_model("ppo_a", 101)
    assert model.n_envs == 2
    assert model.env is not None
    model.env.close()


def test_scripted_adapter_setup_has_no_server_ball_position() -> None:
    opponent = (
        np.array([-2.0, 3.0]),
        np.array([1.5, 8.0]),
        np.array([3.0, 4.0]),
    )
    observation = _setup_observation(
        FormationContext(
            team=Team.B,
            serving=False,
            initial_receiving=True,
            opponent_formation=opponent,
            opponent_server_index=1,
        ),
    )
    ball_start, ball_stop, _ = OBSERVATION_INDEX_MAP["ball_position"]
    prediction_start, prediction_stop, _ = OBSERVATION_INDEX_MAP[
        "predicted_ball_position"
    ]
    expected = np.zeros(2, dtype=np.float32)
    assert observation[ball_start:ball_stop] == pytest.approx(expected)
    assert observation[prediction_start:prediction_stop] == pytest.approx(expected)


def test_training_blocks_use_only_current_frozen_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = PairedCurriculumTrainer(tiny_config(tmp_path))

    def quick_evaluation(paired_round: int) -> dict[str, object]:
        return {
            "paired_round": paired_round,
            "ppo_a_timesteps": 8,
            "ppo_b_timesteps": 8,
            "paired": {
                "ppo_a_score_rate": 0.5,
                "ppo_b_score_rate": 0.5,
                "timeout_rate": 0.0,
                "mean_rally_seconds": 0.5,
                "physical_side_and_initial_receive_splits": {},
            },
            "scripted": {},
            "earlier_checkpoint_evaluation": {},
            "training_reward_summary": trainer.metrics.round_summary(paired_round),
            "robustness_components": {},
            "exploit_diagnostics": [],
            "selection_score": 1.0,
            "selection_rule": "test",
        }

    monkeypatch.setattr(trainer, "_evaluate", quick_evaluation)
    monkeypatch.setattr(trainer, "_save_progress", lambda: None)
    result = trainer.train()

    assert result["ppo_a_timesteps"] == result["ppo_b_timesteps"] == 8
    assert [block["active_identity"] for block in trainer.training_blocks] == [
        "ppo_a",
        "ppo_b",
    ]
    assert all(
        block["opponent_source"] == "current_paired_ppo"
        for block in trainer.training_blocks
    )
    assert all(
        block["opponent_timesteps_before"] == block["opponent_timesteps_after"]
        for block in trainer.training_blocks
    )
    checkpoint = tmp_path / "seed_000" / "checkpoints" / "round_0001"
    manifest = json.loads((checkpoint / "pair_manifest.json").read_text())
    assert manifest["balanced"] is True
    assert manifest["models"]["ppo_a"]["reward_components"]
    assert manifest["models"]["ppo_b"]["reward_components"]
    assert (checkpoint / "ppo_a.zip").exists()
    assert (checkpoint / "ppo_b.zip").exists()
    assert (tmp_path / "seed_000" / "final_pair_manifest.json").exists()

    continuation = PairedCurriculumTrainer(
        replace(
            tiny_config(tmp_path / "continued"),
            resume_pair=checkpoint,
            continuation_rounds=1,
        )
    )

    def continued_evaluation(paired_round: int) -> dict[str, object]:
        assert paired_round == 2
        return {
            **quick_evaluation(paired_round),
            "paired_round": paired_round,
            "ppo_a_timesteps": 16,
            "ppo_b_timesteps": 16,
            "training_reward_summary": continuation.metrics.round_summary(paired_round),
        }

    monkeypatch.setattr(continuation, "_evaluate", continued_evaluation)
    monkeypatch.setattr(continuation, "_save_progress", lambda: None)
    continued_result = continuation.train()
    assert continued_result["start_round"] == 1
    assert continued_result["ppo_a_timesteps"] == 16
    assert continued_result["ppo_b_timesteps"] == 16
    assert all(
        block["opponent_source"] == "current_paired_ppo"
        for block in continuation.training_blocks
    )
    assert (
        tmp_path
        / "continued"
        / "seed_000"
        / "checkpoints"
        / "round_0002"
        / "pair_manifest.json"
    ).exists()


def test_robust_pair_diagnostics_penalize_initial_ball_loop() -> None:
    splits = {}
    for identity in ("ppo_a", "ppo_b"):
        for side in ("A", "B"):
            splits[f"{identity}|side_{side}|initially_receiving_0"] = {
                "rallies": 2,
                "score_rate": 1.0,
            }
            splits[f"{identity}|side_{side}|initially_receiving_1"] = {
                "rallies": 2,
                "score_rate": 0.0,
            }
    paired = {
        "rallies": 16,
        "ppo_a_score_rate": 0.5,
        "ppo_b_score_rate": 0.5,
        "timeout_rate": 0.0,
        "termination_reasons": {"ball_landed_in": 16},
        "physical_side_and_initial_receive_splits": splits,
        "mean_successful_contacts": {"ppo_a": 0.0, "ppo_b": 0.0},
        "diagnostic_counts": {
            "clustered_formation_rate": 0.0,
            "setup_boundary_value_rate": 0.0,
            "target_events": 16,
            "target_clipping_rate": 0.0,
        },
    }
    scripted = {
        f"{identity}_vs_{baseline}": {"ppo_score_rate": 0.0}
        for identity in ("ppo_a", "ppo_b")
        for baseline in ("random", "chaser", "tactical")
    }
    components = robustness_components(paired, scripted, {})
    flags = detect_exploits(paired, {})
    assert components["initial_receive_asymmetry"] == pytest.approx(1.0)
    assert robust_pair_score(components) < 0.7
    assert {flag["name"] for flag in flags} >= {
        "degenerate_initial_ball_loop",
        "repetitive_rule_outcome",
    }


def test_repeated_score_collapse_pauses_without_changing_opponent(
    tmp_path: Path,
) -> None:
    trainer = PairedCurriculumTrainer(
        replace(
            tiny_config(tmp_path),
            collapse_score_rate=0.1,
            collapse_evaluations=2,
        )
    )
    trainer.update_counts = {"ppo_a": 32, "ppo_b": 32}
    trainer.evaluations = [
        {
            "paired": {"ppo_a_score_rate": 0.05, "ppo_b_score_rate": 0.95},
            "exploit_diagnostics": [],
        },
        {
            "paired": {"ppo_a_score_rate": 0.0, "ppo_b_score_rate": 1.0},
            "exploit_diagnostics": [{"name": "clipping_exploit"}],
        },
    ]
    diagnosis = trainer._collapse_check()
    assert diagnosis is not None
    assert diagnosis["collapsed_policies"] == ["ppo_a"]
    assert diagnosis["timesteps_balanced"] is True
    assert diagnosis["training_opponent_changed"] is False
