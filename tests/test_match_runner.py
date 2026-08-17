from __future__ import annotations

import json

import pytest

from volleyball_rl.match import (
    TrajectoryLogger,
    make_policy,
    run_policy_match,
    wilson_interval,
)


def test_match_runner_is_reproducible() -> None:
    def run() -> dict[str, object]:
        return run_policy_match(
            make_policy("random", 101),
            make_policy("random", 202),
            rallies=8,
            seed=303,
        ).as_dict()

    assert run() == run()


def test_trajectory_logger_contains_step_and_rally_records(tmp_path) -> None:
    path = tmp_path / "trajectory.jsonl"
    logger = TrajectoryLogger(path)
    try:
        summary = run_policy_match(
            make_policy("tactical"),
            make_policy("chaser"),
            rallies=2,
            seed=404,
            logger=logger,
        )
    finally:
        logger.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    steps = [record for record in records if record["record_type"] == "step"]
    rallies = [record for record in records if record["record_type"] == "rally"]
    assert summary.rallies == 2
    assert len(rallies) == 2
    assert steps
    assert {"ball", "possession", "contact_number", "players"} <= steps[0].keys()
    assert len(steps[0]["players"]) == 6
    assert {"winner", "termination_reason", "contact_counts", "duration"} <= rallies[
        0
    ].keys()


def test_match_statistics_include_contact_usage_and_confidence_interval() -> None:
    result = run_policy_match(
        make_policy("tactical"),
        make_policy("random", 505),
        rallies=5,
        seed=606,
    ).as_dict()
    assert result["rallies"] == 5
    assert set(result["contact_usage"]) == {"1", "2", "3"}
    assert set(result["win_rate_95ci"]) == {"A", "B"}
    assert sum(result["wins"].values()) == 5


def test_wilson_interval_is_bounded() -> None:
    low, high = wilson_interval(60, 100)
    assert 0.0 < low < 0.6 < high < 1.0


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown policy"):
        make_policy("ppo")
