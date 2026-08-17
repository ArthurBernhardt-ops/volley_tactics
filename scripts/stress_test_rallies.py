"""Run many short deterministic headless rallies and report simulator health."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from volleyball_rl import params
from volleyball_rl.environment import (
    NO_BALL_ACTION,
    Volleyball3v3Env,
    parallel_env,
)
from volleyball_rl.geometry import Team


def make_actions(env: Volleyball3v3Env) -> dict[str, dict[str, object]]:
    actions = {
        agent: {
            "movement": np.zeros(2, dtype=np.float32),
            "ball_action": NO_BALL_ACTION,
            "target": np.array(
                [params.COURT_WIDTH / 2.0, params.NET_Y], dtype=np.float32
            ),
        }
        for agent in env.agents
    }
    return actions


def invalid_state_count(env: Volleyball3v3Env) -> int:
    invalid = 0
    if not 0 <= env.contacts_used <= 3:
        invalid += 1
    for player in env.players.values():
        if (
            not np.isfinite(player.position).all()
            or not np.isfinite(player.velocity).all()
        ):
            invalid += 1
            continue
        if not 0.0 <= player.position[0] <= params.COURT_WIDTH:
            invalid += 1
        if player.team is Team.A and not 0.0 <= player.position[1] <= params.NET_Y:
            invalid += 1
        if (
            player.team is Team.B
            and not params.NET_Y <= player.position[1] <= params.COURT_LENGTH
        ):
            invalid += 1
    if (
        not np.isfinite(env.ball.position).all()
        or not np.isfinite(env.ball.velocity).all()
    ):
        invalid += 1
    if env.ball.flight_time_remaining < -1e-12:
        invalid += 1
    return invalid


def run_stress_test(rallies: int, seed: int) -> dict[str, object]:
    if rallies < 10_000:
        raise ValueError("The stress test requires at least 10,000 rallies")
    env = parallel_env(max_cycles=params.MAX_RALLY_STEPS, reset_position_jitter=0.0)
    termination_counts: Counter[str] = Counter()
    completed = 0
    nan_count = 0
    invalid_count = 0
    total_steps = 0
    start = perf_counter()

    for rally_index in range(rallies):
        receiving_team = Team.A if rally_index % 2 == 0 else Team.B
        env.reset(
            seed=seed + rally_index,
            options={"initial_receiving_team": receiving_team.value},
        )
        rally_steps = 0
        while env.agents and rally_steps < params.MAX_RALLY_STEPS:
            env.step(make_actions(env))
            rally_steps += 1
            invalid_count += invalid_state_count(env)
            nan_count += int(
                not np.isfinite(env.ball.position).all()
                or not np.isfinite(env.ball.velocity).all()
            )
        total_steps += rally_steps
        if not env.rally_active and env.termination_reason is not None:
            completed += 1
            termination_counts[env.termination_reason] += 1
        else:
            invalid_count += 1

    runtime = perf_counter() - start
    env.close()
    return {
        "requested_rallies": rallies,
        "completed_rallies": completed,
        "termination_counts": dict(sorted(termination_counts.items())),
        "nan_count": nan_count,
        "invalid_state_count": invalid_count,
        "mean_steps_per_rally": total_steps / rallies,
        "runtime_seconds": runtime,
        "rallies_per_second": rallies / runtime,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rallies", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    result = run_stress_test(args.rallies, args.seed)
    print(
        f"Completed rallies: {result['completed_rallies']}/"
        f"{result['requested_rallies']}"
    )
    print(f"Termination counts: {result['termination_counts']}")
    print(f"NaN count: {result['nan_count']}")
    print(f"Invalid-state count: {result['invalid_state_count']}")
    print(f"Mean steps/rally: {result['mean_steps_per_rally']:.3f}")
    print(f"Runtime: {result['runtime_seconds']:.3f} s")
    print(f"Throughput: {result['rallies_per_second']:.1f} rallies/s")


if __name__ == "__main__":
    main()
