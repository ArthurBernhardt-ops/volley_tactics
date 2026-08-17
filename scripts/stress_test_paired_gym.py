"""Run at least 100,000 random paired PPO-interface decisions headlessly."""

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

from volleyball_rl.gym_env import make_random_diagnostic_vector_env
from volleyball_rl.paired_match import ACTION_DIM, OBSERVATION_DIM


def run_stress_test(decisions: int, n_envs: int, seed: int) -> dict[str, object]:
    if decisions < 100_000:
        raise ValueError(
            "The paired-interface stress test requires >=100,000 decisions"
        )
    if n_envs <= 0:
        raise ValueError("n_envs must be positive")
    vector_env = make_random_diagnostic_vector_env(n_envs=n_envs, seed=seed)
    rng = np.random.default_rng(seed + 1_000_000)
    observations = vector_env.reset()
    completed = 0
    nan_count = 0
    invalid_state_count = 0
    total_substeps = 0
    termination_counts: Counter[str] = Counter()
    processed = 0
    started = perf_counter()

    while processed < decisions:
        actions = rng.uniform(-1.0, 1.0, size=(n_envs, ACTION_DIM)).astype(np.float32)
        observations, rewards, dones, infos = vector_env.step(actions)
        batch = min(n_envs, decisions - processed)
        processed += batch
        nan_count += int(not np.isfinite(observations[:batch]).all())
        nan_count += int(not np.isfinite(rewards[:batch]).all())
        invalid_state_count += int(observations.shape != (n_envs, OBSERVATION_DIM))
        invalid_state_count += int(
            np.any(observations[:batch] < -1.000001)
            or np.any(observations[:batch] > 1.000001)
        )
        for index in range(batch):
            total_substeps += int(infos[index].get("physics_substeps", 0))
            if dones[index]:
                completed += 1
                reason = str(infos[index].get("termination_reason", "unknown"))
                termination_counts[reason] += 1

    runtime = perf_counter() - started
    vector_env.close()
    return {
        "paired_decisions": processed,
        "vector_envs": n_envs,
        "completed_rallies": completed,
        "termination_counts": dict(sorted(termination_counts.items())),
        "nan_count": nan_count,
        "invalid_state_count": invalid_state_count,
        "mean_physics_substeps_per_decision": total_substeps / processed,
        "runtime_seconds": runtime,
        "paired_decisions_per_second": processed / runtime,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    result = run_stress_test(args.decisions, args.n_envs, args.seed)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
