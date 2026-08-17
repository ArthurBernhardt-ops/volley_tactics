"""Run a seeded headless rollout of the deterministic 3v3 rally simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from volleyball_rl import params
from volleyball_rl.environment import (
    NO_BALL_ACTION,
    parallel_env,
)

SEED = 2026
ROLLOUT_STEPS = 100


def main() -> None:
    rng = np.random.default_rng(SEED)
    env = parallel_env(max_cycles=params.MAX_RALLY_STEPS)
    env.reset(seed=SEED)
    resets = 0
    completed_rallies = 0

    for _ in range(ROLLOUT_STEPS):
        if not env.agents:
            completed_rallies += 1
            resets += 1
            env.reset(seed=SEED + resets)
        actions: dict[str, dict[str, object]] = {
            agent: {
                "movement": rng.uniform(-1.0, 1.0, size=2).astype(np.float32),
                "ball_action": NO_BALL_ACTION,
                "target": np.array(
                    [params.COURT_WIDTH / 2.0, params.NET_Y], dtype=np.float32
                ),
            }
            for agent in env.agents
        }
        env.step(actions)

    completed_rallies += int(not env.rally_active)
    print(f"3v3 rollout succeeded: {ROLLOUT_STEPS} fixed steps")
    print(f"Completed rallies: {completed_rallies}")
    print(f"Episode resets: {resets}")
    print(f"Last termination reason: {env.termination_reason}")
    print("Final player positions:")
    for agent, player in env.players.items():
        print(f"  {agent}: ({player.position[0]:.3f}, {player.position[1]:.3f})")
    env.close()


if __name__ == "__main__":
    main()
