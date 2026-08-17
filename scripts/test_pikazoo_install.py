"""Headless installation and PettingZoo Parallel API smoke test for pika-zoo."""

from __future__ import annotations

import os

# Keep pygame from trying to connect to a graphical display on headless Linux.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from pettingzoo.test import parallel_api_test
from pikazoo import pikazoo_v0

SEED = 2026
ROLLOUT_STEPS = 100
API_TEST_CYCLES = 100


def run_random_rollout() -> None:
    """Run seeded random actions after requesting a fixed reset seed."""
    env = pikazoo_v0.env(render_mode=None)
    resets = 0

    try:
        observations, _ = env.reset(seed=SEED)
        agents = list(env.agents)

        print(f"Agents: {agents}")
        print("Action spaces:")
        for index, agent in enumerate(agents):
            env.action_space(agent).seed(SEED + index)
            print(f"  {agent}: {env.action_space(agent)}")

        print("Observation shapes:")
        for agent in agents:
            print(f"  {agent}: {observations[agent].shape}")

        for _ in range(ROLLOUT_STEPS):
            if not env.agents:
                resets += 1
                observations, _ = env.reset(seed=SEED + resets)
                for index, agent in enumerate(env.agents):
                    env.action_space(agent).seed(SEED + resets + index)

            actions = {agent: env.action_space(agent).sample() for agent in env.agents}
            observations, _, _, _, _ = env.step(actions)

        print(
            f"Random rollout succeeded: {ROLLOUT_STEPS} steps ({resets} episode resets)"
        )
    finally:
        env.close()


def run_parallel_api_validation() -> None:
    """Run PettingZoo's standard Parallel API validator as a smoke test."""
    env = pikazoo_v0.env(render_mode=None)
    try:
        parallel_api_test(env, num_cycles=API_TEST_CYCLES)
        print(f"Parallel API test succeeded: {API_TEST_CYCLES} cycles")
    finally:
        env.close()


if __name__ == "__main__":
    run_random_rollout()
    run_parallel_api_validation()
