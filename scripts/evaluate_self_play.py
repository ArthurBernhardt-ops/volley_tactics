"""Evaluate one recurrent main policy against an opponent checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from volleyball_rl.training.self_play_evaluation import (  # noqa: E402
    evaluate_self_play_models,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--rallies", type=int, default=64)
    parser.add_argument("--seed", type=int, default=500_000)
    parser.add_argument("--feed-forward", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    algorithm = PPO if args.feed_forward else RecurrentPPO
    learner = algorithm.load(args.main, device="cpu")
    opponent = algorithm.load(args.opponent, device="cpu")
    result = evaluate_self_play_models(
        learner,
        opponent,
        rallies=args.rallies,
        seed=args.seed,
    )
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
