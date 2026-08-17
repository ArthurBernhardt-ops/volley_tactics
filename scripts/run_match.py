"""Run an interpretable seeded 3v3 policy matchup."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from volleyball_rl.match import TrajectoryLogger, make_policy, run_policy_match


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--team-a", choices=("random", "chaser", "tactical"), required=True
    )
    parser.add_argument(
        "--team-b", choices=("random", "chaser", "tactical"), required=True
    )
    parser.add_argument("--rallies", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--render", choices=("none", "human"), default="none")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON summary path")
    args = parser.parse_args()

    logger = TrajectoryLogger(args.log) if args.log is not None else None
    if args.render == "human":
        from volleyball_rl.rendering import PygameRenderer

        renderer = PygameRenderer()
    else:
        renderer = None
    try:
        result = run_policy_match(
            make_policy(args.team_a, args.seed + 10_000),
            make_policy(args.team_b, args.seed + 20_000),
            rallies=args.rallies,
            seed=args.seed,
            logger=logger,
            renderer=renderer,
        )
    finally:
        if logger is not None:
            logger.close()
    payload = json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n"
    print(payload, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)


if __name__ == "__main__":
    main()
