"""Evaluate all Prompt-4 baseline matchups with physical-side swaps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from volleyball_rl.match import make_policy, run_policy_match

MATCHUPS = (
    ("tactical", "random"),
    ("tactical", "chaser"),
    ("chaser", "random"),
    ("tactical", "tactical"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rallies-per-side", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=41_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rallies_per_side < 2_000:
        raise ValueError("Baseline validation requires at least 2,000 rallies per side")

    results: dict[str, object] = {}
    run_index = 0
    for first, second in MATCHUPS:
        for team_a_name, team_b_name in ((first, second), (second, first)):
            run_seed = args.seed + run_index * 100_000
            summary = run_policy_match(
                make_policy(team_a_name, run_seed + 10_000),
                make_policy(team_b_name, run_seed + 20_000),
                rallies=args.rallies_per_side,
                seed=run_seed,
            )
            key = f"{team_a_name}_A_vs_{team_b_name}_B"
            if key in results:
                key = f"{key}_repeat_{run_index}"
            results[key] = summary.as_dict()
            print(f"{key}: {json.dumps(results[key], sort_keys=True)}", flush=True)
            run_index += 1

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
