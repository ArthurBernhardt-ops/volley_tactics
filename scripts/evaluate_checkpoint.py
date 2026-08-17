"""Run fixed-swap paired and scripted-only evaluation for a PPO checkpoint pair."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from volleyball_rl.training.paired_curriculum import (  # noqa: E402
    evaluate_paired_models,
    evaluate_scripted_suite,
)


def _save_summary(path: Path, result: dict[str, object]) -> None:
    paired = result["paired"]
    assert isinstance(paired, dict)
    row: dict[str, object] = {
        "ppo_a_score_rate": paired["ppo_a_score_rate"],
        "ppo_b_score_rate": paired["ppo_b_score_rate"],
        "timeout_rate": paired["timeout_rate"],
        "mean_rally_seconds": paired["mean_rally_seconds"],
    }
    scripted = result["scripted"]
    assert isinstance(scripted, dict)
    for name, evaluation in scripted.items():
        assert isinstance(evaluation, dict)
        row[f"{name}_score_rate"] = evaluation["ppo_score_rate"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-a", type=Path, required=True)
    parser.add_argument("--ppo-b", type=Path, required=True)
    parser.add_argument("--rallies", type=int, default=128)
    parser.add_argument("--scripted-rallies", type=int, default=64)
    parser.add_argument("--seed", type=int, default=500_000)
    parser.add_argument("--start-position-jitter", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()

    model_a = PPO.load(args.ppo_a, device="cpu")
    model_b = PPO.load(args.ppo_b, device="cpu")
    result = {
        "ppo_a_checkpoint": str(args.ppo_a),
        "ppo_b_checkpoint": str(args.ppo_b),
        "paired": evaluate_paired_models(
            model_a,
            model_b,
            rallies=args.rallies,
            seed=args.seed,
            reset_position_jitter=args.start_position_jitter,
        ),
        "scripted": evaluate_scripted_suite(
            model_a,
            model_b,
            rallies=args.scripted_rallies,
            seed=args.seed + 100_000,
            reset_position_jitter=args.start_position_jitter,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    _save_summary(args.output.with_suffix(".csv"), result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
