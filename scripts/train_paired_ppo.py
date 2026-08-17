"""Train two current Stable-Baselines3 PPO policies only against each other."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from volleyball_rl.training import PairedCurriculumTrainer, TrainingConfig  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[defaults.seed])
    parser.add_argument("--output-root", type=Path, default=defaults.output_root)
    parser.add_argument("--total-timesteps", type=int, default=defaults.total_timesteps)
    parser.add_argument(
        "--block-steps", type=int, default=defaults.alternating_block_steps
    )
    parser.add_argument("--n-envs", type=int, default=defaults.n_envs)
    parser.add_argument("--n-steps", type=int, default=defaults.n_steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--n-epochs", type=int, default=defaults.n_epochs)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--gae-lambda", type=float, default=defaults.gae_lambda)
    parser.add_argument("--clip-range", type=float, default=defaults.clip_range)
    parser.add_argument("--ent-coef", type=float, default=defaults.ent_coef)
    parser.add_argument("--vf-coef", type=float, default=defaults.vf_coef)
    parser.add_argument("--max-grad-norm", type=float, default=defaults.max_grad_norm)
    parser.add_argument(
        "--network-arch", type=int, nargs="+", default=list(defaults.network_arch)
    )
    parser.add_argument(
        "--evaluation-rallies", type=int, default=defaults.evaluation_rallies
    )
    parser.add_argument(
        "--scripted-evaluation-rallies",
        type=int,
        default=defaults.scripted_evaluation_rallies,
    )
    parser.add_argument(
        "--checkpoint-every-rounds",
        type=int,
        default=defaults.checkpoint_every_rounds,
    )
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument(
        "--start-position-jitter", type=float, default=defaults.start_position_jitter
    )
    parser.add_argument(
        "--continuation-rounds",
        type=int,
        help="Balanced A/B rounds to add; requires --resume-pair for continuation",
    )
    parser.add_argument(
        "--resume-pair",
        type=Path,
        help="Balanced checkpoint directory containing ppo_a.zip and ppo_b.zip",
    )
    parser.add_argument(
        "--reference-pair",
        type=Path,
        action="append",
        default=[],
        help="Additional older balanced pair used for evaluation only",
    )
    parser.add_argument(
        "--earlier-reference-limit",
        type=int,
        default=defaults.earlier_reference_limit,
    )
    parser.add_argument(
        "--collapse-score-rate", type=float, default=defaults.collapse_score_rate
    )
    parser.add_argument(
        "--collapse-evaluations", type=int, default=defaults.collapse_evaluations
    )
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if (args.resume_pair is None) != (args.continuation_rounds is None):
        parser.error(
            "--resume-pair and --continuation-rounds must be provided together"
        )
    total_timesteps = (
        args.total_timesteps
        if args.continuation_rounds is None
        else 2 * args.continuation_rounds * args.block_steps
    )
    base = TrainingConfig(
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        n_envs=args.n_envs,
        total_timesteps=total_timesteps,
        alternating_block_steps=args.block_steps,
        network_arch=tuple(args.network_arch),
        evaluation_rallies=args.evaluation_rallies,
        scripted_evaluation_rallies=args.scripted_evaluation_rallies,
        checkpoint_every_rounds=args.checkpoint_every_rounds,
        output_root=args.output_root,
        device=args.device,
        start_position_jitter=args.start_position_jitter,
        continuation_rounds=args.continuation_rounds,
        resume_pair=args.resume_pair,
        reference_pairs=tuple(args.reference_pair),
        earlier_reference_limit=args.earlier_reference_limit,
        collapse_score_rate=args.collapse_score_rate,
        collapse_evaluations=args.collapse_evaluations,
        use_self_play=False,
        legacy_paired_mode=True,
    )
    results = []
    for seed in args.seeds:
        config = replace(base, seed=seed)
        print(
            f"Starting seed {seed}: {config.timesteps_per_policy} timesteps/policy, "
            f"{config.paired_rounds} paired rounds",
            flush=True,
        )
        results.append(PairedCurriculumTrainer(config).train())
        print(json.dumps(results[-1], indent=2, sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
