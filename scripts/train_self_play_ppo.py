"""Train one main PPO-LSTM against frozen current/historical policy copies."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from volleyball_rl.training import SelfPlayTrainer, TrainingConfig  # noqa: E402


def main() -> None:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="volleyball_self_play")
    parser.add_argument("--output-root", type=Path, default=Path("training_runs"))
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--total-timesteps", type=int, default=defaults.total_timesteps)
    parser.add_argument("--n-envs", type=int, default=defaults.n_envs)
    parser.add_argument("--n-steps", type=int, default=defaults.n_steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--ppo-epochs", type=int, default=defaults.n_epochs)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--lstm-hidden-size", type=int, default=defaults.lstm_hidden_size)
    parser.add_argument("--lstm-layers", type=int, default=defaults.lstm_num_layers)
    parser.add_argument("--history-seconds", type=float, default=defaults.history_seconds)
    parser.add_argument("--bptt-seconds", type=float, default=defaults.bptt_seconds)
    parser.add_argument(
        "--snapshot-interval", type=int, default=defaults.opponent_snapshot_interval
    )
    parser.add_argument(
        "--max-opponents", type=int, default=defaults.max_opponent_snapshots
    )
    parser.add_argument(
        "--evaluation-interval", type=int, default=defaults.self_play_eval_interval
    )
    parser.add_argument(
        "--trajectory-interval", type=int, default=defaults.trajectory_plot_interval
    )
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--no-lstm", action="store_true")
    parser.add_argument("--no-self-play", action="store_true")
    parser.add_argument("--fixed-learner-side", action="store_true")
    args = parser.parse_args()

    total_timesteps = args.total_timesteps
    if args.epochs is not None:
        if args.epochs <= 0:
            parser.error("--epochs must be positive")
        total_timesteps = args.epochs * args.n_steps * args.n_envs
    config = replace(
        defaults,
        output_root=args.output_root / args.run_name,
        seed=args.seed,
        total_timesteps=total_timesteps,
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.ppo_epochs,
        learning_rate=args.learning_rate,
        use_lstm=not args.no_lstm,
        use_self_play=not args.no_self_play,
        lstm_hidden_size=args.lstm_hidden_size,
        lstm_num_layers=args.lstm_layers,
        history_seconds=args.history_seconds,
        bptt_seconds=args.bptt_seconds,
        opponent_snapshot_interval=args.snapshot_interval,
        max_opponent_snapshots=args.max_opponents,
        self_play_eval_interval=args.evaluation_interval,
        trajectory_plot_interval=args.trajectory_interval,
        randomize_learner_side=not args.fixed_learner_side,
        device=args.device,
    )
    print(
        f"Training one main {'PPO-LSTM' if config.use_lstm else 'PPO'} for "
        f"{config.training_epochs} epochs ({config.total_timesteps} steps)",
        flush=True,
    )
    result = SelfPlayTrainer(config).train()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
