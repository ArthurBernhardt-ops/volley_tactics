"""Command-line entry point for the deterministic volleyball cinema."""

from __future__ import annotations

import argparse
from pathlib import Path

from volleyball_rl.geometry import Team

from . import params
from .run_output import create_run_directory, save_run
from .simulation import VolleyballCinema


def positive_integer(value: str) -> int:
    selected = int(value)
    if selected <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=params.RANDOM_SEED, help="reproducible random seed"
    )
    parser.add_argument(
        "--headless", action="store_true", help="simulate without opening a window"
    )
    parser.add_argument(
        "--run_only_game",
        "--run-only-game",
        action="store_true",
        help="run to 21 without visualization and print only the final score",
    )
    parser.add_argument(
        "--analysis",
        action="store_true",
        help="analyze 50 non-visual games using consecutive seeds",
    )
    parser.add_argument(
        "--optim",
        action="store_true",
        help="optimize Team A's positions against fixed Team B positions",
    )
    parser.add_argument(
        "--epoch",
        type=positive_integer,
        help=f"optimization epochs (default: {params.OPTIM_DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--team-a",
        "--team_a",
        nargs=3,
        choices=("small", "normal", "tall"),
        metavar=("A1", "A2", "A3"),
        help="ordered reach profiles for Team A players 1, 2, and 3",
    )
    parser.add_argument(
        "--team-b",
        "--team_b",
        nargs=3,
        choices=("small", "normal", "tall"),
        metavar=("B1", "B2", "B3"),
        help="ordered reach profiles for Team B players 1, 2, and 3",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help=(
            "configure players and run a game or "
            f"{params.INTERACTIVE_BEST_OF_GAMES}-game series interactively"
        ),
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help=(
            "with --interactive, draw each player's one-second directional "
            "movement-plus-reach profile"
        ),
    )
    parser.add_argument(
        "--smartdefence",
        "--smart-defence",
        action="store_true",
        help=(
            "replace default-position recovery with ball-aware defensive "
            "coverage targets inside each player's 4 m home-radius"
        ),
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=18.0,
        help="headless or video duration in simulation seconds",
    )
    parser.add_argument(
        "--screenshot",
        nargs="?",
        const="final_frame.png",
        help="save the final frame inside the run folder (optional filename)",
    )
    parser.add_argument(
        "--video",
        nargs="?",
        const="animation.mp4",
        help="save a real-time MP4 inside the run folder (optional filename)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.optim:
        if (
            args.analysis
            or args.interactive
            or args.profile
            or args.run_only_game
            or args.headless
            or args.screenshot is not None
            or args.video is not None
            or args.smartdefence
        ):
            parser.error("--optim cannot be combined with another run mode")
        from .optimization import (
            create_optimization_directory,
            optimize_team_a_positions,
            save_optimization,
        )

        output_directory = create_optimization_directory(args.seed)
        selected_epochs = (
            params.OPTIM_DEFAULT_EPOCHS if args.epoch is None else args.epoch
        )

        def epoch_label(data: dict[str, object]) -> str:
            epoch = int(data["epoch"])
            return "baseline" if epoch == 0 else f"{epoch}/{data['total_epochs']}"

        print(
            f"optimization_start seed={args.seed} epochs={selected_epochs} "
            f"target_score={params.OPTIM_GAME_TARGET_SCORE}",
            flush=True,
        )

        def print_score_progress(status: dict[str, object]) -> None:
            score = status["score"]
            assert isinstance(score, dict)
            print(
                f"epoch={epoch_label(status)} step={status['step']} "
                f"evaluation={status['evaluation']} standing: "
                f"BLUE {score['A']} : {score['B']} RED",
                flush=True,
            )

        def print_progress(evaluation: dict[str, object]) -> None:
            score = evaluation["score"]
            assert isinstance(score, dict)
            print(
                f"epoch={epoch_label(evaluation)} step={evaluation['step']} "
                f"evaluation={evaluation['evaluation']} "
                f"BLUE {score['A']} : {score['B']} RED "
                f"difference={evaluation['score_difference']}",
                flush=True,
            )

        def print_epoch(epoch_result: dict[str, object]) -> None:
            plot = epoch_result["plot"]
            print(
                f"epoch={epoch_result['epoch']}/{selected_epochs} complete "
                f"difference={epoch_result['current_score_difference']} "
                f"best={epoch_result['best_score_difference']} "
                f"plot={output_directory / str(plot)}",
                flush=True,
            )

        report = optimize_team_a_positions(
            args.seed,
            epochs=selected_epochs,
            team_a_profiles=args.team_a,
            team_b_profiles=args.team_b,
            plot_directory=output_directory,
            progress=print_progress,
            score_progress=print_score_progress,
            epoch_progress=print_epoch,
        )
        path = save_optimization(report, root=output_directory)
        score = report["optimized_score"]
        assert isinstance(score, dict)
        print(
            f"optimized: BLUE {score['A']} : {score['B']} RED "
            f"difference={report['optimized_score_difference']}"
        )
        print(f"team_a_positions={report['optimized_team_a_positions']}")
        print(f"Saved optimization: {path}")
        return 0
    if args.epoch is not None or args.team_a is not None or args.team_b is not None:
        parser.error("--epoch, --team-a, and --team-b require --optim")
    if args.profile and not args.interactive:
        parser.error("--profile requires --interactive")
    if args.interactive:
        if (
            args.analysis
            or args.run_only_game
            or args.headless
            or args.screenshot is not None
            or args.video is not None
        ):
            parser.error("--interactive cannot be combined with another run mode")
        from .interactive import run_interactive

        run_interactive(
            show_total_profile=args.profile,
            smart_defence=args.smartdefence,
        )
        return 0
    if args.analysis:
        if args.run_only_game or args.screenshot is not None or args.video is not None:
            parser.error(
                "--analysis cannot be combined with --run_only_game, --screenshot, "
                "or --video"
            )
        from .analysis import analyze_games, save_analysis

        report = analyze_games(args.seed, smart_defence=args.smartdefence)
        path = save_analysis(report)
        opening = report["opening_courts"]
        winners = report["winners"]
        failures = report["failed_contacts"]
        coverage = report["area_coverage"]
        coverage_by_team = coverage["by_team"]
        print(
            f"games={report['game_count']} seeds={report['seed_start']}-"
            f"{report['seed_end']}"
        )
        print(f"opening_courts: BLUE={opening['A']} RED={opening['B']}")
        print(f"winners: BLUE={winners['A']} RED={winners['B']}")
        print(
            f"opening_team: wins={report['opening_team_wins']} "
            f"losses={report['opening_team_losses']} "
            f"correlation={report['opening_winner_correlation']}"
        )
        print(
            f"failed_contacts: receiver={failures['receiver']} "
            f"setter={failures['setter']} attacker={failures['attacker']}"
        )
        for profile, metrics in report["contact_metrics_by_reach_profile"].items():
            print(
                f"reach_profile_{profile}: attempts={metrics['attempts']} "
                f"failures={metrics['failures']} "
                f"failure_rate={metrics['failure_rate']}"
            )
        print(
            "area_coverage: "
            f"BLUE={coverage_by_team['A']['average_covered_area_m2']:.3f}m2 "
            f"({coverage_by_team['A']['average_coverage_fraction']:.1%}) "
            f"RED={coverage_by_team['B']['average_covered_area_m2']:.3f}m2 "
            f"({coverage_by_team['B']['average_coverage_fraction']:.1%})"
        )
        print(
            "coverage_and_winner: "
            f"wins={coverage['higher_coverage_team_wins']} "
            f"losses={coverage['higher_coverage_team_losses']} "
            f"ties={coverage['coverage_ties']} "
            f"win_rate={coverage['higher_coverage_team_win_rate']} "
            "correlation="
            f"{coverage['coverage_advantage_winner_correlation']}"
        )
        print(f"attack_out_points={report['attack_out_points']}")
        print(f"Saved analysis: {path}")
        return 0
    if args.run_only_game:
        if args.screenshot is not None or args.video is not None:
            parser.error(
                "--run_only_game cannot be combined with --screenshot or --video"
            )
        simulation = VolleyballCinema(
            seed=args.seed,
            record_trajectories=False,
            smart_defence=args.smartdefence,
        )
        simulation.run_game(target_score=params.GAME_TARGET_SCORE)
        score = simulation.rally.score
        print(f"BLUE {score[Team.A]} : {score[Team.B]} RED")
        return 0
    screenshot_name: Path | None = None
    video_name: Path | None = None
    for argument_name, value in (
        ("screenshot", args.screenshot),
        ("video", args.video),
    ):
        if value:
            filename = Path(value)
            if filename.name != value:
                raise ValueError(f"--{argument_name} accepts a filename, not a path")
            if argument_name == "screenshot":
                screenshot_name = filename
            else:
                video_name = filename
    simulation = VolleyballCinema(
        seed=args.seed,
        smart_defence=args.smartdefence,
    )
    run_directory = create_run_directory(args.seed)
    if args.headless or screenshot_name is not None or video_name is not None:
        renderer = None
        if video_name is not None:
            from .visualization import CinemaRenderer

            renderer = CinemaRenderer(simulation)
            video_path = renderer.save_video(run_directory / video_name, args.seconds)
            print(f"Saved volleyball cinema video: {video_path}")
        else:
            simulation.run_for(args.seconds)
        if screenshot_name is not None:
            from .visualization import CinemaRenderer

            renderer = CinemaRenderer(simulation) if renderer is None else renderer
            path = renderer.save_frame(run_directory / screenshot_name)
            print(f"Saved volleyball cinema frame: {path}")
        if renderer is not None:
            renderer.close()
        save_run(simulation, run_directory)
        rally = simulation.rally
        print(
            f"seed={args.seed} time={simulation.time:.2f}s "
            f"attacks={rally.completed_attacks} receives={rally.successful_receives} "
            f"score=BLUE {rally.score[Team.A]} : {rally.score[Team.B]} RED "
            f"phase={rally.phase.value}"
        )
        print(f"Saved run: {run_directory}")
        return 0

    from .visualization import CinemaRenderer

    CinemaRenderer(simulation).show()
    save_run(simulation, run_directory)
    print(f"Saved run: {run_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
