"""Bounded least-squares optimization of Team A's default formation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volleyball_rl.geometry import Team

from . import params
from .coverage import CoverageTracker
from .models import ReachProfile, reach_bounds
from .run_output import output_root
from .simulation import VolleyballCinema


Evaluation = dict[str, Any]
ProgressCallback = Callable[[Evaluation], None]
ScoreProgressCallback = Callable[[dict[str, Any]], None]
EpochCallback = Callable[[dict[str, Any]], None]
PROFILE_ALIASES = {
    "small": ReachProfile.SMALL,
    "normal": ReachProfile.NORMAL,
    "tall": ReachProfile.LONG,
    "large": ReachProfile.LONG,
    "long": ReachProfile.LONG,
}
PROFILE_DISPLAY = {
    ReachProfile.SMALL: "small",
    ReachProfile.NORMAL: "normal",
    ReachProfile.LONG: "tall",
}


@dataclass
class OptimizationHeatmaps:
    """Streaming position samples and scoring impacts for one evaluated game."""

    x_edges: NDArray[np.float64]
    y_edges: NDArray[np.float64]
    position_histograms: dict[str, NDArray[np.int64]]
    scoring_impact_histogram: NDArray[np.int64]
    coverage: CoverageTracker

    @classmethod
    def empty(cls) -> OptimizationHeatmaps:
        margin = max(params.VIEW_MARGIN, params.ATTACK_TARGET_JITTER)
        x_edges = np.linspace(-margin, params.COURT_WIDTH + margin, 52)
        y_edges = np.linspace(-margin, params.COURT_LENGTH + margin, 97)
        shape = (len(y_edges) - 1, len(x_edges) - 1)
        return cls(
            x_edges=x_edges,
            y_edges=y_edges,
            position_histograms={
                f"{team.value}{index + 1}": np.zeros(shape, dtype=np.int64)
                for team in Team
                for index in range(3)
            },
            scoring_impact_histogram=np.zeros(shape, dtype=np.int64),
            coverage=CoverageTracker(),
        )

    def _add(self, histogram: NDArray[np.int64], position: ArrayLike) -> None:
        x, y = np.asarray(position, dtype=np.float64)[:2]
        if not np.isfinite((x, y)).all():
            return
        x_index = int(np.searchsorted(self.x_edges, x, side="right") - 1)
        y_index = int(np.searchsorted(self.y_edges, y, side="right") - 1)
        if x == self.x_edges[-1]:
            x_index -= 1
        if y == self.y_edges[-1]:
            y_index -= 1
        if 0 <= x_index < histogram.shape[1] and 0 <= y_index < histogram.shape[0]:
            histogram[y_index, x_index] += 1

    def sample_players(self, simulation: VolleyballCinema) -> None:
        self.coverage.observe(simulation.players)
        for players in simulation.players.values():
            for player in players:
                self._add(self.position_histograms[player.player_id], player.position)

    def add_scoring_impacts(self, events: list[dict[str, object]]) -> None:
        for event in events:
            if event.get("event") == "point" and "impact" in event:
                self._add(self.scoring_impact_histogram, event["impact"])


def normalize_profiles(
    profiles: Sequence[ReachProfile | str] | None,
    *,
    defaults: Sequence[ReachProfile | str],
) -> tuple[ReachProfile, ReachProfile, ReachProfile]:
    """Normalize three ordered profile names, accepting ``tall`` for long reach."""
    selected = defaults if profiles is None else profiles
    if len(selected) != 3:
        raise ValueError("Each team requires exactly three reach profiles")
    normalized: list[ReachProfile] = []
    for profile in selected:
        if isinstance(profile, ReachProfile):
            normalized.append(profile)
            continue
        try:
            normalized.append(PROFILE_ALIASES[str(profile).lower()])
        except KeyError as error:
            raise ValueError("Reach profiles must be small, normal, or tall") from error
    return normalized[0], normalized[1], normalized[2]


def position_bounds() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return bounds for ``(x1, y1, x2, y2, x3, y3)`` on Team A's half."""
    margin = params.PLAYER_BOUNDARY_MARGIN
    lower = np.tile((margin, margin), 3).astype(np.float64)
    upper = np.tile((params.COURT_WIDTH - margin, params.NET_Y - margin), 3).astype(
        np.float64
    )
    return lower, upper


def _position_vector(positions: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(positions, dtype=np.float64)
    if values.shape == (3, 2):
        values = values.reshape(6)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("Team A positions must contain three finite (x, y) pairs")
    lower, upper = position_bounds()
    if np.any(values < lower) or np.any(values > upper):
        raise ValueError("Team A positions must stay inside Team A's court half")
    return values


def evaluate_position_game(
    team_a_positions: ArrayLike,
    seed: int,
    *,
    target_score: int = params.OPTIM_GAME_TARGET_SCORE,
    team_a_profiles: Sequence[ReachProfile | str] | None = None,
    team_b_profiles: Sequence[ReachProfile | str] | None = None,
    collect_heatmaps: bool = False,
    score_progress: Callable[[dict[Team, int]], None] | None = None,
) -> Evaluation:
    """Run one deterministic game and return its score-difference objective."""
    if target_score <= 0:
        raise ValueError("target_score must be positive")
    values = _position_vector(team_a_positions)
    profiles_a = normalize_profiles(
        team_a_profiles, defaults=params.TEAM_A_REACH_PROFILES
    )
    profiles_b = normalize_profiles(
        team_b_profiles, defaults=params.TEAM_B_REACH_PROFILES
    )
    simulation = VolleyballCinema(
        seed=seed,
        record_trajectories=False,
        default_positions={
            Team.A: values.reshape(3, 2),
            Team.B: params.OPTIM_ENEMY_TEAM_B_POSITIONS,
        },
        reach_profiles={Team.A: profiles_a, Team.B: profiles_b},
    )
    heatmaps = OptimizationHeatmaps.empty() if collect_heatmaps else None
    if heatmaps is None:
        if score_progress is not None:
            score_progress(simulation.rally.score.copy())
        simulation.run_game(
            target_score=target_score,
            max_simulated_seconds=params.OPTIM_MAX_SIMULATED_SECONDS,
        )
        if score_progress is not None:
            score_progress(simulation.rally.score.copy())
    else:
        next_sample = 0.0
        last_progress_bucket = 0
        if score_progress is not None:
            score_progress(simulation.rally.score.copy())
        while max(simulation.rally.score.values()) < target_score:
            if simulation.time >= params.OPTIM_MAX_SIMULATED_SECONDS:
                raise RuntimeError("Optimization game exceeded its simulation deadline")
            simulation.step()
            leader_score = max(simulation.rally.score.values())
            progress_bucket = leader_score // params.OPTIM_PROGRESS_SCORE_INTERVAL
            if score_progress is not None and (
                progress_bucket > last_progress_bucket or leader_score >= target_score
            ):
                score_progress(simulation.rally.score.copy())
                last_progress_bucket = progress_bucket
            if simulation.time >= next_sample:
                heatmaps.sample_players(simulation)
                next_sample += params.OPTIM_HEATMAP_SAMPLE_INTERVAL
        heatmaps.add_scoring_impacts(simulation.rally.event_log)

    score_a = simulation.rally.score[Team.A]
    score_b = simulation.rally.score[Team.B]
    result: Evaluation = {
        "team_a_positions": values.reshape(3, 2).tolist(),
        "score": {Team.A.value: score_a, Team.B.value: score_b},
        "score_difference": score_a - score_b,
        "simulated_seconds": round(simulation.time, 9),
        "area_coverage": (
            heatmaps.coverage.report_all()
            if heatmaps is not None
            else simulation.coverage.report_all()
        ),
    }
    if heatmaps is not None:
        result["_heatmaps"] = heatmaps
    return result


def _solver_summary(solver: Any) -> dict[str, Any]:
    return {
        "success": bool(solver.success),
        "status": int(solver.status),
        "message": str(solver.message),
        "nfev": int(solver.nfev),
        "njev": None if solver.njev is None else int(solver.njev),
        "cost": float(solver.cost),
        "optimality": float(solver.optimality),
    }


def _public_evaluation(evaluation: Evaluation) -> Evaluation:
    return {key: value for key, value in evaluation.items() if key != "_heatmaps"}


def save_epoch_plot(
    path: Path,
    *,
    epoch: int,
    evaluation: Evaluation,
    team_a_profiles: Sequence[ReachProfile],
    team_b_profiles: Sequence[ReachProfile],
) -> Path:
    """Save formation and smoothed position/scoring-impact maps for one epoch."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from scipy.ndimage import gaussian_filter

    from .interactive import (
        TEAM_COLOURS,
        configure_court,
        draw_coverage_summary,
    )

    heatmaps = evaluation.get("_heatmaps")
    if not isinstance(heatmaps, OptimizationHeatmaps):
        raise ValueError("Epoch plots require collected heat-map data")
    team_a_positions = np.asarray(evaluation["team_a_positions"], dtype=np.float64)
    formations = {
        Team.A: team_a_positions,
        Team.B: np.asarray(params.OPTIM_ENEMY_TEAM_B_POSITIONS, dtype=np.float64),
    }
    profiles = {Team.A: team_a_profiles, Team.B: team_b_profiles}
    figure, axes = plt.subplots(1, 4, figsize=(24.0, 8.5), constrained_layout=True)
    titles = (
        f"Epoch {epoch}: current default positions",
        "Smoothed player-position density",
        "Smoothed scoring-impact density",
    )
    for axis, title in zip(axes[:3], titles, strict=True):
        configure_court(axis, title=title)
    draw_coverage_summary(axes[3], heatmaps.coverage)

    for team in Team:
        for index, position in enumerate(formations[team]):
            _, maximum_reach = reach_bounds(profiles[team][index])
            axes[0].add_patch(
                Circle(
                    position,
                    maximum_reach,
                    fill=False,
                    edgecolor=TEAM_COLOURS[team],
                    linewidth=2.0,
                    zorder=5,
                )
            )
            axes[0].scatter(
                [position[0]], [position[1]], c=TEAM_COLOURS[team], s=150, zorder=6
            )
            axes[0].text(
                position[0],
                position[1],
                f"{team.value}{index + 1}\n{PROFILE_DISPLAY[profiles[team][index]][0].upper()}",
                color="white",
                fontsize=8,
                weight="bold",
                ha="center",
                va="center",
                zorder=7,
            )

    position_density = np.sum(
        list(heatmaps.position_histograms.values()), axis=0, dtype=np.float64
    )
    smoothed_positions = gaussian_filter(
        position_density, sigma=params.OPTIM_HEATMAP_SMOOTHING_SIGMA
    )
    smoothed_impacts = gaussian_filter(
        heatmaps.scoring_impact_histogram.astype(np.float64),
        sigma=params.OPTIM_HEATMAP_SMOOTHING_SIGMA,
    )
    for axis, density, colour_map, label in (
        (axes[1], smoothed_positions, "magma", "smoothed position samples"),
        (axes[2], smoothed_impacts, "viridis", "smoothed scoring impacts"),
    ):
        image = axis.imshow(
            density,
            origin="lower",
            extent=(
                heatmaps.x_edges[0],
                heatmaps.x_edges[-1],
                heatmaps.y_edges[0],
                heatmaps.y_edges[-1],
            ),
            cmap=colour_map,
            alpha=0.78,
            aspect="equal",
            zorder=1,
        )
        figure.colorbar(image, ax=axis, label=label, shrink=0.70)
        axis.set_xlim(heatmaps.x_edges[0], heatmaps.x_edges[-1])
        axis.set_ylim(heatmaps.y_edges[0], heatmaps.y_edges[-1])
        for team in Team:
            positions = formations[team]
            axis.scatter(
                positions[:, 0],
                positions[:, 1],
                marker="X",
                c=TEAM_COLOURS[team],
                edgecolors="white",
                s=75,
                zorder=6,
            )
    score = evaluation["score"]
    figure.suptitle(
        f"BLUE {score['A']} : {score['B']} RED · difference "
        f"{evaluation['score_difference']}",
        fontsize=15,
        weight="bold",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=params.SCREENSHOT_DPI, bbox_inches="tight")
    plt.close(figure)
    return path


def optimize_team_a_positions(
    seed: int,
    *,
    target_score: int = params.OPTIM_GAME_TARGET_SCORE,
    epochs: int = params.OPTIM_DEFAULT_EPOCHS,
    finite_difference_step: float = params.OPTIM_FINITE_DIFFERENCE_STEP,
    team_a_profiles: Sequence[ReachProfile | str] | None = None,
    team_b_profiles: Sequence[ReachProfile | str] | None = None,
    plot_directory: Path | None = None,
    progress: ProgressCallback | None = None,
    score_progress: ScoreProgressCallback | None = None,
    epoch_progress: EpochCallback | None = None,
) -> dict[str, Any]:
    """Optimize Team A positions for fixed, independently configured rosters."""
    try:
        from scipy.optimize import least_squares
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "--optim requires SciPy; update the volleyball_rl Conda environment"
        ) from error
    params.validate()
    if target_score <= 0 or epochs <= 0 or finite_difference_step <= 0.0:
        raise ValueError("Optimization controls must be positive")

    profiles_a = normalize_profiles(
        team_a_profiles, defaults=params.TEAM_A_REACH_PROFILES
    )
    profiles_b = normalize_profiles(
        team_b_profiles, defaults=params.TEAM_B_REACH_PROFILES
    )
    initial = _position_vector(params.OPTIM_INITIAL_TEAM_A_POSITIONS)
    current = initial.copy()
    lower, upper = position_bounds()
    evaluations: list[Evaluation] = []
    cache: dict[tuple[float, ...], Evaluation] = {}
    epoch_records: list[dict[str, Any]] = []
    current_epoch = 0
    epoch_step = 0

    def evaluate(values: NDArray[np.float64]) -> Evaluation:
        nonlocal epoch_step
        vector = _position_vector(values)
        key = tuple(float(value) for value in np.round(vector, 10))
        if key not in cache:
            epoch_step += 1
            evaluation_number = len(evaluations) + 1

            def report_score(score: dict[Team, int]) -> None:
                if score_progress is not None:
                    score_progress(
                        {
                            "epoch": current_epoch,
                            "total_epochs": epochs,
                            "step": epoch_step,
                            "evaluation": evaluation_number,
                            "score": {
                                Team.A.value: score[Team.A],
                                Team.B.value: score[Team.B],
                            },
                        }
                    )

            result = evaluate_position_game(
                vector,
                seed,
                target_score=target_score,
                team_a_profiles=profiles_a,
                team_b_profiles=profiles_b,
                collect_heatmaps=True,
                score_progress=report_score,
            )
            result["evaluation"] = evaluation_number
            result["epoch"] = current_epoch
            result["total_epochs"] = epochs
            result["step"] = epoch_step
            evaluations.append(_public_evaluation(result))
            cache[key] = result
            if progress is not None:
                progress(_public_evaluation(result))
        return cache[key]

    def residual(values: NDArray[np.float64]) -> NDArray[np.float64]:
        difference = evaluate(values)["score_difference"]
        return np.array([target_score - difference], dtype=np.float64)

    def jacobian(values: NDArray[np.float64]) -> NDArray[np.float64]:
        base = residual(values)[0]
        derivatives = np.zeros((1, len(values)), dtype=np.float64)
        for index in range(len(values)):
            probe = values.copy()
            probe[index] = min(values[index] + finite_difference_step, upper[index])
            if probe[index] == values[index]:
                probe[index] = max(values[index] - finite_difference_step, lower[index])
            delta = probe[index] - values[index]
            if delta != 0.0:
                derivatives[0, index] = (residual(probe)[0] - base) / delta
        return derivatives

    initial_evaluation = evaluate(initial)
    solvers: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        current_epoch = epoch
        epoch_step = 0
        solver = least_squares(
            residual,
            current,
            jac=jacobian,
            bounds=(lower, upper),
            method="trf",
            max_nfev=params.OPTIM_FUNCTION_EVALUATIONS_PER_EPOCH,
            x_scale=np.tile((params.COURT_WIDTH, params.HALF_COURT_LENGTH), 3),
        )
        current = solver.x.copy()
        current_evaluation = evaluate(current)
        solver_summary = _solver_summary(solver)
        solvers.append(solver_summary)
        best = max(evaluations, key=lambda item: item["score_difference"])
        plot_path: Path | None = None
        if plot_directory is not None:
            plot_path = save_epoch_plot(
                Path(plot_directory) / f"epoch_{epoch:03d}.png",
                epoch=epoch,
                evaluation=current_evaluation,
                team_a_profiles=profiles_a,
                team_b_profiles=profiles_b,
            )
        epoch_record = {
            "epoch": epoch,
            "current_team_a_positions": current.reshape(3, 2).tolist(),
            "current_score": current_evaluation["score"],
            "current_score_difference": current_evaluation["score_difference"],
            "best_score_difference": best["score_difference"],
            "scoring_impacts": int(
                current_evaluation["_heatmaps"].scoring_impact_histogram.sum()
            ),
            "area_coverage": current_evaluation["area_coverage"],
            "plot": None if plot_path is None else plot_path.name,
            "solver": solver_summary,
        }
        epoch_records.append(epoch_record)
        if epoch_progress is not None:
            epoch_progress(epoch_record)

    best = max(evaluations, key=lambda item: item["score_difference"])
    return {
        "algorithm": "scipy.optimize.least_squares",
        "objective": "maximize score.A - score.B",
        "seed": int(seed),
        "target_score": target_score,
        "epochs": epochs,
        "team_a_profiles": [PROFILE_DISPLAY[profile] for profile in profiles_a],
        "team_b_profiles": [PROFILE_DISPLAY[profile] for profile in profiles_b],
        "team_b_positions": [
            list(position) for position in params.OPTIM_ENEMY_TEAM_B_POSITIONS
        ],
        "initial_team_a_positions": initial.reshape(3, 2).tolist(),
        "optimized_team_a_positions": best["team_a_positions"],
        "initial_score": initial_evaluation["score"],
        "initial_score_difference": initial_evaluation["score_difference"],
        "optimized_score": best["score"],
        "optimized_score_difference": best["score_difference"],
        "score_difference_improvement": (
            best["score_difference"] - initial_evaluation["score_difference"]
        ),
        "game_evaluations": len(evaluations),
        "epoch_results": epoch_records,
        "solver_epochs": solvers,
        "evaluations": evaluations,
    }


def create_optimization_directory(seed: int, *, root: Path | None = None) -> Path:
    """Create one collision-safe folder for an optimization and its epoch plots."""
    selected_root = output_root() if root is None else Path(root)
    selected_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime(params.RUN_DIRECTORY_TIMESTAMP_FORMAT)
    base_name = f"optim_{timestamp}_seed_{seed}"
    path = selected_root / base_name
    suffix = 1
    while path.exists():
        path = selected_root / f"{base_name}_{suffix:03d}"
        suffix += 1
    path.mkdir()
    return path


def save_optimization(report: dict[str, Any], *, root: Path | None = None) -> Path:
    """Save a collision-safe optimization report below ``volley_cinema/outputs``."""
    selected_root = output_root() if root is None else Path(root)
    selected_root.mkdir(parents=True, exist_ok=True)
    path = selected_root / "optimization.json"
    suffix = 1
    while path.exists():
        path = selected_root / f"optimization_{suffix:03d}.json"
        suffix += 1
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
