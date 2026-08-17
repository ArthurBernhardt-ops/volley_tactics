"""Consistent headless court plots for full ball trajectories."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

_cache = Path(tempfile.gettempdir()) / "volleyball_rl_matplotlib"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from volleyball_rl import params

TRAJECTORY_CMAP = LinearSegmentedColormap.from_list(
    "volleyball_time", ["#1261ff", "#d3a6ff"]
)


def plot_ball_trajectory(
    trajectory: list[dict[str, Any]],
    *,
    epoch: int,
    output_path: str | Path,
) -> Path:
    """Plot a continuous blue-to-light-purple top-down ball trace."""

    if not trajectory:
        raise ValueError("trajectory cannot be empty")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(
        [[record["x"], record["y"]] for record in trajectory], dtype=np.float64
    )
    times = np.asarray([record["time"] for record in trajectory], dtype=np.float64)

    figure, axis = plt.subplots(figsize=(6.3, 8.5))
    axis.add_patch(
        plt.Rectangle(
            (0.0, 0.0),
            params.COURT_WIDTH,
            params.COURT_LENGTH,
            facecolor="#f6e8c8",
            edgecolor="black",
            linewidth=1.5,
            zorder=0,
        )
    )
    axis.axhline(params.NET_Y, color="black", linewidth=2.0, label="net")

    player_ids = sorted(
        {
            player_id
            for record in trajectory
            for player_id in record.get("players", {})
        }
    )
    team_colors = {"A": "#00897b", "B": "#ef6c57"}
    team_markers = {"A": "o", "B": "s"}
    for player_id in player_ids:
        player_samples = [
            record["players"][player_id]
            for record in trajectory
            if player_id in record.get("players", {})
        ]
        if not player_samples:
            continue
        player_points = np.asarray(
            [[sample["x"], sample["y"]] for sample in player_samples],
            dtype=np.float64,
        )
        team = str(player_samples[-1]["team"])
        color = team_colors[team]
        axis.plot(
            player_points[:, 0],
            player_points[:, 1],
            color=color,
            linewidth=1.1,
            alpha=0.58,
            linestyle="--",
            zorder=2,
        )
        axis.scatter(
            *player_points[0],
            marker=team_markers[team],
            s=22,
            facecolors="none",
            edgecolors=color,
            alpha=0.75,
            zorder=4,
        )
        axis.scatter(
            *player_points[-1],
            marker=team_markers[team],
            s=34,
            color=color,
            zorder=4,
        )
        player_number = player_id.rsplit("_", 1)[-1]
        label_offsets = {"1": (4, -7), "2": (4, 3), "3": (4, 13)}
        axis.annotate(
            f"{team}{player_number}",
            player_points[-1],
            xytext=label_offsets.get(player_number, (4, 3)),
            textcoords="offset points",
            color=color,
            fontsize=7,
        )
    if len(points) >= 2:
        segments = np.stack((points[:-1], points[1:]), axis=1)
        color_times = 0.5 * (times[:-1] + times[1:])
        normalizer = Normalize(
            vmin=float(times[0]),
            vmax=float(times[-1]) if times[-1] > times[0] else float(times[0] + 1.0),
        )
        line = LineCollection(
            segments,
            cmap=TRAJECTORY_CMAP,
            norm=normalizer,
            linewidth=2.4,
            zorder=3,
        )
        line.set_array(color_times)
        axis.add_collection(line)
        colorbar = figure.colorbar(line, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label("time [s]")
    axis.scatter(*points[0], marker="o", s=90, color="#1261ff", zorder=4)
    axis.scatter(*points[-1], marker="x", s=100, color="#b47cff", zorder=4)
    axis.annotate("O", points[0], xytext=(5, 5), textcoords="offset points")
    axis.annotate("X", points[-1], xytext=(5, 5), textcoords="offset points")
    if player_ids:
        axis.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    color=team_colors[team],
                    marker=team_markers[team],
                    linestyle="--",
                    label=f"Team {team} players",
                )
                for team in ("A", "B")
            ],
            loc="lower right",
            fontsize=8,
        )
    axis.set(
        title=f"Ball and player trajectories — epoch {epoch}",
        xlabel="court x [m]",
        ylabel="court y [m]",
        xlim=(-0.25, params.COURT_WIDTH + 0.25),
        ylim=(-0.25, params.COURT_LENGTH + 0.25),
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.18)
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return path
