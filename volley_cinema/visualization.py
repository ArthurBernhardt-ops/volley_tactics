"""Clean Matplotlib presentation view with optional tactical overlays."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np

from volleyball_rl.geometry import Team

from . import params
from .attack_grid import AttackGrid
from .simulation import VolleyballCinema, game_score_is_complete


class RealtimeStepper:
    """Convert elapsed wall time into fixed simulation steps without slow motion."""

    def __init__(self, dt: float, speed: float = 1.0) -> None:
        if dt <= 0.0 or speed <= 0.0:
            raise ValueError("Realtime stepper dt and speed must be positive")
        self.dt = float(dt)
        self.speed = float(speed)
        self.accumulator = 0.0

    def steps_for_elapsed(self, elapsed: float) -> int:
        if elapsed < 0.0:
            raise ValueError("Elapsed wall time cannot be negative")
        self.accumulator += elapsed * self.speed
        steps = int((self.accumulator + self.dt * 1.0e-9) / self.dt)
        self.accumulator -= steps * self.dt
        return steps


def gradient_trajectory(
    points: np.ndarray,
    start_color: str,
    end_color: str,
    *,
    linewidth: float,
    alpha: float,
    zorder: float,
) -> LineCollection | None:
    """Build a time-coloured path while respecting NaN trajectory breaks."""
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        return None
    segments = np.stack((values[:-1, :2], values[1:, :2]), axis=1)
    finite = np.isfinite(segments).all(axis=(1, 2))
    if not np.any(finite):
        return None
    time_values = np.linspace(0.0, 1.0, len(segments), dtype=np.float64)[finite]
    colour_map = LinearSegmentedColormap.from_list(
        "trajectory_gradient", (start_color, end_color)
    )
    collection = LineCollection(
        segments[finite],
        cmap=colour_map,
        norm=Normalize(0.0, 1.0),
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
    )
    collection.set_array(time_values)
    return collection


class CinemaRenderer:
    """Top-down renderer; simulation state never depends on drawing."""

    def __init__(self, simulation: VolleyballCinema) -> None:
        self.simulation = simulation
        self.figure, self.axis = plt.subplots(figsize=params.FIGURE_SIZE)
        self.figure.canvas.manager.set_window_title(
            "Volleyball Cinema — deterministic 3v3"
        )
        self._animation: FuncAnimation | None = None
        self.live_score_text = None
        self._configure_court()
        # Reserve a stable side column for the live score. A title can be clipped
        # by some interactive backends, especially in maximized windows.
        self.figure.subplots_adjust(left=0.10, right=0.72, bottom=0.08, top=0.95)

    def _configure_court(self) -> None:
        axis = self.axis
        axis.set_facecolor("#f7f1e3")
        axis.add_patch(
            Rectangle(
                (0.0, 0.0),
                params.COURT_WIDTH,
                params.COURT_LENGTH,
                facecolor=params.COURT_COLOR,
                edgecolor="#202020",
                linewidth=2.2,
                zorder=0,
            )
        )
        axis.plot(
            [0.0, params.COURT_WIDTH],
            [params.NET_Y, params.NET_Y],
            color="#151515",
            linewidth=4.0,
            zorder=3,
        )
        axis.text(
            params.COURT_WIDTH / 2.0,
            params.NET_Y + 0.18,
            "NET",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        axis.text(
            0.18,
            0.22,
            "TEAM A attacks +y",
            color=params.TEAM_A_COLOR,
            ha="left",
            va="bottom",
        )
        axis.text(
            params.COURT_WIDTH - 0.18,
            params.COURT_LENGTH - 0.22,
            "TEAM B attacks −y",
            color=params.TEAM_B_COLOR,
            ha="right",
            va="top",
        )
        axis.set_xlim(-params.VIEW_MARGIN, params.COURT_WIDTH + params.VIEW_MARGIN)
        axis.set_ylim(-params.VIEW_MARGIN, params.COURT_LENGTH + params.VIEW_MARGIN)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("court width x [m]")
        axis.set_ylabel("court length y [m]")
        axis.set_xticks(np.arange(0.0, params.COURT_WIDTH + 1.0, 1.0))
        axis.set_yticks(np.arange(0.0, params.COURT_LENGTH + 1.0, 1.0))

    def _draw_grid(self) -> None:
        selection = self.simulation.rally.last_selection
        if selection is None or not params.SHOW_ATTACK_GRID:
            return
        grid = AttackGrid(self.simulation.rally.receiving_team)
        for cell in grid.cells:
            colour = "none"
            alpha = 1.0
            if params.SHOW_INVALID_ATTACK_TILES:
                if cell.index in selection.occupied:
                    colour, alpha = "#202020", 0.28
                elif cell.index in selection.excluded:
                    colour, alpha = "#d9534f", 0.20
                elif cell.index in selection.available:
                    colour, alpha = "#5cb85c", 0.10
            if params.SHOW_SELECTED_ATTACK_TILE and cell.index == selection.cell.index:
                colour, alpha = "#ffd400", 0.55
            lower_y = cell.center[1] - grid.cell_depth / 2.0
            self.axis.add_patch(
                Rectangle(
                    (cell.center[0] - grid.cell_width / 2.0, lower_y),
                    grid.cell_width,
                    grid.cell_depth,
                    facecolor=colour,
                    edgecolor="#777777",
                    linewidth=0.35,
                    alpha=alpha,
                    zorder=1,
                )
            )

    def draw(self) -> None:
        """Redraw one complete frame; simple and reliable for presentations."""
        self.axis.clear()
        self._configure_court()
        self._draw_grid()
        colours = {Team.A: params.TEAM_A_COLOR, Team.B: params.TEAM_B_COLOR}
        if params.SHOW_PLAYER_TRAJECTORIES:
            for team, players in self.simulation.players.items():
                for player in players:
                    trajectory = np.asarray(
                        self.simulation.player_trajectories[player.player_id]
                    )
                    collection = gradient_trajectory(
                        trajectory,
                        colours[team],
                        params.PLAYER_TRAJECTORY_END_COLOR,
                        linewidth=params.PLAYER_TRAJECTORY_LINE_WIDTH,
                        alpha=params.PLAYER_TRAJECTORY_ALPHA,
                        zorder=2,
                    )
                    if collection is not None:
                        self.axis.add_collection(collection)
        if params.SHOW_BALL_TRAJECTORY:
            ball_trajectory = np.asarray(self.simulation.ball_trajectory)
            collection = gradient_trajectory(
                ball_trajectory,
                params.BALL_TRAJECTORY_START_COLOR,
                params.BALL_TRAJECTORY_END_COLOR,
                linewidth=params.BALL_TRAJECTORY_LINE_WIDTH,
                alpha=params.BALL_TRAJECTORY_ALPHA,
                zorder=4,
            )
            if collection is not None:
                self.axis.add_collection(collection)
        for team, players in self.simulation.players.items():
            positions = np.array([player.position for player in players])
            self.axis.scatter(
                positions[:, 0],
                positions[:, 1],
                s=params.PLAYER_MARKER_SIZE,
                c=colours[team],
                edgecolors="white",
                linewidths=2.0,
                zorder=5,
            )
            for player in players:
                self.axis.text(
                    player.position[0],
                    player.position[1],
                    player.player_id,
                    color="white",
                    ha="center",
                    va="center",
                    weight="bold",
                    zorder=6,
                )
                if params.SHOW_ROLE_LABELS and player.role is not None:
                    self.axis.text(
                        player.position[0] + 0.28,
                        player.position[1] + 0.28,
                        player.role.value,
                        color="#111111",
                        weight="bold",
                        fontsize=11,
                        zorder=7,
                    )
                if params.SHOW_PLAYER_TARGETS:
                    self.axis.scatter(
                        [player.target_position[0]],
                        [player.target_position[1]],
                        marker="x",
                        s=70,
                        c=colours[team],
                        linewidths=2.0,
                        zorder=4,
                    )

        ball = self.simulation.ball.ball.position
        self.axis.scatter([ball[0]], [ball[1]], s=55, c="#555555", alpha=0.28, zorder=4)
        self.axis.scatter(
            [ball[0]],
            [ball[1]],
            s=params.BALL_MARKER_SIZE + ball[2] * params.BALL_HEIGHT_SIZE_SCALE,
            c=params.BALL_COLOR,
            edgecolors="#202020",
            linewidths=1.2,
            zorder=8,
        )
        self.axis.text(
            ball[0] + 0.18, ball[1], f"{ball[2]:.1f} m", fontsize=7, zorder=8
        )

        impact = self.simulation.rally.impact_position
        if params.SHOW_IMPACT_POINT and impact is not None:
            self.axis.scatter(
                [impact[0]],
                [impact[1]],
                marker="x",
                s=130,
                c="#6f42c1",
                linewidths=2.5,
                zorder=7,
            )

        score = self.simulation.rally.score
        header_parts: list[str] = []
        if params.SHOW_SCORE:
            self.live_score_text = self.axis.text(
                1.08,
                0.92,
                f"SCORE\n\nBLUE   {score[Team.A]}\nRED     {score[Team.B]}",
                transform=self.axis.transAxes,
                ha="left",
                va="top",
                fontsize=18,
                weight="bold",
                color="#111827",
                linespacing=1.35,
                clip_on=False,
                bbox={
                    "boxstyle": "round,pad=0.55",
                    "facecolor": "#ffffff",
                    "edgecolor": "#26334d",
                    "linewidth": 2.0,
                    "alpha": 0.96,
                },
                zorder=20,
            )
        else:
            self.live_score_text = None
        if params.SHOW_STATE_TEXT:
            header_parts.append(self.simulation.rally.phase.value)
        if (
            params.SHOW_ATTACK_INFORMATION
            and self.simulation.rally.last_selection is not None
        ):
            header_parts.append(
                f"grid {self.simulation.rally.last_selection.cell.index} · {self.simulation.rally.last_attack_duration:.1f} s flight"
            )
        self.axis.set_title("   |   ".join(header_parts), fontsize=13, weight="bold")

    def show(self) -> None:
        frame_interval = 1000.0 / params.RENDER_FPS
        stepper = RealtimeStepper(
            params.SIMULATION_DT,
            params.ANIMATION_SPEED,
        )
        last_wall_time = perf_counter()

        def animate(_frame: int) -> None:
            nonlocal last_wall_time
            current_wall_time = perf_counter()
            elapsed = current_wall_time - last_wall_time
            last_wall_time = current_wall_time
            for _ in range(stepper.steps_for_elapsed(elapsed)):
                self.simulation.step()
            self.draw()

        self._animation = FuncAnimation(
            self.figure, animate, interval=frame_interval, cache_frame_data=False
        )
        plt.show()

    def show_game(
        self,
        target_score: int = params.GAME_TARGET_SCORE,
        *,
        win_by: int = 1,
    ) -> None:
        """Animate until the target score and required winning lead are reached."""
        if target_score <= 0 or win_by <= 0:
            raise ValueError("target_score and win_by must be positive")
        frame_interval = 1000.0 / params.RENDER_FPS
        stepper = RealtimeStepper(params.SIMULATION_DT, params.ANIMATION_SPEED)
        last_wall_time = perf_counter()

        def animate(_frame: int) -> None:
            nonlocal last_wall_time
            current_wall_time = perf_counter()
            elapsed = current_wall_time - last_wall_time
            last_wall_time = current_wall_time
            finished = False
            for _ in range(stepper.steps_for_elapsed(elapsed)):
                self.simulation.step()
                if game_score_is_complete(
                    self.simulation.rally.score, target_score, win_by=win_by
                ):
                    finished = True
                    break
            self.draw()
            if finished:
                if self._animation is not None:
                    self._animation.event_source.stop()
                plt.close(self.figure)

        self._animation = FuncAnimation(
            self.figure, animate, interval=frame_interval, cache_frame_data=False
        )
        plt.show()

    def save_frame(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.draw()
        self.figure.savefig(output, dpi=params.SCREENSHOT_DPI, bbox_inches="tight")
        return output

    def save_video(self, path: str | Path, seconds: float) -> Path:
        """Render a silent MP4 whose playback clock equals simulation time."""
        if seconds <= 0.0:
            raise ValueError("Video duration must be positive")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame_count = int(np.ceil(seconds * params.VIDEO_FPS))
        writer = FFMpegWriter(
            fps=params.VIDEO_FPS,
            bitrate=params.VIDEO_BITRATE_KBPS,
            metadata={"title": "Deterministic 3v3 Volleyball Cinema"},
        )
        start_time = self.simulation.time
        with writer.saving(self.figure, str(output), dpi=params.VIDEO_DPI):
            for frame in range(frame_count):
                target_time = start_time + (frame + 1) / params.VIDEO_FPS
                while self.simulation.time + params.SIMULATION_DT / 2.0 < target_time:
                    self.simulation.step()
                self.draw()
                writer.grab_frame()
        return output

    def close(self) -> None:
        plt.close(self.figure)
