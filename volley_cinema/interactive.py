"""Interactive roster, position, game, and heat-map workflow."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, pi, sin
from time import perf_counter
import secrets

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.widgets import Button, RadioButtons
import numpy as np

from volleyball_rl.geometry import Team

from . import params
from .coverage import CoverageTracker, total_reach_profile_outline
from .models import ReachProfile, reach_bounds
from .simulation import VolleyballCinema, game_score_is_complete
from .visualization import CinemaRenderer


PROFILE_LABELS = ("Small", "Normal", "Large")
LABEL_TO_PROFILE = {
    "Small": ReachProfile.SMALL,
    "Normal": ReachProfile.NORMAL,
    "Large": ReachProfile.LONG,
}
PROFILE_TO_LABEL = {profile: label for label, profile in LABEL_TO_PROFILE.items()}
TEAM_COLOURS = {Team.A: params.TEAM_A_COLOR, Team.B: params.TEAM_B_COLOR}
EDITOR_TILE_STEP = params.INTERACTIVE_POSITION_KEY_STEP
EDITOR_TILE_CENTER_OFFSET = EDITOR_TILE_STEP / 2.0
EDITOR_STAGING_X = EDITOR_TILE_CENTER_OFFSET - 3.0 * EDITOR_TILE_STEP
EDITOR_STAGING_MIN_X = EDITOR_STAGING_X - 2.0 * params.INTERACTIVE_POSITION_KEY_STEP
_EDITOR_STAGING_INDICES = np.array((3, 9, 16), dtype=np.float64)
EDITOR_STAGING_Y = {
    Team.A: EDITOR_TILE_CENTER_OFFSET + _EDITOR_STAGING_INDICES * EDITOR_TILE_STEP,
    Team.B: (
        params.NET_Y
        + EDITOR_TILE_CENTER_OFFSET
        + _EDITOR_STAGING_INDICES * EDITOR_TILE_STEP
    ),
}
PlacementTile = tuple[int, int]


def team_display_name(team: Team) -> str:
    return "BLUE" if Team(team) is Team.A else "RED"


def interactive_position_to_tile(position: np.ndarray, team: Team) -> PlacementTile:
    """Convert a snapped editor position into a tile on one team's half."""
    snapped = snap_interactive_position(position, team)
    half_origin = 0.0 if Team(team) is Team.A else params.NET_Y
    ix = int(round((snapped[0] - EDITOR_TILE_CENTER_OFFSET) / EDITOR_TILE_STEP))
    iy = int(
        round((snapped[1] - half_origin - EDITOR_TILE_CENTER_OFFSET) / EDITOR_TILE_STEP)
    )
    return ix, iy


def interactive_tile_to_position(tile: PlacementTile, team: Team) -> np.ndarray:
    """Return the physical centre of one editor tile on a team's half."""
    size = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS
    ix, iy = tile
    if not (0 <= ix < size and 0 <= iy < size):
        raise ValueError(f"Tournament tile is outside the court: {tile}")
    half_origin = 0.0 if Team(team) is Team.A else params.NET_Y
    return np.array(
        [
            EDITOR_TILE_CENTER_OFFSET + ix * EDITOR_TILE_STEP,
            half_origin + EDITOR_TILE_CENTER_OFFSET + iy * EDITOR_TILE_STEP,
        ],
        dtype=np.float64,
    )


def mirrored_interactive_tile(tile: PlacementTile) -> PlacementTile:
    """Apply the repository's 180-degree court mirror to a half-court tile."""
    last = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS - 1
    return last - tile[0], last - tile[1]


def neighbouring_interactive_tiles(
    tiles: Sequence[PlacementTile],
    *,
    radius: int = params.INTERACTIVE_TOURNAMENT_TILE_RADIUS,
) -> set[PlacementTile]:
    """Expand tiles by the same complete neighbour-ring rule as AttackGrid."""
    if radius < 0:
        raise ValueError("radius cannot be negative")
    size = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS
    blocked: set[PlacementTile] = set()
    for ix, iy in tiles:
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                candidate = ix + dx, iy + dy
                if 0 <= candidate[0] < size and 0 <= candidate[1] < size:
                    blocked.add(candidate)
    return blocked


def player_profile_patch(
    position: np.ndarray,
    team: Team,
    maximum_reach: float,
    *,
    total_profile: bool,
    **style: object,
) -> Circle | Polygon:
    """Build either the reach circle or one-second total-reach outline."""
    if total_profile:
        return Polygon(
            total_reach_profile_outline(position, team, maximum_reach),
            closed=True,
            **style,
        )
    return Circle(position, maximum_reach, **style)


def snap_interactive_position(position: np.ndarray, team: Team) -> np.ndarray:
    """Snap one position to the nearest interactive team-half tile centre."""
    value = np.asarray(position, dtype=np.float64)
    if value.shape != (2,):
        raise ValueError("Interactive position must contain one (x, y) pair")
    last_index = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS - 1
    x_index = np.clip(
        np.rint((value[0] - EDITOR_TILE_CENTER_OFFSET) / EDITOR_TILE_STEP),
        0,
        last_index,
    )
    half_origin = 0.0 if Team(team) is Team.A else params.NET_Y
    local_y = value[1] - half_origin
    y_index = np.clip(
        np.rint((local_y - EDITOR_TILE_CENTER_OFFSET) / EDITOR_TILE_STEP),
        0,
        last_index,
    )
    return np.array(
        [
            EDITOR_TILE_CENTER_OFFSET + x_index * EDITOR_TILE_STEP,
            half_origin + EDITOR_TILE_CENTER_OFFSET + y_index * EDITOR_TILE_STEP,
        ],
        dtype=np.float64,
    )


def random_game_seeds(
    count: int, *, exclude: set[int] | None = None
) -> tuple[int, ...]:
    """Return distinct system-random seeds for non-repeating interactive games."""
    if count <= 0:
        raise ValueError("count must be positive")
    selected: list[int] = []
    seen = set() if exclude is None else set(exclude)
    while len(selected) < count:
        seed = secrets.randbits(63)
        if seed not in seen:
            seen.add(seed)
            selected.append(seed)
    return tuple(selected)


def configure_court(axis: Axes, *, title: str = "") -> None:
    axis.set_facecolor("#f7f1e3")
    axis.add_patch(
        Rectangle(
            (0.0, 0.0),
            params.COURT_WIDTH,
            params.COURT_LENGTH,
            facecolor=params.COURT_COLOR,
            edgecolor="#202020",
            linewidth=2.0,
            zorder=0,
        )
    )
    axis.plot(
        [0.0, params.COURT_WIDTH],
        [params.NET_Y, params.NET_Y],
        color="#151515",
        linewidth=3.0,
        zorder=3,
    )
    axis.set_xlim(-0.5, params.COURT_WIDTH + 0.5)
    axis.set_ylim(-0.5, params.COURT_LENGTH + 0.5)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("court width x [m]")
    axis.set_ylabel("court length y [m]")
    axis.set_xticks(np.arange(0.0, params.COURT_WIDTH + 1.0, 1.0))
    axis.set_yticks(np.arange(0.0, params.COURT_LENGTH + 1.0, 1.0))
    axis.set_title(title, weight="bold")


@dataclass
class InteractiveConfiguration:
    positions: dict[Team, list[np.ndarray]]
    profiles: dict[Team, list[ReachProfile]]
    placed: dict[Team, list[bool]] | None = None
    show_total_profile: bool = False
    smart_defence: bool = False

    def __post_init__(self) -> None:
        if self.placed is None:
            self.placed = {team: [True] * 3 for team in Team}
        if any(
            len(self.positions[team]) != 3
            or len(self.profiles[team]) != 3
            or len(self.placed[team]) != 3
            for team in Team
        ):
            raise ValueError(
                "Interactive configuration requires three players per team"
            )

    @classmethod
    def defaults(
        cls,
        *,
        show_total_profile: bool = False,
        smart_defence: bool = False,
    ) -> InteractiveConfiguration:
        return cls(
            positions={
                Team.A: [
                    np.asarray(value, dtype=np.float64).copy()
                    for value in params.TEAM_A_DEFAULT_POSITIONS
                ],
                Team.B: [
                    np.asarray(value, dtype=np.float64).copy()
                    for value in params.TEAM_B_DEFAULT_POSITIONS
                ],
            },
            profiles={
                Team.A: [ReachProfile.NORMAL] * 3,
                Team.B: [ReachProfile.NORMAL] * 3,
            },
            show_total_profile=show_total_profile,
            smart_defence=smart_defence,
        )

    @classmethod
    def staged(
        cls,
        *,
        show_total_profile: bool = False,
        smart_defence: bool = False,
    ) -> InteractiveConfiguration:
        """Return a neutral editor setup with every player left of the court."""
        return cls(
            positions={
                team: [
                    np.array([EDITOR_STAGING_X, y], dtype=np.float64)
                    for y in EDITOR_STAGING_Y[team]
                ]
                for team in Team
            },
            profiles={
                Team.A: [ReachProfile.NORMAL] * 3,
                Team.B: [ReachProfile.NORMAL] * 3,
            },
            placed={team: [False] * 3 for team in Team},
            show_total_profile=show_total_profile,
            smart_defence=smart_defence,
        )

    @property
    def all_players_placed(self) -> bool:
        assert self.placed is not None
        return all(placed for team in Team for placed in self.placed[team])

    def create_simulation(
        self, seed: int, *, record_trajectories: bool
    ) -> VolleyballCinema:
        if not self.all_players_placed:
            raise ValueError("Place all six players before starting a game")
        return VolleyballCinema(
            seed=seed,
            record_trajectories=record_trajectories,
            default_positions={
                team: [position.copy() for position in self.positions[team]]
                for team in Team
            },
            reach_profiles={team: list(self.profiles[team]) for team in Team},
            smart_defence=self.smart_defence,
        )


class ConfigurationScreen:
    """Court editor for player selection, profile, and home position."""

    def __init__(self, configuration: InteractiveConfiguration) -> None:
        self.configuration = configuration
        self.action: str | None = None
        self.selected_team = Team.A
        self.selected_index = 0
        self._syncing_profile = False
        self.figure, self.axis = plt.subplots(figsize=(12.5, 9.2))
        self.figure.subplots_adjust(left=0.08, right=0.70, bottom=0.10, top=0.92)
        self.figure.canvas.manager.set_window_title("Volleyball Cinema — setup")
        player_axis = self.figure.add_axes((0.75, 0.64, 0.20, 0.25))
        profile_axis = self.figure.add_axes((0.75, 0.39, 0.20, 0.18))
        animate_axis = self.figure.add_axes((0.74, 0.290, 0.22, 0.055))
        best_axis = self.figure.add_axes((0.74, 0.220, 0.22, 0.055))
        tournament_axis = self.figure.add_axes((0.74, 0.150, 0.22, 0.055))
        king_axis = self.figure.add_axes((0.74, 0.080, 0.22, 0.055))
        self.player_selector = RadioButtons(
            player_axis, ("A1", "A2", "A3", "B1", "B2", "B3")
        )
        self.profile_selector = RadioButtons(profile_axis, PROFILE_LABELS, active=1)
        self.animate_button = Button(animate_axis, "Animate game to 21")
        self.best_button = Button(
            best_axis, f"Best of {params.INTERACTIVE_BEST_OF_GAMES}"
        )
        self.tournament_button = Button(tournament_axis, "Tournament")
        self.king_button = Button(king_axis, "King of the Hill")
        self.player_selector.on_clicked(self._select_player)
        self.profile_selector.on_clicked(self._select_profile)
        self.animate_button.on_clicked(lambda _event: self._finish("animate"))
        self.best_button.on_clicked(lambda _event: self._finish("series"))
        self.tournament_button.on_clicked(
            lambda _event: self._finish("tournament")
        )
        self.king_button.on_clicked(lambda _event: self._finish("king_of_the_hill"))
        self.figure.canvas.mpl_connect("button_press_event", self._place_player)
        self.figure.canvas.mpl_connect("key_press_event", self._move_selected)
        self.figure.text(
            0.74,
            0.36,
            "1. Select a staged player\n"
            "2. Select reach\n"
            f"3. Click a {EDITOR_TILE_STEP:.2f} m court tile\n"
            "4. Fine-tune with arrow keys\n"
            f"   (one press = {params.INTERACTIVE_POSITION_KEY_STEP:.2f} m)",
            fontsize=9,
            linespacing=1.05,
            va="top",
        )
        self.status_text = self.figure.text(
            0.74,
            0.020,
            "Place all six players for a game, or choose a positioning mode.",
            fontsize=9,
            color="#a33a2b",
            weight="bold",
            va="bottom",
        )
        self._draw()

    @property
    def selected_profile(self) -> ReachProfile:
        return self.configuration.profiles[self.selected_team][self.selected_index]

    def _select_player(self, label: str) -> None:
        self.selected_team = Team(label[0])
        self.selected_index = int(label[1]) - 1
        self._syncing_profile = True
        self.profile_selector.set_active(
            PROFILE_LABELS.index(PROFILE_TO_LABEL[self.selected_profile])
        )
        self._syncing_profile = False
        self._draw()

    def _select_profile(self, label: str) -> None:
        if self._syncing_profile:
            return
        self.configuration.profiles[self.selected_team][self.selected_index] = (
            LABEL_TO_PROFILE[label]
        )
        self._draw()

    def _place_player(self, event: object) -> None:
        if getattr(event, "inaxes", None) is not self.axis:
            return
        x = getattr(event, "xdata", None)
        y = getattr(event, "ydata", None)
        if x is None or y is None:
            return
        target = snap_interactive_position(
            np.array([x, y], dtype=np.float64), self.selected_team
        )
        self.configuration.positions[self.selected_team][self.selected_index] = target
        assert self.configuration.placed is not None
        self.configuration.placed[self.selected_team][self.selected_index] = True
        self._update_status()
        self._draw()

    def _move_selected(self, event: object) -> None:
        key = str(getattr(event, "key", "")).lower()
        direction = {
            "left": np.array([-1.0, 0.0]),
            "right": np.array([1.0, 0.0]),
            "up": np.array([0.0, 1.0]),
            "down": np.array([0.0, -1.0]),
        }.get(key)
        if direction is None:
            return
        assert self.configuration.placed is not None
        placed = self.configuration.placed[self.selected_team][self.selected_index]
        position = self.configuration.positions[self.selected_team][self.selected_index]
        target = position + direction * params.INTERACTIVE_POSITION_KEY_STEP
        if placed:
            target = snap_interactive_position(target, self.selected_team)
        else:
            y_bounds = (
                (
                    EDITOR_TILE_CENTER_OFFSET,
                    params.NET_Y - EDITOR_TILE_CENTER_OFFSET,
                )
                if self.selected_team is Team.A
                else (
                    params.NET_Y + EDITOR_TILE_CENTER_OFFSET,
                    params.COURT_LENGTH - EDITOR_TILE_CENTER_OFFSET,
                )
            )
            target[0] = np.clip(
                target[0],
                EDITOR_STAGING_MIN_X,
                params.COURT_WIDTH - EDITOR_TILE_CENTER_OFFSET,
            )
            target[1] = np.clip(target[1], *y_bounds)
            if target[0] >= EDITOR_TILE_CENTER_OFFSET - 1.0e-12:
                target = snap_interactive_position(target, self.selected_team)
                self.configuration.placed[self.selected_team][self.selected_index] = (
                    True
                )
        self.configuration.positions[self.selected_team][self.selected_index] = target
        self._update_status()
        self._draw()

    def _update_status(self) -> None:
        if self.configuration.all_players_placed:
            self.status_text.set_text("All six players placed — choose a game mode.")
            self.status_text.set_color("#26734d")
        else:
            assert self.configuration.placed is not None
            remaining = sum(
                not placed
                for team in Team
                for placed in self.configuration.placed[team]
            )
            self.status_text.set_text(
                f"Place {remaining} more player(s), or choose Tournament / King."
            )
            self.status_text.set_color("#a33a2b")

    def _draw(self) -> None:
        self.axis.clear()
        configure_court(
            self.axis,
            title=(
                f"Configure players — selected {self.selected_team.value}"
                f"{self.selected_index + 1} ({PROFILE_TO_LABEL[self.selected_profile]})"
                + (
                    " — 1 s movement + reach"
                    if self.configuration.show_total_profile
                    else ""
                )
            ),
        )
        self.axis.set_xlim(EDITOR_STAGING_MIN_X - 0.25, params.COURT_WIDTH + 0.5)
        tile_edges_x = np.linspace(
            0.0,
            params.COURT_WIDTH,
            params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS + 1,
        )
        tile_edges_y = np.linspace(
            0.0,
            params.COURT_LENGTH,
            2 * params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS + 1,
        )
        self.axis.vlines(
            tile_edges_x,
            0.0,
            params.COURT_LENGTH,
            colors="white",
            linewidth=0.45,
            alpha=0.22,
            zorder=1,
        )
        self.axis.hlines(
            tile_edges_y,
            0.0,
            params.COURT_WIDTH,
            colors="white",
            linewidth=0.45,
            alpha=0.22,
            zorder=1,
        )
        self.axis.add_patch(
            Rectangle(
                (EDITOR_STAGING_MIN_X - 0.15, 0.0),
                -EDITOR_STAGING_MIN_X - 0.10,
                params.COURT_LENGTH,
                facecolor="#e7e8ec",
                edgecolor="#777777",
                linestyle="--",
                linewidth=1.2,
                zorder=0,
            )
        )
        self.axis.text(
            EDITOR_STAGING_X,
            params.NET_Y,
            "STAGING",
            color="#666666",
            fontsize=9,
            rotation=90,
            ha="center",
            va="center",
            zorder=1,
        )
        assert self.configuration.placed is not None
        for team in Team:
            for index, position in enumerate(self.configuration.positions[team]):
                profile = self.configuration.profiles[team][index]
                _, maximum_reach = reach_bounds(profile)
                selected = team is self.selected_team and index == self.selected_index
                staged_total_profile = (
                    self.configuration.show_total_profile
                    and not self.configuration.placed[team][index]
                )
                if not staged_total_profile:
                    self.axis.add_patch(
                        player_profile_patch(
                            position,
                            team,
                            maximum_reach,
                            total_profile=self.configuration.show_total_profile,
                            fill=False,
                            edgecolor=TEAM_COLOURS[team],
                            linewidth=2.5 if selected else 1.2,
                            linestyle="-" if selected else "--",
                            alpha=0.85 if selected else 0.45,
                            zorder=4,
                        )
                    )
                self.axis.scatter(
                    [position[0]],
                    [position[1]],
                    s=260 if selected else 180,
                    c=TEAM_COLOURS[team],
                    edgecolors="#ffe066" if selected else "white",
                    linewidths=3.0 if selected else 1.5,
                    zorder=5,
                )
                self.axis.text(
                    position[0],
                    position[1],
                    f"{team.value}{index + 1}",
                    color="white",
                    weight="bold",
                    ha="center",
                    va="center",
                    zorder=6,
                )
                self.axis.text(
                    position[0] + 0.22,
                    position[1] + 0.22,
                    PROFILE_TO_LABEL[profile][0],
                    color="#202020",
                    fontsize=8,
                    weight="bold",
                    zorder=6,
                )
        self.figure.canvas.draw_idle()

    def _finish(self, action: str) -> None:
        if action not in {"tournament", "king_of_the_hill"} and not (
            self.configuration.all_players_placed
        ):
            self.status_text.set_text("Place all six players before starting.")
            self.status_text.set_color("#a33a2b")
            self.figure.canvas.draw_idle()
            return
        self.action = action
        plt.close(self.figure)

    def show(self) -> str | None:
        plt.show()
        return self.action


class TournamentPlacementScreen:
    """Assign a fresh legal tile to all six players before one session."""

    def __init__(self, state: TournamentState) -> None:
        self.state = state
        self.action: dict[tuple[Team, int], PlacementTile] | None = None
        self.selected_team = Team.A
        self.selected_index = 0
        self.selections: dict[tuple[Team, int], PlacementTile] = {}
        self.figure, self.axis = plt.subplots(figsize=(13.2, 9.2))
        self.figure.subplots_adjust(left=0.07, right=0.70, bottom=0.08, top=0.92)
        self.figure.canvas.manager.set_window_title(
            f"Volleyball Cinema — {state.mode_name} positions"
        )
        player_axis = self.figure.add_axes((0.74, 0.65, 0.21, 0.25))
        random_axis = self.figure.add_axes((0.74, 0.54, 0.21, 0.065))
        start_axis = self.figure.add_axes((0.74, 0.455, 0.21, 0.065))
        self.player_selector = RadioButtons(
            player_axis, ("A1", "A2", "A3", "B1", "B2", "B3")
        )
        self.random_button = Button(random_axis, "random_position")
        self.start_button = Button(
            start_axis, state.placement_start_label
        )
        self.player_selector.on_clicked(self._select_player)
        self.random_button.on_clicked(self._random_position)
        self.start_button.on_clicked(self._finish)
        self.figure.canvas.mpl_connect("button_press_event", self._place_player)
        self.history_text = self.figure.text(
            0.735,
            0.415,
            "",
            fontsize=8.5,
            family="monospace",
            va="top",
            linespacing=1.25,
        )
        self.status_text = self.figure.text(
            0.735,
            0.035,
            "Assign all six players.",
            fontsize=9,
            color="#a33a2b",
            weight="bold",
            va="bottom",
            wrap=True,
        )
        self._update_status()
        self._draw()

    def _select_player(self, label: str) -> None:
        self.selected_team = Team(label[0])
        self.selected_index = int(label[1]) - 1
        self._update_status()
        self._draw()

    def _place_player(self, event: object) -> None:
        if getattr(event, "inaxes", None) is not self.axis:
            return
        x = getattr(event, "xdata", None)
        y = getattr(event, "ydata", None)
        if x is None or y is None:
            return
        in_x = 0.0 <= x <= params.COURT_WIDTH
        in_y = (
            0.0 <= y <= params.NET_Y
            if self.selected_team is Team.A
            else params.NET_Y <= y <= params.COURT_LENGTH
        )
        if not in_x or not in_y:
            self._set_error(
                f"Place {team_display_name(self.selected_team)} on its own court half."
            )
            return
        target = snap_interactive_position(
            np.array([x, y], dtype=np.float64), self.selected_team
        )
        self._assign(interactive_position_to_tile(target, self.selected_team))

    def _assign(self, tile: PlacementTile) -> None:
        key = self.selected_team, self.selected_index
        if tile not in self.state.legal_tiles(
            self.selected_team,
            self.selections,
            player_index=self.selected_index,
        ):
            self._set_error(
                f"{team_display_name(self.selected_team)} {self.selected_index + 1}: "
                "that tile is blocked."
            )
            return
        self.selections[key] = tile
        self._update_status()
        self._draw()

    def _random_position(self, _event: object) -> None:
        tile = random_tournament_tile(
            self.state,
            self.selected_team,
            self.selected_index,
            self.selections,
        )
        if tile is None:
            self._set_error(
                f"No legal position remains for "
                f"{team_display_name(self.selected_team)} {self.selected_index + 1}."
            )
            return
        self._assign(tile)

    def _set_error(self, message: str) -> None:
        self.status_text.set_text(message)
        self.status_text.set_color("#a33a2b")
        self.figure.canvas.draw_idle()

    def _update_status(self) -> None:
        remaining = 6 - len(self.selections)
        selected = self.selections.get((self.selected_team, self.selected_index))
        selected_text = "unassigned" if selected is None else f"tile {selected}"
        if remaining:
            self.status_text.set_text(
                f"Selected {team_display_name(self.selected_team)} "
                f"{self.selected_index + 1}: {selected_text}. "
                f"Assign {remaining} more player(s)."
            )
            self.status_text.set_color("#a33a2b")
        elif self.state.placements_are_complete_and_legal(self.selections):
            self.status_text.set_text(self.state.placement_ready_message)
            self.status_text.set_color("#26734d")
        else:
            self.status_text.set_text("Resolve blocked positions before starting.")
            self.status_text.set_color("#a33a2b")

    def _history_summary(self) -> str:
        lines = self.state.placement_history_lines()
        lines.extend(
            (
                "",
                "Select A1–A3 / B1–B3, then",
                "click a legal tile or use",
                "random_position.",
                "",
                "Tinted tiles are unavailable.",
            )
        )
        return "\n".join(lines)

    def _draw(self) -> None:
        self.axis.clear()
        configure_court(
            self.axis,
            title=(
                f"{self.state.mode_name} {self.state.phase_name} "
                f"{self.state.next_session_number} — selected "
                f"{team_display_name(self.selected_team)} {self.selected_index + 1}"
            ),
        )
        self.axis.set_xlim(EDITOR_STAGING_MIN_X - 0.25, params.COURT_WIDTH + 0.5)
        self.axis.add_patch(
            Rectangle(
                (EDITOR_STAGING_MIN_X - 0.15, 0.0),
                -EDITOR_STAGING_MIN_X - 0.10,
                params.COURT_LENGTH,
                facecolor="#e7e8ec",
                edgecolor="#777777",
                linestyle="--",
                linewidth=1.2,
                zorder=0,
            )
        )
        self.axis.text(
            EDITOR_STAGING_X,
            params.NET_Y,
            "STAGING",
            color="#666666",
            fontsize=9,
            rotation=90,
            ha="center",
            va="center",
            zorder=1,
        )
        size = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS
        tile_edges_x = np.linspace(0.0, params.COURT_WIDTH, size + 1)
        tile_edges_y = np.linspace(0.0, params.COURT_LENGTH, 2 * size + 1)
        self.axis.vlines(
            tile_edges_x,
            0.0,
            params.COURT_LENGTH,
            colors="white",
            linewidth=0.45,
            alpha=0.22,
            zorder=1,
        )
        self.axis.hlines(
            tile_edges_y,
            0.0,
            params.COURT_LENGTH,
            colors="white",
            linewidth=0.45,
            alpha=0.22,
            zorder=1,
        )
        for team in Team:
            selected_index = self.selected_index if team is self.selected_team else None
            for tile in self.state.blocked_tiles(
                team, self.selections, player_index=selected_index
            ):
                ix, iy = tile
                half_origin = 0.0 if team is Team.A else params.NET_Y
                self.axis.add_patch(
                    Rectangle(
                        (ix * EDITOR_TILE_STEP, half_origin + iy * EDITOR_TILE_STEP),
                        EDITOR_TILE_STEP,
                        EDITOR_TILE_STEP,
                        facecolor=TEAM_COLOURS[team],
                        edgecolor="#42151b",
                        linewidth=0.25,
                        alpha=0.30,
                        zorder=2,
                    )
                )
        for team in Team:
            for index in range(3):
                key = team, index
                assigned = key in self.selections
                position = (
                    interactive_tile_to_position(self.selections[key], team)
                    if assigned
                    else np.array(
                        [EDITOR_STAGING_X, EDITOR_STAGING_Y[team][index]],
                        dtype=np.float64,
                    )
                )
                selected = key == (self.selected_team, self.selected_index)
                self.axis.scatter(
                    [position[0]],
                    [position[1]],
                    s=270 if selected else 185,
                    c=TEAM_COLOURS[team],
                    marker="o" if assigned else "X",
                    edgecolors="#ffe066" if selected else "white",
                    linewidths=3.0 if selected else 1.3,
                    alpha=1.0 if assigned else 0.48,
                    zorder=5,
                )
                self.axis.text(
                    position[0],
                    position[1],
                    f"{team.value}{index + 1}",
                    color="white",
                    weight="bold",
                    ha="center",
                    va="center",
                    zorder=6,
                )
        self.history_text.set_text(self._history_summary())
        self.figure.canvas.draw_idle()

    def _finish(self, _event: object) -> None:
        if not self.state.placements_are_complete_and_legal(self.selections):
            self._set_error("Assign six legal positions before starting the session.")
            return
        self.action = dict(self.selections)
        plt.close(self.figure)

    def show(self) -> dict[tuple[Team, int], PlacementTile] | None:
        plt.show()
        return self.action


@dataclass
class HeatmapAccumulator:
    configuration: InteractiveConfiguration
    x_edges: np.ndarray = field(
        default_factory=lambda: np.linspace(
            -max(params.VIEW_MARGIN, params.ATTACK_TARGET_JITTER),
            params.COURT_WIDTH + max(params.VIEW_MARGIN, params.ATTACK_TARGET_JITTER),
            52,
        )
    )
    y_edges: np.ndarray = field(
        default_factory=lambda: np.linspace(
            -max(params.VIEW_MARGIN, params.ATTACK_TARGET_JITTER),
            params.COURT_LENGTH + max(params.VIEW_MARGIN, params.ATTACK_TARGET_JITTER),
            97,
        )
    )
    position_histograms: dict[str, np.ndarray] = field(init=False)
    position_sums: dict[str, np.ndarray] = field(init=False)
    position_counts: dict[str, int] = field(init=False)
    impact_histogram: np.ndarray = field(init=False)
    coverage: CoverageTracker = field(init=False)

    def __post_init__(self) -> None:
        shape = (len(self.y_edges) - 1, len(self.x_edges) - 1)
        player_ids = [f"{team.value}{index + 1}" for team in Team for index in range(3)]
        self.position_histograms = {
            player_id: np.zeros(shape, dtype=np.int64) for player_id in player_ids
        }
        self.position_sums = {
            player_id: np.zeros(2, dtype=np.float64) for player_id in player_ids
        }
        self.position_counts = {player_id: 0 for player_id in player_ids}
        self.impact_histogram = np.zeros(shape, dtype=np.int64)
        self.coverage = CoverageTracker()

    def add_positions(self, player_id: str, positions: np.ndarray) -> None:
        values = np.asarray(positions, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] < 2 or values.shape[0] == 0:
            return
        finite = np.isfinite(values[:, :2]).all(axis=1)
        xy = values[finite, :2]
        if len(xy) == 0:
            return
        histogram, _, _ = np.histogram2d(
            xy[:, 1], xy[:, 0], bins=(self.y_edges, self.x_edges)
        )
        self.position_histograms[player_id] += histogram.astype(np.int64)
        self.position_sums[player_id] += xy.sum(axis=0)
        self.position_counts[player_id] += len(xy)

    def sample(self, simulation: VolleyballCinema) -> None:
        self.coverage.observe(simulation.players)
        for players in simulation.players.values():
            for player in players:
                self.add_positions(player.player_id, player.position.reshape(1, 2))

    def add_impacts(self, events: list[dict[str, object]]) -> None:
        targets = [
            np.asarray(event["impact"], dtype=np.float64)
            for event in events
            if event["event"] == "point" and "impact" in event
        ]
        if not targets:
            return
        values = np.asarray(targets, dtype=np.float64)
        histogram, _, _ = np.histogram2d(
            values[:, 1], values[:, 0], bins=(self.y_edges, self.x_edges)
        )
        self.impact_histogram += histogram.astype(np.int64)

    def absorb_animated_game(self, simulation: VolleyballCinema) -> None:
        for player_id, trajectory in simulation.player_trajectories.items():
            self.add_positions(player_id, np.asarray(trajectory, dtype=np.float64))
        self.add_impacts(simulation.rally.event_log)
        self.coverage.merge(simulation.coverage)

    def merge(self, other: HeatmapAccumulator) -> None:
        """Merge another interactive run into this accumulator in place."""
        if not np.array_equal(self.x_edges, other.x_edges) or not np.array_equal(
            self.y_edges, other.y_edges
        ):
            raise ValueError("Heat-map grids must match")
        for player_id in self.position_histograms:
            self.position_histograms[player_id] += other.position_histograms[player_id]
            self.position_sums[player_id] += other.position_sums[player_id]
            self.position_counts[player_id] += other.position_counts[player_id]
        self.impact_histogram += other.impact_histogram
        self.coverage.merge(other.coverage)

    def average_position(self, player_id: str) -> np.ndarray:
        count = self.position_counts[player_id]
        if count == 0:
            team = Team(player_id[0])
            index = int(player_id[1]) - 1
            return self.configuration.positions[team][index].copy()
        return self.position_sums[player_id] / count


@dataclass(frozen=True)
class CompletedGame:
    seed: int
    winner: Team
    score: dict[Team, int]
    point_winners: tuple[Team, ...]


@dataclass(frozen=True)
class BestOfResult:
    wins: dict[Team, int]
    winner: Team
    heatmaps: HeatmapAccumulator
    next_seed: int
    games: tuple[CompletedGame, ...]
    game_seeds: tuple[int, ...]


@dataclass(frozen=True)
class TournamentSessionRecord:
    number: int
    placements: dict[Team, tuple[PlacementTile, ...]]
    result: BestOfResult


@dataclass
class TournamentState:
    """State isolated to one best-of-five collection of Best-of-7 sessions."""

    configuration: InteractiveConfiguration
    session_count: int = params.INTERACTIVE_TOURNAMENT_SESSIONS
    game_count: int = params.INTERACTIVE_BEST_OF_GAMES
    histories: dict[Team, list[PlacementTile]] = field(
        default_factory=lambda: {team: [] for team in Team}
    )
    wins: dict[Team, int] = field(
        default_factory=lambda: {team: 0 for team in Team}
    )
    sessions: list[TournamentSessionRecord] = field(default_factory=list)
    pending_placements: dict[Team, tuple[PlacementTile, ...]] | None = None

    mode_name = "Tournament"
    phase_name = "session"
    placement_start_label = f"Start Best of {params.INTERACTIVE_BEST_OF_GAMES}"
    placement_ready_message = (
        "All six positions are legal — start the Best-of-7 session."
    )

    def __post_init__(self) -> None:
        if self.session_count <= 0 or self.session_count % 2 == 0:
            raise ValueError("Tournament session_count must be a positive odd number")
        if self.game_count <= 0 or self.game_count % 2 == 0:
            raise ValueError("Tournament game_count must be a positive odd number")

    @property
    def wins_needed(self) -> int:
        return self.session_count // 2 + 1

    @property
    def is_complete(self) -> bool:
        return max(self.wins.values()) >= self.wins_needed

    @property
    def next_session_number(self) -> int:
        return len(self.sessions) + 1

    def placement_history_lines(self) -> list[str]:
        lines = [
            f"TOURNAMENT  SESSION {self.next_session_number} / {self.session_count}",
            f"BLUE {self.wins[Team.A]} — {self.wins[Team.B]} RED",
            "",
            "Blocked history (tile indices)",
        ]
        for team in Team:
            history = self.histories[team]
            label = team_display_name(team)
            if history:
                chunks = [history[index : index + 3] for index in range(0, len(history), 3)]
                lines.append(f"{label}:")
                lines.extend(
                    f"  S{index + 1}: " + ", ".join(map(str, chunk))
                    for index, chunk in enumerate(chunks)
                )
            else:
                lines.append(f"{label}: none")
        return lines

    def blocked_tiles(
        self,
        team: Team,
        selections: Mapping[tuple[Team, int], PlacementTile] | None = None,
        *,
        player_index: int | None = None,
    ) -> set[PlacementTile]:
        """Return prior, teammate, and mirrored-opponent exclusions."""
        team = Team(team)
        chosen = {} if selections is None else selections
        sources = list(self.histories[team])
        sources.extend(
            tile
            for (selected_team, selected_index), tile in chosen.items()
            if selected_team is team and selected_index != player_index
        )
        blocked = neighbouring_interactive_tiles(sources)
        opponent = Team.B if team is Team.A else Team.A
        mirrored = [
            mirrored_interactive_tile(tile)
            for (selected_team, _selected_index), tile in chosen.items()
            if selected_team is opponent
        ]
        blocked.update(neighbouring_interactive_tiles(mirrored))
        return blocked

    def legal_tiles(
        self,
        team: Team,
        selections: Mapping[tuple[Team, int], PlacementTile] | None = None,
        *,
        player_index: int | None = None,
    ) -> tuple[PlacementTile, ...]:
        size = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS
        blocked = self.blocked_tiles(
            team, selections, player_index=player_index
        )
        return tuple(
            (ix, iy)
            for iy in range(size)
            for ix in range(size)
            if (ix, iy) not in blocked
        )

    def placements_are_complete_and_legal(
        self, selections: Mapping[tuple[Team, int], PlacementTile]
    ) -> bool:
        expected = {(team, index) for team in Team for index in range(3)}
        if set(selections) != expected:
            return False
        return all(
            tile
            in self.legal_tiles(team, selections, player_index=player_index)
            for (team, player_index), tile in selections.items()
        )

    def apply_placements(
        self, selections: Mapping[tuple[Team, int], PlacementTile]
    ) -> None:
        if self.pending_placements is not None:
            raise RuntimeError("Complete the pending Tournament session first")
        if not self.placements_are_complete_and_legal(selections):
            raise ValueError("Tournament placements are incomplete or illegal")
        placements = {
            team: tuple(selections[(team, index)] for index in range(3))
            for team in Team
        }
        for team in Team:
            for index, tile in enumerate(placements[team]):
                self.configuration.positions[team][index] = (
                    interactive_tile_to_position(tile, team)
                )
                assert self.configuration.placed is not None
                self.configuration.placed[team][index] = True
            self.histories[team].extend(placements[team])
        self.pending_placements = placements

    def complete_session(self, result: BestOfResult) -> None:
        if self.pending_placements is None:
            raise RuntimeError("Apply Tournament placements before recording a result")
        self.wins[result.winner] += 1
        self.sessions.append(
            TournamentSessionRecord(
                number=self.next_session_number,
                placements=self.pending_placements,
                result=result,
            )
        )
        self.pending_placements = None


@dataclass(frozen=True)
class KingOfHillRoundRecord:
    number: int
    placements: dict[Team, tuple[PlacementTile, ...]]
    winner: Team
    score: dict[Team, int]


@dataclass
class KingOfHillState:
    """Ongoing animated rounds with streak-accumulating winner blocks."""

    configuration: InteractiveConfiguration
    wins: dict[Team, int] = field(
        default_factory=lambda: {team: 0 for team in Team}
    )
    rounds: list[KingOfHillRoundRecord] = field(default_factory=list)
    blocked_team: Team | None = None
    blocked_positions: tuple[PlacementTile, ...] = ()
    pending_placements: dict[Team, tuple[PlacementTile, ...]] | None = None

    mode_name = "King of the Hill"
    phase_name = "round"
    placement_start_label = (
        f"Play to {params.INTERACTIVE_KING_OF_HILL_TARGET_SCORE}"
    )
    placement_ready_message = (
        "All six positions are legal — start the animated game to 2."
    )

    @property
    def next_session_number(self) -> int:
        return len(self.rounds) + 1

    def placement_history_lines(self) -> list[str]:
        lines = [
            f"KING OF THE HILL  ROUND {self.next_session_number}",
            f"Round wins: BLUE {self.wins[Team.A]} — {self.wins[Team.B]} RED",
            "",
        ]
        if self.blocked_team is None:
            lines.append("Winner blocks: none (opening round)")
        else:
            label = team_display_name(self.blocked_team)
            positions = ", ".join(map(str, self.blocked_positions))
            lines.extend(
                (
                    f"{label} owns the current winning streak.",
                    f"{label} accumulated positions:",
                    f"  {positions}",
                    "  plus a two-tile ring",
                )
            )
        lines.extend(("", "No mirrored-opponent blocking."))
        return lines

    def blocked_tiles(
        self,
        team: Team,
        selections: Mapping[tuple[Team, int], PlacementTile] | None = None,
        *,
        player_index: int | None = None,
    ) -> set[PlacementTile]:
        team = Team(team)
        chosen = {} if selections is None else selections
        blocked: set[PlacementTile] = set()
        if self.blocked_team is team:
            blocked.update(
                neighbouring_interactive_tiles(
                    self.blocked_positions,
                    radius=params.INTERACTIVE_KING_OF_HILL_WINNER_TILE_RADIUS,
                )
            )
        teammate_tiles = [
            tile
            for (selected_team, selected_index), tile in chosen.items()
            if selected_team is team and selected_index != player_index
        ]
        blocked.update(neighbouring_interactive_tiles(teammate_tiles))
        return blocked

    def legal_tiles(
        self,
        team: Team,
        selections: Mapping[tuple[Team, int], PlacementTile] | None = None,
        *,
        player_index: int | None = None,
    ) -> tuple[PlacementTile, ...]:
        size = params.INTERACTIVE_PLACEMENT_TILES_PER_AXIS
        blocked = self.blocked_tiles(team, selections, player_index=player_index)
        return tuple(
            (ix, iy)
            for iy in range(size)
            for ix in range(size)
            if (ix, iy) not in blocked
        )

    def placements_are_complete_and_legal(
        self, selections: Mapping[tuple[Team, int], PlacementTile]
    ) -> bool:
        expected = {(team, index) for team in Team for index in range(3)}
        if set(selections) != expected:
            return False
        return all(
            tile in self.legal_tiles(team, selections, player_index=player_index)
            for (team, player_index), tile in selections.items()
        )

    def apply_placements(
        self, selections: Mapping[tuple[Team, int], PlacementTile]
    ) -> None:
        if self.pending_placements is not None:
            raise RuntimeError("Complete the pending King of the Hill round first")
        if not self.placements_are_complete_and_legal(selections):
            raise ValueError("King of the Hill placements are incomplete or illegal")
        placements = {
            team: tuple(selections[(team, index)] for index in range(3))
            for team in Team
        }
        for team in Team:
            for index, tile in enumerate(placements[team]):
                self.configuration.positions[team][index] = (
                    interactive_tile_to_position(tile, team)
                )
                assert self.configuration.placed is not None
                self.configuration.placed[team][index] = True
        self.pending_placements = placements

    def complete_round(self, score: Mapping[Team, int]) -> KingOfHillRoundRecord:
        if self.pending_placements is None:
            raise RuntimeError("Apply King of the Hill positions before its result")
        copied_score = {team: int(score[team]) for team in Team}
        winner = max(copied_score, key=copied_score.__getitem__)
        self.wins[winner] += 1
        record = KingOfHillRoundRecord(
            number=self.next_session_number,
            placements=self.pending_placements,
            winner=winner,
            score=copied_score,
        )
        self.rounds.append(record)
        if self.blocked_team is winner:
            self.blocked_positions = (
                self.blocked_positions + record.placements[winner]
            )
        else:
            self.blocked_team = winner
            self.blocked_positions = record.placements[winner]
        self.pending_placements = None
        return record


def random_tournament_tile(
    state: TournamentState,
    team: Team,
    player_index: int,
    selections: Mapping[tuple[Team, int], PlacementTile],
) -> PlacementTile | None:
    """Choose uniformly from the same legal set used by manual placement."""
    legal = state.legal_tiles(team, selections, player_index=player_index)
    return None if not legal else secrets.choice(legal)


def tournament_summary(state: TournamentState) -> str:
    if not state.sessions:
        return "Tournament has not started."
    winner = max(state.wins, key=state.wins.__getitem__)
    lines = [
        f"{team_display_name(winner)} WINS THE TOURNAMENT",
        f"Final sessions: BLUE {state.wins[Team.A]} : {state.wins[Team.B]} RED",
        "",
    ]
    for session in state.sessions:
        result = session.result
        blue_tiles = ", ".join(
            f"A{index + 1}={tile}" for index, tile in enumerate(session.placements[Team.A])
        )
        red_tiles = ", ".join(
            f"B{index + 1}={tile}" for index, tile in enumerate(session.placements[Team.B])
        )
        lines.append(
            f"Session {session.number}: {team_display_name(result.winner)} won "
            f"{result.wins[Team.A]}–{result.wins[Team.B]}"
        )
        lines.append(f"  BLUE {blue_tiles}")
        lines.append(f"  RED  {red_tiles}")
    return "\n".join(lines)


def interactive_game_is_complete(
    score: dict[Team, int], target_score: int = params.GAME_TARGET_SCORE
) -> bool:
    """Apply the interactive target-score and two-point-lead rule."""
    return game_score_is_complete(
        score,
        target_score,
        win_by=params.INTERACTIVE_WIN_BY_POINTS,
    )


def run_best_of_games(
    configuration: InteractiveConfiguration,
    first_seed: int | None = None,
    *,
    game_count: int = params.INTERACTIVE_BEST_OF_GAMES,
    target_score: int = params.GAME_TARGET_SCORE,
    game_seeds: Sequence[int] | None = None,
    progress: (
        Callable[[int, int, dict[Team, int], CompletedGame], None] | None
    ) = None,
) -> BestOfResult:
    if game_count <= 0 or game_count % 2 == 0:
        raise ValueError("game_count must be a positive odd number")
    if game_seeds is None:
        if first_seed is None:
            selected_seeds = random_game_seeds(game_count)
        else:
            selected_seeds = tuple(first_seed + index for index in range(game_count))
    else:
        selected_seeds = tuple(int(seed) for seed in game_seeds)
        if len(selected_seeds) != game_count:
            raise ValueError("game_seeds must contain one seed per game")
        if len(set(selected_seeds)) != len(selected_seeds):
            raise ValueError("Interactive game seeds must be distinct")
    heatmaps = HeatmapAccumulator(configuration)
    wins = {Team.A: 0, Team.B: 0}
    games: list[CompletedGame] = []
    wins_needed = game_count // 2 + 1
    for game_index, seed in enumerate(selected_seeds):
        simulation = configuration.create_simulation(seed, record_trajectories=False)
        next_sample = 0.0
        while not interactive_game_is_complete(simulation.rally.score, target_score):
            if simulation.time >= 3_600.0:
                raise RuntimeError("Interactive game exceeded the simulation deadline")
            simulation.step()
            if simulation.time >= next_sample:
                heatmaps.sample(simulation)
                next_sample += params.INTERACTIVE_HEATMAP_SAMPLE_INTERVAL
        winner = max(simulation.rally.score, key=simulation.rally.score.__getitem__)
        wins[winner] += 1
        heatmaps.add_impacts(simulation.rally.event_log)
        game = CompletedGame(
            seed=seed,
            winner=winner,
            score=simulation.rally.score.copy(),
            point_winners=tuple(
                Team(event["winner"])
                for event in simulation.rally.event_log
                if event["event"] == "point"
            ),
        )
        games.append(game)
        if progress is not None:
            progress(game_index + 1, game_count, wins.copy(), game)
        if wins[winner] >= wins_needed:
            break
    winner = Team.A if wins[Team.A] > wins[Team.B] else Team.B
    used_seeds = selected_seeds[: len(games)]
    next_seed = used_seeds[-1] + 1
    return BestOfResult(
        wins,
        winner,
        heatmaps,
        next_seed,
        tuple(games),
        used_seeds,
    )


def _blend_colour(start: str, end: str, amount: float) -> str:
    fraction = float(np.clip(amount, 0.0, 1.0))
    start_rgb = np.asarray(to_rgb(start))
    end_rgb = np.asarray(to_rgb(end))
    return to_hex(start_rgb * (1.0 - fraction) + end_rgb * fraction)


class SeriesScoreboard:
    """Persistent, smoothly updated Best-of-7 presentation scoreboard."""

    def __init__(self, game_count: int) -> None:
        self.game_count = game_count
        self.figure = plt.figure(figsize=(15.0, 8.5), facecolor="#080d1c")
        self.figure.canvas.manager.set_window_title(
            f"Volleyball Cinema — Best of {game_count}"
        )
        self.axis = self.figure.add_axes((0.0, 0.0, 1.0, 1.0))
        self.axis.set_xlim(0.0, 1.0)
        self.axis.set_ylim(0.0, 1.0)
        self.axis.axis("off")
        self.axis.set_facecolor("#080d1c")
        self.base_colours = {
            Team.A: _blend_colour(params.TEAM_A_COLOR, "#07152d", 0.25),
            Team.B: _blend_colour(params.TEAM_B_COLOR, "#2d0710", 0.25),
        }
        panel_bounds = {Team.A: (0.035, 0.09), Team.B: (0.535, 0.09)}
        self.panels: dict[Team, FancyBboxPatch] = {}
        for team, (x, y) in panel_bounds.items():
            shadow = FancyBboxPatch(
                (x + 0.012, y - 0.014),
                0.43,
                0.61,
                boxstyle="round,pad=0.018,rounding_size=0.035",
                facecolor="#02040a",
                edgecolor="none",
                alpha=0.65,
                zorder=1,
            )
            panel = FancyBboxPatch(
                (x, y),
                0.43,
                0.61,
                boxstyle="round,pad=0.018,rounding_size=0.035",
                facecolor=self.base_colours[team],
                edgecolor=_blend_colour(TEAM_COLOURS[team], "white", 0.35),
                linewidth=2.2,
                zorder=2,
            )
            self.axis.add_patch(shadow)
            self.axis.add_patch(panel)
            self.panels[team] = panel

        self.axis.add_patch(
            FancyBboxPatch(
                (0.325, 0.755),
                0.35,
                0.125,
                boxstyle="round,pad=0.012,rounding_size=0.025",
                facecolor="#111a31",
                edgecolor="#566889",
                linewidth=1.5,
                zorder=2,
            )
        )

        self.axis.text(
            0.5,
            0.965,
            f"VOLLEYBALL CINEMA  ·  BEST OF {game_count}",
            color="#f5f7ff",
            fontsize=22,
            weight="bold",
            ha="center",
            va="center",
        )
        self.game_text = self.axis.text(
            0.5, 0.915, "", color="#b8c4df", fontsize=13, ha="center", va="center"
        )
        self.seed_text = self.axis.text(
            0.5, 0.035, "", color="#60708f", fontsize=8, ha="center", va="center"
        )
        self.status_text = self.axis.text(
            0.5,
            0.48,
            "READY",
            color="#f7d75c",
            fontsize=14,
            weight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        self.series_text = self.axis.text(
            0.5,
            0.815,
            "BLUE  0   —   0  RED",
            color="white",
            fontsize=17,
            weight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        self.axis.text(
            0.5,
            0.855,
            "SERIES STANDING",
            color="#9faccc",
            fontsize=9,
            weight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        self.axis.add_patch(
            Circle(
                (0.5, 0.645),
                0.047,
                facecolor="#111a31",
                edgecolor="#c7d0e8",
                linewidth=1.8,
                zorder=4,
            )
        )
        self.axis.text(
            0.5,
            0.645,
            "VS",
            color="#e8ecf7",
            fontsize=12,
            weight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        self.score_texts = {
            Team.A: self.axis.text(
                0.255,
                0.37,
                "0",
                color="white",
                fontsize=92,
                weight="bold",
                ha="center",
                va="center",
                zorder=5,
            ),
            Team.B: self.axis.text(
                0.755,
                0.37,
                "0",
                color="white",
                fontsize=92,
                weight="bold",
                ha="center",
                va="center",
                zorder=5,
            ),
        }
        for team, x, label in ((Team.A, 0.255, "BLUE"), (Team.B, 0.755, "RED")):
            self.axis.text(
                x,
                0.62,
                label,
                color="white",
                fontsize=25,
                weight="bold",
                ha="center",
                va="center",
                zorder=5,
            )
            self.axis.text(
                x,
                0.54,
                "CURRENT GAME POINTS",
                color="#dfe6f7",
                fontsize=10.5,
                ha="center",
                va="center",
                zorder=5,
            )
        self.game_pips: list[Circle] = []
        self.axis.text(
            0.405,
            0.778,
            "WON GAMES",
            color="#8f9cbb",
            fontsize=7.5,
            weight="bold",
            ha="right",
            va="center",
            zorder=5,
        )
        spacing = 0.025
        start_x = 0.43
        for index in range(game_count):
            pip = Circle(
                (start_x + spacing * index, 0.778),
                0.0075,
                facecolor="#1c2742",
                edgecolor="#6b7897",
                linewidth=1.0,
                zorder=4,
            )
            self.axis.add_patch(pip)
            self.game_pips.append(pip)
        plt.show(block=False)
        self._flush(0.0)

    def _flush(self, pause: float) -> None:
        if not plt.fignum_exists(self.figure.number):
            return
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        if pause > 0.0:
            plt.pause(pause)

    def _pulse(
        self,
        team: Team,
        duration: float,
        *,
        strength: float,
        score_bounce: bool,
    ) -> None:
        if duration <= 0.0:
            return
        frames = max(1, ceil(duration * params.INTERACTIVE_SCOREBOARD_FPS))
        started = perf_counter()
        for frame in range(frames):
            wave = sin(pi * (frame + 1) / frames)
            self.panels[team].set_facecolor(
                _blend_colour(self.base_colours[team], "white", strength * wave)
            )
            self.panels[team].set_linewidth(2.2 + 3.0 * wave)
            if score_bounce:
                self.score_texts[team].set_fontsize(92 + 12 * wave)
            self._flush(0.0)
            frame_deadline = started + duration * (frame + 1) / frames
            remaining = frame_deadline - perf_counter()
            if remaining > 0.0:
                plt.pause(remaining)
        self.panels[team].set_facecolor(self.base_colours[team])
        self.panels[team].set_linewidth(2.2)
        self.score_texts[team].set_fontsize(92)

    def show_waiting(self, game_number: int, total: int) -> None:
        self.game_text.set_text(f"GAME {game_number} OF {total}")
        self.status_text.set_text("SIMULATING THE NEXT GAME…")
        self._flush(0.0)

    def animate_game(
        self,
        completed: int,
        total: int,
        wins: dict[Team, int],
        game: CompletedGame,
        *,
        point_interval: float = params.INTERACTIVE_SCORE_POINT_INTERVAL,
        win_duration: float = params.INTERACTIVE_WIN_ANIMATION_DURATION,
    ) -> None:
        game_score = {Team.A: 0, Team.B: 0}
        previous_wins = wins.copy()
        previous_wins[game.winner] -= 1
        self.game_text.set_text(
            f"GAME {completed} OF {total}  ·  POINT-BY-POINT SCORE REPLAY"
        )
        self.seed_text.set_text(f"random seed  {game.seed}")
        self.series_text.set_text(
            f"BLUE  {previous_wins[Team.A]}   —   {previous_wins[Team.B]}  RED"
        )
        self.status_text.set_text("REPLAYING SCORED POINTS")
        for team in Team:
            self.score_texts[team].set_text("0")
        self._flush(0.0)

        for point_winner in game.point_winners:
            game_score[point_winner] += 1
            self.score_texts[point_winner].set_text(str(game_score[point_winner]))
            self._pulse(
                point_winner,
                point_interval,
                strength=0.16,
                score_bounce=True,
            )
        for team in Team:
            self.score_texts[team].set_text(str(game.score[team]))
        self.series_text.set_text(f"BLUE  {wins[Team.A]}   —   {wins[Team.B]}  RED")
        self.game_pips[completed - 1].set_facecolor(TEAM_COLOURS[game.winner])
        self.game_pips[completed - 1].set_edgecolor("#f7e27a")
        winner_label = "BLUE" if game.winner is Team.A else "RED"
        self.status_text.set_text(f"{winner_label} WINS GAME {completed}")
        self._pulse(
            game.winner,
            win_duration,
            strength=0.34,
            score_bounce=False,
        )
        self._flush(0.0)

    def animate_series_winner(
        self,
        winner: Team,
        wins: dict[Team, int],
        *,
        duration: float = params.INTERACTIVE_SERIES_CELEBRATION_DURATION,
    ) -> None:
        label = "BLUE" if winner is Team.A else "RED"
        loser = Team.B if winner is Team.A else Team.A
        self.game_text.set_text(
            f"SERIES COMPLETE  ·  {sum(wins.values())} GAMES PLAYED"
        )
        self.series_text.set_text(f"BLUE  {wins[Team.A]}   —   {wins[Team.B]}  RED")
        self.status_text.set_text("CHAMPIONSHIP DECIDED")
        self.panels[loser].set_alpha(0.72)
        banner = FancyBboxPatch(
            (0.30, 0.36),
            0.40,
            0.18,
            boxstyle="round,pad=0.018,rounding_size=0.035",
            facecolor="#0d152a",
            edgecolor="#ffd85a",
            linewidth=3.0,
            zorder=13,
        )
        self.axis.add_patch(banner)
        self.axis.text(
            0.5,
            0.505,
            "★  SERIES CHAMPIONS  ★",
            color="#ffd85a",
            fontsize=13,
            weight="bold",
            ha="center",
            va="center",
            zorder=14,
        )
        self.celebration_text = self.axis.text(
            0.5,
            0.445,
            f"{label} WINS!",
            color="white",
            fontsize=29,
            weight="bold",
            ha="center",
            va="center",
            zorder=14,
        )
        self.axis.text(
            0.5,
            0.395,
            f"FINAL SERIES  {wins[Team.A]} — {wins[Team.B]}",
            color="#cbd5ee",
            fontsize=10,
            weight="bold",
            ha="center",
            va="center",
            zorder=14,
        )

        rng = np.random.default_rng(731 if winner is Team.A else 947)
        confetti_count = 72
        confetti_positions = np.column_stack(
            (
                rng.uniform(0.03, 0.97, confetti_count),
                rng.uniform(0.72, 1.25, confetti_count),
            )
        )
        fall_speeds = rng.uniform(0.20, 0.48, confetti_count)
        drift_speeds = rng.uniform(-0.07, 0.07, confetti_count)
        celebration_colours = np.array(
            [TEAM_COLOURS[winner], "#ffd85a", "#ffffff", "#8fe3ff"]
        )
        confetti = self.axis.scatter(
            confetti_positions[:, 0],
            confetti_positions[:, 1],
            s=rng.uniform(18.0, 55.0, confetti_count),
            c=celebration_colours[np.arange(confetti_count) % 4],
            marker="s",
            edgecolors="none",
            alpha=0.92,
            zorder=12,
            clip_on=True,
        )
        self._flush(0.0)
        if duration <= 0.0:
            return

        frames = max(1, ceil(duration * params.INTERACTIVE_SCOREBOARD_FPS))
        started = perf_counter()
        for frame in range(frames):
            elapsed_step = duration / frames
            confetti_positions[:, 1] -= fall_speeds * elapsed_step
            confetti_positions[:, 0] += drift_speeds * elapsed_step
            below = confetti_positions[:, 1] < 0.02
            confetti_positions[below, 1] = 1.04
            confetti_positions[:, 0] %= 1.0
            confetti.set_offsets(confetti_positions)

            cycle = 0.5 + 0.5 * sin(2.0 * pi * 3.0 * (frame + 1) / frames)
            self.panels[winner].set_facecolor(
                _blend_colour(self.base_colours[winner], "#ffd85a", 0.12 + 0.22 * cycle)
            )
            self.panels[winner].set_edgecolor("#ffd85a")
            self.panels[winner].set_linewidth(3.0 + 3.0 * cycle)
            banner.set_linewidth(2.5 + 2.5 * cycle)
            self.celebration_text.set_fontsize(29 + 4 * cycle)
            self._flush(0.0)
            frame_deadline = started + duration * (frame + 1) / frames
            remaining = frame_deadline - perf_counter()
            if remaining > 0.0:
                plt.pause(remaining)
        self.status_text.set_text(f"{label} WINS THE BEST-OF-{self.game_count} SERIES")
        self._flush(0.0)

    def close(self) -> None:
        plt.close(self.figure)


class ResultScreen:
    def __init__(self, summary: str) -> None:
        self.action: str | None = None
        self.figure = plt.figure(figsize=(9.0, 5.0))
        self.figure.canvas.manager.set_window_title("Volleyball Cinema — result")
        self.figure.text(0.5, 0.72, summary, ha="center", va="center", fontsize=18)
        actions = (
            ("new_game", "New game"),
            ("positions", "Position heat map"),
            ("impacts", "Ball-impact heat map"),
        )
        self.buttons: list[Button] = []
        for index, (action, label) in enumerate(actions):
            axis = self.figure.add_axes((0.08 + index * 0.31, 0.17, 0.26, 0.12))
            button = Button(axis, label)
            button.on_clicked(lambda _event, selected=action: self._finish(selected))
            self.buttons.append(button)

    def _finish(self, action: str) -> None:
        self.action = action
        plt.close(self.figure)

    def show(self) -> str | None:
        plt.show()
        return self.action


class TournamentResultScreen:
    """Session/final summary with access to the existing analysis views."""

    def __init__(
        self,
        summary: str,
        *,
        final: bool,
        mode_name: str = "Tournament",
        ongoing: bool = False,
    ) -> None:
        self.action: str | None = None
        self.figure = plt.figure(figsize=(11.5, 7.2))
        self.figure.canvas.manager.set_window_title(
            f"Volleyball Cinema — {mode_name} result"
        )
        self.figure.text(
            0.5,
            0.58,
            summary,
            ha="center",
            va="center",
            fontsize=11 if final else 15,
            family="monospace" if final else "sans-serif",
            linespacing=1.25,
        )
        actions = [
            (("new_game", "New game") if final else ("continue", "Next positions")),
            ("positions", "Position heat map"),
            ("impacts", "Ball-impact heat map"),
        ]
        if ongoing:
            actions.insert(1, ("new_game", "Exit to setup"))
        self.buttons: list[Button] = []
        button_width = 0.20 if len(actions) == 4 else 0.26
        button_start = 0.045 if len(actions) == 4 else 0.08
        button_step = 0.235 if len(actions) == 4 else 0.31
        for index, (action, label) in enumerate(actions):
            axis = self.figure.add_axes(
                (button_start + index * button_step, 0.07, button_width, 0.10)
            )
            button = Button(axis, label)
            button.on_clicked(lambda _event, selected=action: self._finish(selected))
            self.buttons.append(button)

    def _finish(self, action: str) -> None:
        self.action = action
        plt.close(self.figure)

    def show(self) -> str | None:
        plt.show()
        return self.action


def draw_coverage_summary(axis: Axes, coverage: CoverageTracker) -> None:
    """Draw average one-second movement-plus-reach coverage values."""
    reports = {team: coverage.report(team) for team in Team}
    teams = (Team.A, Team.B)
    values = [reports[team]["average_covered_area_m2"] for team in teams]
    bars = axis.bar(
        ("BLUE", "RED"),
        values,
        color=[TEAM_COLOURS[team] for team in teams],
        alpha=0.78,
        edgecolor="white",
        linewidth=1.0,
        width=0.58,
    )
    court_area = float(reports[Team.A]["court_area_m2"])
    for team, bar in zip(teams, bars, strict=True):
        report = reports[team]
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + court_area * 0.025,
            f"{report['average_covered_area_m2']:.2f} m²\n"
            f"{report['average_coverage_fraction']:.1%}",
            ha="center",
            va="bottom",
            fontsize=13,
            weight="bold",
        )
    axis.set_title(
        "Average tactical area covered at any moment\n"
        "1-second directional movement envelope + maximum reach",
        weight="bold",
    )
    axis.set_ylabel("Average covered area [m²]")
    axis.set_ylim(0.0, court_area * 1.12)
    axis.grid(axis="y", alpha=0.25)
    blue = reports[Team.A]
    red = reports[Team.B]
    advantage = blue["average_covered_area_m2"] - red["average_covered_area_m2"]
    leader = (
        "equal coverage"
        if abs(advantage) < 0.005
        else (
            f"BLUE +{advantage:.2f} m²"
            if advantage > 0.0
            else f"RED +{-advantage:.2f} m²"
        )
    )
    axis.text(
        0.5,
        0.02,
        f"Coverage advantage: {leader}",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=11,
        weight="bold",
    )


def show_position_heatmap(data: HeatmapAccumulator) -> Figure:
    figure, (axis, coverage_axis) = plt.subplots(
        1, 2, figsize=(15.5, 9.0), gridspec_kw={"width_ratios": (0.85, 1.15)}
    )
    profile_title = (
        "1-second movement + reach"
        if data.configuration.show_total_profile
        else "maximum reach"
    )
    configure_court(
        axis, title=f"Player position density, averages, and {profile_title}"
    )
    density = sum(data.position_histograms.values())
    image = axis.imshow(
        np.log1p(density),
        origin="lower",
        extent=(
            data.x_edges[0],
            data.x_edges[-1],
            data.y_edges[0],
            data.y_edges[-1],
        ),
        cmap="magma",
        alpha=0.70,
        aspect="equal",
        zorder=1,
    )
    axis.set_xlim(data.x_edges[0], data.x_edges[-1])
    axis.set_ylim(data.y_edges[0], data.y_edges[-1])
    figure.colorbar(image, ax=axis, label="log(1 + position samples)")
    for team in Team:
        for index, profile in enumerate(data.configuration.profiles[team]):
            player_id = f"{team.value}{index + 1}"
            average = data.average_position(player_id)
            _, maximum_reach = reach_bounds(profile)
            axis.add_patch(
                player_profile_patch(
                    average,
                    team,
                    maximum_reach,
                    total_profile=data.configuration.show_total_profile,
                    fill=False,
                    edgecolor=TEAM_COLOURS[team],
                    linewidth=2.0,
                    zorder=5,
                )
            )
            axis.scatter(
                [average[0]], [average[1]], c=TEAM_COLOURS[team], s=100, zorder=6
            )
            axis.text(
                average[0],
                average[1],
                player_id,
                color="white",
                weight="bold",
                ha="center",
                va="center",
                zorder=7,
            )
    draw_coverage_summary(coverage_axis, data.coverage)
    figure.tight_layout()
    plt.show()
    return figure


def show_ball_impact_heatmap(data: HeatmapAccumulator) -> Figure:
    figure, axis = plt.subplots(figsize=(8.0, 9.0))
    configure_court(
        axis, title="Scoring-impact density and configured default positions"
    )
    image = axis.imshow(
        np.log1p(data.impact_histogram),
        origin="lower",
        extent=(
            data.x_edges[0],
            data.x_edges[-1],
            data.y_edges[0],
            data.y_edges[-1],
        ),
        cmap="viridis",
        alpha=0.78,
        aspect="equal",
        zorder=1,
    )
    axis.set_xlim(data.x_edges[0], data.x_edges[-1])
    axis.set_ylim(data.y_edges[0], data.y_edges[-1])
    figure.colorbar(image, ax=axis, label="log(1 + scoring impacts)")
    for team in Team:
        for index, position in enumerate(data.configuration.positions[team]):
            axis.scatter(
                [position[0]],
                [position[1]],
                marker="X",
                c=TEAM_COLOURS[team],
                edgecolors="white",
                s=130,
                zorder=6,
            )
            axis.text(
                position[0] + 0.18,
                position[1] + 0.18,
                f"{team.value}{index + 1}",
                weight="bold",
                zorder=7,
            )
    plt.show()
    return figure


def _best_of_with_progress(
    configuration: InteractiveConfiguration,
    used_game_seeds: set[int],
    *,
    game_count: int = params.INTERACTIVE_BEST_OF_GAMES,
) -> BestOfResult:
    scoreboard = SeriesScoreboard(game_count)
    game_seeds = random_game_seeds(game_count, exclude=used_game_seeds)
    scoreboard.show_waiting(1, game_count)

    def update(
        completed: int,
        total: int,
        wins: dict[Team, int],
        game: CompletedGame,
    ) -> None:
        scoreboard.animate_game(completed, total, wins, game)
        if completed < total:
            scoreboard.show_waiting(completed + 1, total)

    result = run_best_of_games(
        configuration,
        game_count=game_count,
        game_seeds=game_seeds,
        progress=update,
    )
    used_game_seeds.update(result.game_seeds)
    scoreboard.animate_series_winner(result.winner, result.wins)
    scoreboard.close()
    return result


def _session_summary(state: TournamentState) -> str:
    session = state.sessions[-1]
    result = session.result
    lines = [
        f"SESSION {session.number} COMPLETE",
        f"{team_display_name(result.winner)} wins the Best-of-{state.game_count} "
        f"{result.wins[Team.A]} : {result.wins[Team.B]}",
        f"Tournament: BLUE {state.wins[Team.A]} : {state.wins[Team.B]} RED",
        "",
    ]
    for team in Team:
        tiles = ", ".join(
            f"{team.value}{index + 1}={tile}"
            for index, tile in enumerate(session.placements[team])
        )
        lines.append(f"{team_display_name(team)} positions: {tiles}")
    return "\n".join(lines)


def run_tournament(
    configuration: InteractiveConfiguration, used_game_seeds: set[int]
) -> bool:
    """Run a complete Tournament; return whether the user requested a new game."""
    state = TournamentState(configuration)
    combined_heatmaps = HeatmapAccumulator(configuration)
    while not state.is_complete:
        selections = TournamentPlacementScreen(state).show()
        if selections is None:
            return False
        state.apply_placements(selections)
        result = _best_of_with_progress(
            configuration,
            used_game_seeds,
            game_count=state.game_count,
        )
        state.complete_session(result)
        combined_heatmaps.merge(result.heatmaps)
        if state.is_complete:
            break
        while True:
            action = TournamentResultScreen(
                _session_summary(state), final=False
            ).show()
            if action is None:
                return False
            if action == "continue":
                break
            if action == "positions":
                show_position_heatmap(result.heatmaps)
            elif action == "impacts":
                show_ball_impact_heatmap(result.heatmaps)

    while True:
        action = TournamentResultScreen(tournament_summary(state), final=True).show()
        if action is None:
            return False
        if action == "new_game":
            return True
        if action == "positions":
            show_position_heatmap(combined_heatmaps)
        elif action == "impacts":
            show_ball_impact_heatmap(combined_heatmaps)


def _king_of_hill_summary(
    state: KingOfHillState, record: KingOfHillRoundRecord
) -> str:
    streak = 0
    for previous in reversed(state.rounds):
        if previous.winner is not record.winner:
            break
        streak += 1
    return (
        f"KING OF THE HILL — ROUND {record.number}\n"
        f"{team_display_name(record.winner)} wins "
        f"{record.score[Team.A]} : {record.score[Team.B]}\n"
        f"Round wins: BLUE {state.wins[Team.A]} : {state.wins[Team.B]} RED\n"
        f"{team_display_name(record.winner)} winning streak: {streak}\n\n"
        f"Next round blocks {len(state.blocked_positions)} winning positions\n"
        f"plus their two-tile rings. No mirror blocking."
    )


def run_king_of_the_hill(
    configuration: InteractiveConfiguration, used_game_seeds: set[int]
) -> bool:
    """Run animated games to two until the user returns to setup."""
    state = KingOfHillState(configuration)
    while True:
        selections = TournamentPlacementScreen(state).show()
        if selections is None:
            return False
        state.apply_placements(selections)
        game_seed = random_game_seeds(1, exclude=used_game_seeds)[0]
        used_game_seeds.add(game_seed)
        simulation = configuration.create_simulation(
            game_seed, record_trajectories=True
        )
        renderer = CinemaRenderer(simulation)
        renderer.show_game(
            params.INTERACTIVE_KING_OF_HILL_TARGET_SCORE,
            win_by=1,
        )
        if not game_score_is_complete(
            simulation.rally.score,
            params.INTERACTIVE_KING_OF_HILL_TARGET_SCORE,
            win_by=1,
        ):
            return False
        heatmaps = HeatmapAccumulator(configuration)
        heatmaps.absorb_animated_game(simulation)
        record = state.complete_round(simulation.rally.score)
        while True:
            action = TournamentResultScreen(
                _king_of_hill_summary(state, record),
                final=False,
                mode_name=state.mode_name,
                ongoing=True,
            ).show()
            if action is None:
                return False
            if action == "continue":
                break
            if action == "new_game":
                return True
            if action == "positions":
                show_position_heatmap(heatmaps)
            elif action == "impacts":
                show_ball_impact_heatmap(heatmaps)


def run_interactive(
    *, show_total_profile: bool = False, smart_defence: bool = False
) -> None:
    """Run the complete configuration → games → result/heat-map loop."""
    configuration = InteractiveConfiguration.staged(
        show_total_profile=show_total_profile,
        smart_defence=smart_defence,
    )
    used_game_seeds: set[int] = set()
    while True:
        action = ConfigurationScreen(configuration).show()
        if action is None:
            return
        if action == "king_of_the_hill":
            if not run_king_of_the_hill(configuration, used_game_seeds):
                return
            configuration = InteractiveConfiguration.staged(
                show_total_profile=show_total_profile,
                smart_defence=smart_defence,
            )
            continue
        if action == "tournament":
            if not run_tournament(configuration, used_game_seeds):
                return
            configuration = InteractiveConfiguration.staged(
                show_total_profile=show_total_profile,
                smart_defence=smart_defence,
            )
            continue
        if action == "animate":
            game_seed = random_game_seeds(1, exclude=used_game_seeds)[0]
            used_game_seeds.add(game_seed)
            simulation = configuration.create_simulation(
                game_seed, record_trajectories=True
            )
            renderer = CinemaRenderer(simulation)
            renderer.show_game(
                params.GAME_TARGET_SCORE,
                win_by=params.INTERACTIVE_WIN_BY_POINTS,
            )
            if not interactive_game_is_complete(simulation.rally.score):
                continue
            heatmaps = HeatmapAccumulator(configuration)
            heatmaps.absorb_animated_game(simulation)
            winner = max(simulation.rally.score, key=simulation.rally.score.__getitem__)
            summary = (
                f"{winner.value} wins\n"
                f"BLUE {simulation.rally.score[Team.A]} : "
                f"{simulation.rally.score[Team.B]} RED"
            )
        else:
            result = _best_of_with_progress(configuration, used_game_seeds)
            heatmaps = result.heatmaps
            summary = (
                f"{result.winner.value} wins the "
                f"{params.INTERACTIVE_BEST_OF_GAMES}-game series\n"
                f"BLUE {result.wins[Team.A]} : {result.wins[Team.B]} RED"
            )

        while True:
            result_action = ResultScreen(summary).show()
            if result_action is None:
                return
            if result_action == "new_game":
                configuration = InteractiveConfiguration.staged(
                    show_total_profile=show_total_profile,
                    smart_defence=smart_defence,
                )
                break
            if result_action == "positions":
                show_position_heatmap(heatmaps)
            elif result_action == "impacts":
                show_ball_impact_heatmap(heatmaps)
