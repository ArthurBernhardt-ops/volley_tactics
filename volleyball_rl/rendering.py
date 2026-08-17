"""Matplotlib diagnostics for the two distinct directional envelopes."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from volleyball_rl import params
from volleyball_rl.ball_actions import (
    DirectionalReachProfile,
    attack_profile_from_params,
    clip_target_to_reachable,
    directional_reach,
    pass_profile_from_params,
)
from volleyball_rl.geometry import Team, local_direction_from_angle
from volleyball_rl.player import Player, PlayerCapabilities, directional_velocity_limit
from volleyball_rl.policies.base import team_local_position_to_global
from volleyball_rl.prediction import predict_ball_contact


def _angles() -> NDArray[np.float64]:
    return np.linspace(-180.0, 180.0, 721)


def _local_outline(
    radii: NDArray[np.float64], angles: NDArray[np.float64]
) -> NDArray[np.float64]:
    radians = np.radians(angles)
    return np.column_stack((radii * np.sin(radians), radii * np.cos(radians)))


def _movement_radii(angles: NDArray[np.float64]) -> NDArray[np.float64]:
    capabilities = PlayerCapabilities()
    return np.array(
        [
            directional_velocity_limit(local_direction_from_angle(angle), capabilities)
            for angle in angles
        ]
    )


def _reach_radii(
    angles: NDArray[np.float64], profile: DirectionalReachProfile
) -> NDArray[np.float64]:
    return np.array([directional_reach(angle, profile) for angle in angles])


def _annotate_control_points(
    axis: plt.Axes,
    profile: DirectionalReachProfile,
    radius_function: object,
) -> None:
    angles = [
        0.0,
        profile.forward_full_angle_deg,
        profile.lateral_reference_angle_deg,
        profile.backward_angle_deg,
    ]
    for angle in angles:
        radius = float(radius_function(angle))  # type: ignore[operator]
        point = local_direction_from_angle(angle) * radius
        axis.scatter(point[0], point[1], color="black", s=18, zorder=3)
        axis.annotate(
            f"{angle:g}°\n{radius:.2f}",
            point,
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )


def _plot_single_outline(
    outline: NDArray[np.float64], title: str, color: str, unit_label: str
) -> tuple[plt.Figure, plt.Axes]:
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.plot(outline[:, 0], outline[:, 1], color=color, linewidth=2)
    axis.axhline(0.0, color="0.8", linewidth=0.8)
    axis.axvline(0.0, color="0.8", linewidth=0.8)
    axis.scatter([0.0], [0.0], color="black", marker="o", label="player")
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel(f"local lateral ({unit_label})")
    axis.set_ylabel(f"local forward ({unit_label})")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    return figure, axis


def movement_figure() -> plt.Figure:
    """Plot the asymmetric half-ellipse velocity envelope."""
    angles = _angles()
    radii = _movement_radii(angles)
    figure, axis = _plot_single_outline(
        _local_outline(radii, angles),
        "Movement velocity envelope (asymmetric directional ellipse)",
        "tab:blue",
        "speed",
    )
    capabilities = PlayerCapabilities()
    for angle in (0.0, 30.0, 90.0, 180.0):
        radius = directional_velocity_limit(
            local_direction_from_angle(angle), capabilities
        )
        point = local_direction_from_angle(angle) * radius
        axis.scatter(point[0], point[1], color="black", s=18)
        axis.annotate(
            f"{angle:g}°\n{radius:.2f}",
            point,
            xytext=(5, 5),
            textcoords="offset points",
        )
    return figure


def reach_figure(
    profile: DirectionalReachProfile, action_name: str, color: str
) -> plt.Figure:
    """Plot one piecewise angular ball-action reach envelope."""
    angles = _angles()
    radii = _reach_radii(angles, profile)
    figure, axis = _plot_single_outline(
        _local_outline(radii, angles),
        f"{action_name.title()} directional reach envelope",
        color,
        "court distance",
    )
    _annotate_control_points(
        axis, profile, lambda angle: directional_reach(angle, profile)
    )
    return figure


def combined_court_figure() -> plt.Figure:
    """Plot court-clipped movement, pass, and attack outlines around one player."""
    figure, axis = plt.subplots(figsize=(8, 10))
    axis.add_patch(
        plt.Rectangle(
            (0.0, 0.0),
            params.COURT_WIDTH,
            params.COURT_LENGTH,
            fill=False,
            linewidth=2,
            color="black",
        )
    )
    axis.axhline(params.NET_Y, color="black", linewidth=2, linestyle="--", label="net")
    player = Player(
        "debug_player",
        Team.A,
        np.array([params.COURT_WIDTH / 2.0, params.HALF_COURT_LENGTH / 2.0]),
    )
    angles = _angles()

    movement_local = _local_outline(_movement_radii(angles), angles)
    movement_global = np.array(
        [player.position + player.local_to_global(vector) for vector in movement_local]
    )
    axis.plot(
        movement_global[:, 0],
        movement_global[:, 1],
        color="tab:blue",
        linewidth=2,
        label="movement velocity (1 time unit)",
    )

    for action_type, profile, color, linestyle in (
        ("pass", pass_profile_from_params(), "tab:green", "-"),
        ("attack", attack_profile_from_params(), "tab:red", "--"),
    ):
        raw_local = _local_outline(_reach_radii(angles, profile), angles)
        targets = np.array(
            [
                clip_target_to_reachable(
                    player,
                    player.position + player.local_to_global(vector),
                    action_type,  # type: ignore[arg-type]
                )
                for vector in raw_local
            ]
        )
        axis.plot(
            targets[:, 0],
            targets[:, 1],
            color=color,
            linestyle=linestyle,
            linewidth=2,
            label=f"{action_type} reach (court-clipped)",
        )

    axis.scatter(*player.position, color="black", s=45, zorder=4, label="Team A player")
    profile = pass_profile_from_params()
    for angle in (
        0.0,
        profile.forward_full_angle_deg,
        profile.lateral_reference_angle_deg,
        profile.backward_angle_deg,
    ):
        direction = player.local_to_global(local_direction_from_angle(angle))
        endpoint = player.position + direction * 1.2
        axis.annotate(f"{angle:g}°", endpoint, fontsize=9)

    axis.set_xlim(-0.5, params.COURT_WIDTH + 0.5)
    axis.set_ylim(-0.5, params.COURT_LENGTH + 0.5)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("global x (court width)")
    axis.set_ylabel("global y (court length)")
    axis.set_title("Combined court view of directional envelopes")
    axis.legend(loc="upper right", fontsize=8)
    axis.grid(alpha=0.2)
    return figure


def generate_diagnostic_plots(
    output_directory: str | Path = "outputs/debug",
    *,
    show: bool = False,
) -> dict[str, Path]:
    """Generate all diagnostics and optionally show them interactively."""
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    figures = {
        "movement": movement_figure(),
        "pass": reach_figure(pass_profile_from_params(), "pass", "tab:green"),
        "attack": reach_figure(attack_profile_from_params(), "attack", "tab:red"),
        "combined": combined_court_figure(),
    }
    paths: dict[str, Path] = {}
    for name, figure in figures.items():
        path = output_path / f"{name}_directional_envelope.png"
        figure.savefig(path, dpi=160, bbox_inches="tight")
        paths[name] = path
    if show:
        plt.show()
    else:
        for figure in figures.values():
            plt.close(figure)
    return paths


class PygameRenderer:
    """Decoupled top-down diagnostic renderer; physics never depends on it."""

    def __init__(self, *, pixels_per_unit: int = 42, fps: int = 60) -> None:
        try:
            import pygame
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError("pygame is required for --render human") from exc

        self.pygame = pygame
        self.scale = int(pixels_per_unit)
        self.margin = 36
        self.panel_width = 260
        self.fps = int(fps)
        self.width = (
            int(params.COURT_WIDTH * self.scale) + 2 * self.margin + self.panel_width
        )
        self.height = int(params.COURT_LENGTH * self.scale) + 2 * self.margin
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Volleyball 3v3 tactical diagnostics")
        # The bundled default font avoids host fontconfig requirements on HPC nodes.
        self.font = pygame.font.Font(None, 22)
        self.small_font = pygame.font.Font(None, 18)
        self.clock = pygame.time.Clock()
        self.paused = False
        self.single_step = False
        self.reset_requested = False
        self.quit_requested = False
        self.show_movement = False
        self.show_pass = False
        self.show_attack = False
        self.show_tactical = False
        self.show_velocity = False
        self.trajectory: deque[tuple[int, int]] = deque(maxlen=180)
        self._last_cycle = -1

    def _point(self, position: np.ndarray) -> tuple[int, int]:
        x = self.margin + float(position[0]) * self.scale
        y = self.margin + (params.COURT_LENGTH - float(position[1])) * self.scale
        return (round(x), round(y))

    def poll(self) -> bool:
        pygame = self.pygame
        self.single_step = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_requested = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_RIGHT:
                    self.single_step = True
                elif event.key == pygame.K_r:
                    self.reset_requested = True
                    self.trajectory.clear()
                elif event.key == pygame.K_m:
                    self.show_movement = not self.show_movement
                elif event.key == pygame.K_p:
                    self.show_pass = not self.show_pass
                elif event.key == pygame.K_a:
                    self.show_attack = not self.show_attack
                elif event.key == pygame.K_t:
                    self.show_tactical = not self.show_tactical
                elif event.key == pygame.K_v:
                    self.show_velocity = not self.show_velocity
        self.clock.tick(self.fps)
        return not self.paused or self.single_step

    def _polyline(self, points: list[np.ndarray], color: tuple[int, int, int]) -> None:
        if len(points) >= 2:
            self.pygame.draw.lines(
                self.screen, color, True, [self._point(point) for point in points], 1
            )

    def _draw_envelopes(self, player: Player) -> None:
        angles = np.linspace(-180.0, 180.0, 73)
        if self.show_movement:
            points = [
                player.position
                + player.local_to_global(local_direction_from_angle(angle))
                * directional_velocity_limit(
                    local_direction_from_angle(angle), player.capabilities
                )
                for angle in angles
            ]
            self._polyline(points, (80, 135, 220))
        for enabled, action_type, color in (
            (self.show_pass, "pass", (65, 175, 105)),
            (self.show_attack, "attack", (220, 80, 80)),
        ):
            if enabled:
                points = [
                    clip_target_to_reachable(
                        player,
                        player.position
                        + player.local_to_global(local_direction_from_angle(angle))
                        * params.MAX_COURT_REACH,
                        action_type,  # type: ignore[arg-type]
                    )
                    for angle in angles
                ]
                self._polyline(points, color)

    def _text(self, value: str, x: int, y: int, *, small: bool = False) -> None:
        font = self.small_font if small else self.font
        self.screen.blit(font.render(value, True, (25, 25, 25)), (x, y))

    def draw(
        self,
        env: Any,
        tactical_targets: dict[Team, tuple[np.ndarray, ...]],
    ) -> None:
        pygame = self.pygame
        self.screen.fill((244, 239, 220))
        court_rect = pygame.Rect(
            self.margin,
            self.margin,
            round(params.COURT_WIDTH * self.scale),
            round(params.COURT_LENGTH * self.scale),
        )
        pygame.draw.rect(self.screen, (225, 174, 105), court_rect)
        pygame.draw.rect(self.screen, (30, 30, 30), court_rect, 3)
        net_left = self._point(np.array([0.0, params.NET_Y]))
        net_right = self._point(np.array([params.COURT_WIDTH, params.NET_Y]))
        pygame.draw.line(self.screen, (20, 20, 20), net_left, net_right, 4)

        if env.cycle != self._last_cycle:
            self.trajectory.append(self._point(env.ball.position))
            self._last_cycle = env.cycle
        if len(self.trajectory) > 1:
            pygame.draw.lines(
                self.screen, (245, 150, 45), False, list(self.trajectory), 2
            )

        colors = {Team.A: (35, 105, 210), Team.B: (205, 60, 65)}
        for player in env.players.values():
            self._draw_envelopes(player)
            center = self._point(player.position)
            pygame.draw.circle(self.screen, colors[player.team], center, 12)
            suffix = player.player_id.rsplit("_", 1)[1]
            label = f"{player.team.value}{suffix}"
            self.screen.blit(
                self.small_font.render(label, True, (255, 255, 255)),
                (center[0] - 9, center[1] - 8),
            )
            if self.show_velocity:
                endpoint = self._point(player.position + player.velocity * 0.5)
                pygame.draw.line(self.screen, (25, 25, 25), center, endpoint, 2)

        ball_point = self._point(env.ball.position)
        pygame.draw.circle(self.screen, (250, 245, 80), ball_point, 8)
        pygame.draw.circle(self.screen, (30, 30, 30), ball_point, 8, 1)
        if env.ball.requested_target is not None:
            target = self._point(env.ball.requested_target)
            pygame.draw.line(self.screen, (110, 80, 150), ball_point, target, 1)
            pygame.draw.circle(self.screen, (110, 80, 150), target, 6, 2)
        prediction = predict_ball_contact(env.ball)
        predicted = self._point(prediction.position)
        pygame.draw.circle(self.screen, (20, 145, 130), predicted, 8, 2)

        if self.show_tactical:
            for team, targets in tactical_targets.items():
                for local_target in targets:
                    point = self._point(
                        team_local_position_to_global(local_target, team)
                    )
                    pygame.draw.line(
                        self.screen,
                        colors[team],
                        (point[0] - 6, point[1] - 6),
                        (point[0] + 6, point[1] + 6),
                        2,
                    )
                    pygame.draw.line(
                        self.screen,
                        colors[team],
                        (point[0] - 6, point[1] + 6),
                        (point[0] + 6, point[1] - 6),
                        2,
                    )

        panel_x = court_rect.right + 24
        winner = "-" if env.rally_winner is None else env.rally_winner.value
        lines = (
            f"time: {env.time:6.2f}",
            f"possession: {env.team_in_possession.value}",
            f"contacts: {env.contacts_used}",
            f"initial target side: {env.initial_receiving_team.value}",
            f"winner: {winner}",
            "",
            "SPACE pause",
            "RIGHT step",
            "R reset",
            f"M movement [{'x' if self.show_movement else ' '}]",
            f"P pass     [{'x' if self.show_pass else ' '}]",
            f"A attack   [{'x' if self.show_attack else ' '}]",
            f"T tactics  [{'x' if self.show_tactical else ' '}]",
            f"V velocity [{'x' if self.show_velocity else ' '}]",
        )
        for index, line in enumerate(lines):
            self._text(line, panel_x, self.margin + index * 25, small=index >= 6)
        pygame.display.flip()

    def close(self) -> None:
        self.pygame.quit()
