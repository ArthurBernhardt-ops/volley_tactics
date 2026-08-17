"""Streaming one-second movement-plus-reach coverage for both court halves."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volleyball_rl.geometry import Team
from volleyball_rl.player import PlayerCapabilities

from . import params
from .models import CinemaPlayer


def _directional_movement_radius(
    local_lateral_unit: NDArray[np.float64],
    local_forward_unit: NDArray[np.float64],
    capabilities: PlayerCapabilities,
    horizon: float,
) -> NDArray[np.float64]:
    longitudinal_speed = np.where(
        local_forward_unit >= 0.0,
        capabilities.forward_speed,
        capabilities.backward_speed,
    )
    inverse_radius_squared = (local_lateral_unit / capabilities.lateral_speed) ** 2 + (
        local_forward_unit / longitudinal_speed
    ) ** 2
    movement_radius = np.zeros_like(inverse_radius_squared)
    moving_direction = inverse_radius_squared > 0.0
    movement_radius[moving_direction] = horizon / np.sqrt(
        inverse_radius_squared[moving_direction]
    )
    return movement_radius


def total_reach_profile_outline(
    position: ArrayLike,
    team: Team,
    maximum_reach: float,
    *,
    samples: int = 361,
) -> NDArray[np.float64]:
    """Return the configured one-second movement-plus-reach outline."""
    center = np.asarray(position, dtype=np.float64)
    if center.shape != (2,):
        raise ValueError("Profile center must contain one (x, y) position")
    if maximum_reach < 0.0 or samples < 4:
        raise ValueError("Profile reach must be non-negative and samples at least four")
    capabilities = PlayerCapabilities(
        forward_speed=params.PLAYER_FORWARD_SPEED,
        lateral_ratio=params.PLAYER_LATERAL_SPEED_RATIO,
        backward_ratio=params.PLAYER_BACKWARD_SPEED_RATIO,
    )
    angles = np.linspace(-np.pi, np.pi, samples)
    local_lateral = np.sin(angles)
    local_forward = np.cos(angles)
    radii = maximum_reach + _directional_movement_radius(
        local_lateral,
        local_forward,
        capabilities,
        params.COVERAGE_MOVEMENT_HORIZON,
    )
    local_outline = np.column_stack((radii * local_lateral, radii * local_forward))
    facing_sign = 1.0 if Team(team) is Team.A else -1.0
    return center + local_outline * facing_sign


class CoverageTracker:
    """Average each team's unioned one-second movement-plus-reach area."""

    def __init__(self) -> None:
        axis_bins = params.COVERAGE_GRID_AXIS_BINS
        self.axis_bins = axis_bins
        self.movement_horizon = params.COVERAGE_MOVEMENT_HORIZON
        self.x_edges = np.linspace(0.0, params.COURT_WIDTH, axis_bins + 1)
        self.local_y_edges = np.linspace(0.0, params.HALF_COURT_LENGTH, axis_bins + 1)
        x_centers = (self.x_edges[:-1] + self.x_edges[1:]) / 2.0
        local_y_centers = (self.local_y_edges[:-1] + self.local_y_edges[1:]) / 2.0
        self._mesh: dict[Team, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        for team in Team:
            y_centers = (
                local_y_centers if team is Team.A else params.NET_Y + local_y_centers
            )
            self._mesh[team] = np.meshgrid(x_centers, y_centers)
        self.capabilities = PlayerCapabilities(
            forward_speed=params.PLAYER_FORWARD_SPEED,
            lateral_ratio=params.PLAYER_LATERAL_SPEED_RATIO,
            backward_ratio=params.PLAYER_BACKWARD_SPEED_RATIO,
        )
        self.sample_counts = {team: 0 for team in Team}
        self.covered_cell_totals = {team: 0 for team in Team}

    @property
    def cell_area(self) -> float:
        return params.COURT_WIDTH * params.HALF_COURT_LENGTH / self.axis_bins**2

    def observe(self, teams: dict[Team, list[CinemaPlayer]]) -> None:
        """Add one unioned tactical-coverage sample for all players."""
        for team in Team:
            mesh_x, mesh_y = self._mesh[team]
            covered = np.zeros_like(mesh_x, dtype=bool)
            for player in teams[team]:
                global_x = mesh_x - player.position[0]
                global_y = mesh_y - player.position[1]
                facing_sign = 1.0 if team is Team.A else -1.0
                local_lateral = global_x * facing_sign
                local_forward = global_y * facing_sign
                distance = np.hypot(local_lateral, local_forward)
                safe_distance = np.where(distance > 0.0, distance, 1.0)
                lateral_unit = local_lateral / safe_distance
                forward_unit = local_forward / safe_distance
                movement_radius = _directional_movement_radius(
                    lateral_unit,
                    forward_unit,
                    self.capabilities,
                    self.movement_horizon,
                )
                covered |= distance <= (movement_radius + player.contact_distance_fail)
            self.sample_counts[team] += 1
            self.covered_cell_totals[team] += int(covered.sum())

    def merge(self, other: CoverageTracker) -> None:
        """Merge an identically configured tracker into this tracker."""
        compatible = (
            self.axis_bins == other.axis_bins
            and self.movement_horizon == other.movement_horizon
            and self.capabilities.forward_speed == other.capabilities.forward_speed
            and self.capabilities.lateral_speed == other.capabilities.lateral_speed
            and self.capabilities.backward_speed == other.capabilities.backward_speed
        )
        if not compatible:
            raise ValueError("Coverage trackers use different configurations")
        for team in Team:
            self.sample_counts[team] += other.sample_counts[team]
            self.covered_cell_totals[team] += other.covered_cell_totals[team]

    def report(self, team: Team) -> dict[str, Any]:
        selected = Team(team)
        samples = self.sample_counts[selected]
        cell_count = self.axis_bins**2
        average_cells = self.covered_cell_totals[selected] / samples if samples else 0.0
        return {
            "samples": samples,
            "court_area_m2": params.COURT_WIDTH * params.HALF_COURT_LENGTH,
            "average_covered_area_m2": average_cells * self.cell_area,
            "average_coverage_fraction": average_cells / cell_count,
            "coverage_model": {
                "movement_horizon_seconds": self.movement_horizon,
                "forward_speed_mps": self.capabilities.forward_speed,
                "lateral_speed_mps": self.capabilities.lateral_speed,
                "backward_speed_mps": self.capabilities.backward_speed,
                "reach": "player maximum contact radius",
            },
        }

    def report_all(self) -> dict[str, dict[str, Any]]:
        return {team.value: self.report(team) for team in Team}
