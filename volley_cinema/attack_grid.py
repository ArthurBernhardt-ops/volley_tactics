"""Mirrored 9x9 open-court targeting for attacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volleyball_rl.geometry import Team

from . import params

GridIndex = tuple[int, int]


@dataclass(frozen=True)
class AttackCell:
    index: GridIndex
    center: NDArray[np.float64]
    distance_from_net: float
    valid: bool = True


@dataclass(frozen=True)
class AttackSelection:
    cell: AttackCell
    target: NDArray[np.float64]
    occupied: frozenset[GridIndex]
    excluded: frozenset[GridIndex]
    available: frozenset[GridIndex]
    fallback_level: int


class AttackGrid:
    """A physical grid over one selected team's playable half."""

    def __init__(self, target_team: Team, size: int = params.ATTACK_GRID_SIZE) -> None:
        if size <= 0:
            raise ValueError("Grid size must be positive")
        self.target_team = Team(target_team)
        self.size = int(size)
        self.cell_width = params.COURT_WIDTH / self.size
        self.cell_depth = params.HALF_COURT_LENGTH / self.size
        self.cells = tuple(
            self._make_cell(ix, iy)
            for iy in range(self.size)
            for ix in range(self.size)
        )

    def _make_cell(self, ix: int, iy: int) -> AttackCell:
        x = (ix + 0.5) * self.cell_width
        depth = (iy + 0.5) * self.cell_depth
        y = params.NET_Y - depth if self.target_team is Team.A else params.NET_Y + depth
        return AttackCell((ix, iy), np.array([x, y], dtype=np.float64), depth)

    def cell(self, index: GridIndex) -> AttackCell:
        ix, iy = index
        if not (0 <= ix < self.size and 0 <= iy < self.size):
            raise IndexError(index)
        return self.cells[iy * self.size + ix]

    def coordinate_to_cell(self, position: ArrayLike) -> GridIndex | None:
        point = np.asarray(position, dtype=np.float64)
        if point.shape != (2,) or not (0.0 <= point[0] <= params.COURT_WIDTH):
            return None
        if self.target_team is Team.A:
            if not (0.0 <= point[1] <= params.NET_Y):
                return None
            depth = params.NET_Y - point[1]
        else:
            if not (params.NET_Y <= point[1] <= params.COURT_LENGTH):
                return None
            depth = point[1] - params.NET_Y
        ix = min(int(point[0] / self.cell_width), self.size - 1)
        iy = min(int(depth / self.cell_depth), self.size - 1)
        return ix, iy

    def occupied_cells(self, positions: Iterable[ArrayLike]) -> set[GridIndex]:
        return {
            index
            for position in positions
            if (index := self.coordinate_to_cell(position)) is not None
        }

    def excluded_cells(
        self,
        occupied: set[GridIndex],
        radius: int = params.ATTACK_EXCLUSION_RADIUS_CELLS,
    ) -> set[GridIndex]:
        excluded: set[GridIndex] = set()
        for ix, iy in occupied:
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    candidate = ix + dx, iy + dy
                    if 0 <= candidate[0] < self.size and 0 <= candidate[1] < self.size:
                        excluded.add(candidate)
        return excluded

    def select_target(
        self,
        defender_positions: Iterable[ArrayLike],
        rng: np.random.Generator,
        *,
        exclusion_radius: int = params.ATTACK_EXCLUSION_RADIUS_CELLS,
        jitter: float | None = None,
    ) -> AttackSelection:
        """Uniformly choose open space with the two required safe fallbacks."""
        jitter = params.ATTACK_TARGET_JITTER if jitter is None else float(jitter)
        if jitter < 0.0:
            raise ValueError("Attack target jitter cannot be negative")
        all_indices = {cell.index for cell in self.cells if cell.valid}
        occupied = self.occupied_cells(defender_positions)
        excluded = self.excluded_cells(occupied, exclusion_radius)
        available = all_indices - excluded
        fallback_level = 0
        if not available:
            available = all_indices - occupied
            fallback_level = 1
        if not available:
            available = all_indices
            fallback_level = 2
        ordered = sorted(available)
        selected_index = ordered[int(rng.integers(len(ordered)))]
        cell = self.cell(selected_index)
        target = cell.center.copy()
        if jitter > 0.0:
            target += rng.uniform(-jitter, jitter, size=2)
        return AttackSelection(
            cell,
            target,
            frozenset(occupied),
            frozenset(excluded),
            frozenset(available),
            fallback_level,
        )
