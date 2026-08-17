"""Smooth deterministic arcs for passes, sets, and attacks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import params
from .models import BallState


class FlightKind(str, Enum):
    START_BALL = "start_ball"
    ATTACK = "attack"
    PASS = "pass"
    SET = "set"


@dataclass
class ArcFlight:
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    duration: float
    arc_height: float
    kind: FlightKind
    elapsed: float = 0.0

    @property
    def progress(self) -> float:
        return float(np.clip(self.elapsed / self.duration, 0.0, 1.0))

    @property
    def finished(self) -> bool:
        return self.elapsed >= self.duration

    def position_at(self, progress: float) -> NDArray[np.float64]:
        t = float(np.clip(progress, 0.0, 1.0))
        position = self.start + (self.end - self.start) * t
        position[2] += 4.0 * self.arc_height * t * (1.0 - t)
        return position


class BallController:
    def __init__(self) -> None:
        self.ball = BallState(
            np.array([params.COURT_WIDTH / 2.0, params.NET_Y, params.BALL_RADIUS])
        )
        self.flight: ArcFlight | None = None

    @staticmethod
    def _point3(position: ArrayLike, height: float) -> NDArray[np.float64]:
        point = np.asarray(position, dtype=np.float64)
        if point.shape != (2,):
            raise ValueError("Ball contact positions must contain x and y")
        return np.array([point[0], point[1], height], dtype=np.float64)

    @staticmethod
    def _net_safe_arc(start: np.ndarray, end: np.ndarray, requested: float) -> float:
        crosses = (start[1] - params.NET_Y) * (end[1] - params.NET_Y) < 0.0
        if not crosses:
            return requested
        t = (params.NET_Y - start[1]) / (end[1] - start[1])
        linear_height = start[2] + (end[2] - start[2]) * t
        denominator = 4.0 * t * (1.0 - t)
        required = (
            params.NET_HEIGHT + params.NET_CLEARANCE - linear_height
        ) / denominator
        return max(requested, required)

    def launch(
        self,
        start_xy: ArrayLike,
        end_xy: ArrayLike,
        *,
        start_height: float,
        end_height: float,
        duration: float,
        arc_height: float,
        kind: FlightKind,
    ) -> ArcFlight:
        if duration <= 0.0:
            raise ValueError("Ball flight duration must be positive")
        start = self._point3(start_xy, start_height)
        end = self._point3(end_xy, end_height)
        selected_arc = self._net_safe_arc(start, end, arc_height)
        self.flight = ArcFlight(start, end, duration, selected_arc, kind)
        self.ball.position = start.copy()
        self.ball.airborne = True
        return self.flight

    def update(self, dt: float) -> bool:
        """Advance the flight and report whether it ended on this update."""
        if self.flight is None:
            return False
        was_finished = self.flight.finished
        self.flight.elapsed = min(self.flight.elapsed + dt, self.flight.duration)
        self.ball.position = self.flight.position_at(self.flight.progress)
        if self.flight.finished:
            self.ball.airborne = False
        return self.flight.finished and not was_finished

    def clear_flight(self) -> None:
        self.flight = None
        self.ball.airborne = False
