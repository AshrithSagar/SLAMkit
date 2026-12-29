"""
Views
=====
From world coordinates to the page.

Both views are parallel projections, so each is just a matrix with two rows. That
is what lets a flat renderer draw space and the plane with the same code: points
and covariances alike go through ``View.basis``.
"""
# src/slamkit/visualization/view.py

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import final

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Planar, Space, Spatial
from slamkit.visualization.bounds import Bounds

__all__ = [
    "Floor",
    "OrbitView",
    "Tick",
    "TopView",
    "View",
]


@dataclass(frozen=True, slots=True)
class Tick:
    """A labelled place on a floor's edge."""

    position: Vector
    text: str


@dataclass(frozen=True, slots=True)
class Floor:
    """A horizontal grid under a scene in space. Without something to stand on, a
    projected point could be anywhere along the line of sight."""

    height: float
    lines: tuple[Matrix, ...]
    ticks: tuple[Tick, ...]

    def beneath(self, coordinates: Matrix) -> Matrix:
        """``coordinates`` dropped straight down onto the floor."""
        dropped = np.array(coordinates)
        dropped[:, 2] = self.height
        return Matrix(dropped)


class View[S: Space](ABC):
    """How a scene in ``S`` is looked at."""

    @property
    @abstractmethod
    def basis(self) -> Matrix:
        """The page's right and up directions in world coordinates, as two rows."""

    @abstractmethod
    def floor(self, bounds: Bounds) -> Floor | None:
        """The ground for a scene of this extent. ``None`` if the page's own axes
        already are the world's."""

    def project(self, coordinates: Matrix) -> Matrix:
        """Page coordinates of world ``coordinates``, both one point per row."""
        if coordinates.shape[0] == 0:
            return Matrix(np.zeros((0, 2)))
        return Matrix(coordinates @ self.basis.T)


@final
@dataclass(frozen=True, slots=True)
class TopView(View[Planar]):
    """The plane as it is: x to the right, y up."""

    @property
    def basis(self) -> Matrix:
        return Matrix(np.eye(2))

    def floor(self, bounds: Bounds) -> None:
        return None


@final
@dataclass(frozen=True, slots=True)
class OrbitView(View[Spatial]):
    """Space seen from far away, from a direction given in radians."""

    azimuth: float = math.radians(-60.0)
    """Where the viewer stands: the angle from +x towards +y."""
    elevation: float = math.radians(24.0)
    """How far above the horizon the viewer stands."""

    @property
    def basis(self) -> Matrix:
        ca, sa = math.cos(self.azimuth), math.sin(self.azimuth)
        ce, se = math.cos(self.elevation), math.sin(self.elevation)
        return Matrix([[-sa, ca, 0.0], [-se * ca, -se * sa, ce]])

    @property
    def toward_viewer(self) -> Vector:
        ce = math.cos(self.elevation)
        return Vector(
            [
                ce * math.cos(self.azimuth),
                ce * math.sin(self.azimuth),
                math.sin(self.elevation),
            ]
        )

    def floor(self, bounds: Bounds) -> Floor:
        step = self._step(float(bounds.size.max()))
        low = np.floor(bounds.low / step) * step
        high = np.ceil(bounds.high / step) * step
        xs, ys, zs = (
            np.arange(a, b + step / 2, step) for a, b in zip(low, high, strict=True)
        )
        # Sideways the grid ends on round numbers. Upwards that would leave a gap.
        z, top = float(bounds.low[2]) - 0.1 * step, float(bounds.high[2])
        zs = zs[(zs > z + 0.2 * step) & (zs < top)]
        lines = [Matrix([[x, low[1], z], [x, high[1], z]]) for x in xs]
        lines += [Matrix([[low[0], y, z], [high[0], y, z]]) for y in ys]
        # Labels go along the two edges nearest the viewer, and up the outer corner.
        toward = self.toward_viewer
        near_x, far_x = (high[0], low[0]) if toward[0] > 0 else (low[0], high[0])
        near_y, far_y = (high[1], low[1]) if toward[1] > 0 else (low[1], high[1])
        out_x = near_x + math.copysign(0.35 * step, near_x - far_x)
        out_y = near_y + math.copysign(0.35 * step, near_y - far_y)
        ticks = [Tick(Vector([x, out_y, z]), f"{x:g}") for x in xs]
        ticks += [Tick(Vector([out_x, y, z]), f"{y:g}") for y in ys]
        right = self.basis[0]
        corner = min(
            ((near_x, far_y), (far_x, near_y)),
            key=lambda c: float(right[0] * c[0] + right[1] * c[1]),
        )
        lines.append(Matrix([[*corner, z], [*corner, top]]))
        outward = -0.35 * step * np.array([right[0], right[1], 0.0])
        ticks += [Tick(Vector(np.array([*corner, h]) + outward), f"{h:g}") for h in zs]
        # The names sit beyond the middle of each labelled edge.
        ticks += [
            Tick(Vector([xs.mean(), out_y + 1.6 * (out_y - near_y), z]), "x (m)"),
            Tick(Vector([out_x + 1.6 * (out_x - near_x), ys.mean(), z]), "y (m)"),
            Tick(Vector([*corner, top + 0.3 * step]), "z (m)"),
        ]
        return Floor(z, tuple(lines), tuple(ticks))

    @staticmethod
    def _step(length: float) -> float:
        """A round grid spacing that divides ``length`` into roughly five."""
        raw = max(length, 1e-9) / 5.0
        magnitude = 10.0 ** math.floor(math.log10(raw))
        return next(
            magnitude * m for m in (1.0, 2.0, 5.0, 10.0) if magnitude * m >= raw
        )
