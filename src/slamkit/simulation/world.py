"""
World
=====
Ground-truth landmark layouts.
"""
# src/slamkit/simulation/world.py

import math
from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from slamkit.core.arrays import Vector
from slamkit.core.frames import WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Planar, Space, Spatial
from slamkit.geometry.point import Point, Point2
from slamkit.geometry.pose import Geometry
from slamkit.geometry.se2 import PlanarGeometry
from slamkit.geometry.se3 import SpatialGeometry

__all__ = [
    "LandmarkWorld",
]


class LandmarkWorld[S: Space]:
    """A static set of point landmarks with their true identities."""

    def __init__(self, landmarks: Mapping[LandmarkId, Point[S, WorldFrame]]) -> None:
        self._landmarks = dict(landmarks)

    @staticmethod
    def uniform(
        count: int,
        rng: np.random.Generator,
        x_range: tuple[float, float] = (-10.0, 10.0),
        y_range: tuple[float, float] = (-10.0, 10.0),
    ) -> LandmarkWorld[Planar]:
        """Landmarks scattered over a rectangle."""
        return LandmarkWorld._scattered(
            PlanarGeometry(), count, rng, (x_range, y_range)
        )

    @staticmethod
    def uniform_in_space(
        count: int,
        rng: np.random.Generator,
        x_range: tuple[float, float] = (-10.0, 10.0),
        y_range: tuple[float, float] = (-10.0, 10.0),
        z_range: tuple[float, float] = (-10.0, 10.0),
    ) -> LandmarkWorld[Spatial]:
        """Landmarks scattered over a box."""
        return LandmarkWorld._scattered(
            SpatialGeometry(), count, rng, (x_range, y_range, z_range)
        )

    @staticmethod
    def ring(
        count: int, radius: float, center: Point2[WorldFrame] | None = None
    ) -> LandmarkWorld[Planar]:
        c = center if center is not None else Point2[WorldFrame](0.0, 0.0)
        return LandmarkWorld(
            {
                LandmarkId(i): Point2[WorldFrame](
                    c.x + radius * math.cos(2.0 * math.pi * i / count),
                    c.y + radius * math.sin(2.0 * math.pi * i / count),
                )
                for i in range(count)
            }
        )

    @staticmethod
    def _scattered[T: Space](
        geometry: Geometry[T],
        count: int,
        rng: np.random.Generator,
        ranges: Sequence[tuple[float, float]],
    ) -> LandmarkWorld[T]:
        """Uniform over a box, given its extent along each axis."""
        axes = [rng.uniform(low, high, size=count) for low, high in ranges]
        return LandmarkWorld(
            {
                LandmarkId(i): geometry.point(Vector(coordinates))
                for i, coordinates in enumerate(np.column_stack(axes))
            }
        )

    @property
    def landmarks(self) -> Mapping[LandmarkId, Point[S, WorldFrame]]:
        return self._landmarks

    def __iter__(self) -> Iterator[tuple[LandmarkId, Point[S, WorldFrame]]]:
        return iter(self._landmarks.items())

    def __len__(self) -> int:
        return len(self._landmarks)
