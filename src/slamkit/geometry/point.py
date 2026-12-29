"""
Points
======
Frame-tagged points, in the plane or in space.
"""
# src/slamkit/geometry/point.py

import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Self

from slamkit.core.arrays import Vec2, Vec3, Vector
from slamkit.core.frames import Frame
from slamkit.core.spaces import Planar, Space, Spatial
from slamkit.geometry.manifold import Manifold

__all__ = [
    "Point",
    "Point2",
    "Point3",
]


class Point[S: Space, F: Frame](Manifold["Point[S, F]"]):
    """A point of space ``S`` expressed in frame ``F``.

    ``Point[S, WorldFrame]`` and ``Point[S, SensorFrame]`` are distinct types; the
    only way to move a point between frames is through a ``Pose`` whose frame
    parameters line up.
    """

    __slots__ = ()

    @abstractmethod
    def to_vector(self) -> Vector:
        """The coordinates, in axis order."""

    @classmethod
    @abstractmethod
    def from_vector(cls, vector: Vector) -> Self: ...

    def ominus(self, other: Point[S, F]) -> Vector:
        return Vector(self.to_vector() - other.to_vector())

    def distance_to(self, other: Point[S, F]) -> float:
        return math.hypot(*self.ominus(other))


@dataclass(frozen=True, slots=True)
class Point2[F: Frame](Point[Planar, F]):
    """A point ``(x, y)`` of the plane expressed in frame ``F``."""

    x: float
    y: float

    DOF: ClassVar[int] = 2

    @staticmethod
    def of[G: Frame](point: Point[Planar, G]) -> Point2[G]:
        """``point`` with its coordinates by name. See ``SE2.of``."""
        if isinstance(point, Point2):
            return point
        return Point2[G].from_vector(point.to_vector())

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        if vector.shape != (2,):
            raise ValueError(f"Point2 expects a 2-vector, got shape {vector.shape}")
        return cls(float(vector[0]), float(vector[1]))

    def to_vector(self) -> Vec2:
        return Vec2([self.x, self.y])

    def oplus(self, delta: Vector) -> Self:
        return type(self)(self.x + float(delta[0]), self.y + float(delta[1]))


@dataclass(frozen=True, slots=True)
class Point3[F: Frame](Point[Spatial, F]):
    """A point ``(x, y, z)`` of space expressed in frame ``F``."""

    x: float
    y: float
    z: float

    DOF: ClassVar[int] = 3

    @staticmethod
    def of[G: Frame](point: Point[Spatial, G]) -> Point3[G]:
        """``point`` with its coordinates by name. See ``SE2.of``."""
        if isinstance(point, Point3):
            return point
        return Point3[G].from_vector(point.to_vector())

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        if vector.shape != (3,):
            raise ValueError(f"Point3 expects a 3-vector, got shape {vector.shape}")
        return cls(float(vector[0]), float(vector[1]), float(vector[2]))

    def to_vector(self) -> Vec3:
        return Vec3([self.x, self.y, self.z])

    def oplus(self, delta: Vector) -> Self:
        return type(self)(
            self.x + float(delta[0]),
            self.y + float(delta[1]),
            self.z + float(delta[2]),
        )
