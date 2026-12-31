"""
Measurements
============
Raw sensor readings as small value types.

A measurement is itself a ``Manifold``: the innovation ``z ⊖ ẑ`` is then just
``ominus``, and any sensor-specific subtlety (bearing wrap-around at ±π) lives
in exactly one place, the measurement type, rather than in every estimator.
"""
# src/slamkit/sensing/measurement.py

import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np

from slamkit.core.angles import Angle
from slamkit.core.arrays import Matrix, Vec3, Vector
from slamkit.geometry.manifold import Manifold
from slamkit.geometry.so3 import SO3

__all__ = [
    "Bearing",
    "Direction",
    "Measurement",
    "Range",
    "RangeBearing",
    "RangeBearingElevation",
    "RelativePosition",
    "RelativePosition3",
]


class Measurement[T: "Measurement[Any]"](Manifold[T]):
    """A sensor reading with a vector representation.

    Subclasses provide ``to_vector`` / ``from_vector``; the default manifold
    structure is then plain vector addition, which a subclass overrides only
    where the measurement space is not Euclidean.
    """

    __slots__ = ()

    @abstractmethod
    def to_vector(self) -> Vector: ...

    @classmethod
    @abstractmethod
    def from_vector(cls, vector: Vector) -> Self: ...

    def oplus(self, delta: Vector) -> Self:
        return self.from_vector(Vector(self.to_vector() + delta))

    def ominus(self, other: T) -> Vector:
        return Vector(self.to_vector() - other.to_vector())

    def residual(self, predicted: T) -> Vector:
        """``z ⊖ ẑ`` for comparing one reading with *several* predictions, as sigma
        points do: the results must share one set of axes to be averaged.

        On a flat or circular measurement space every tangent space has the same
        axes, so this is ``ominus``. A curved space has to override it.
        """
        return self.ominus(predicted)


@dataclass(frozen=True, slots=True)
class RangeBearing(Measurement["RangeBearing"]):
    """Distance and direction to a point, in the sensor's frame."""

    range: float
    bearing: float

    DOF: ClassVar[int] = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "bearing", Angle.wrap(self.bearing))

    def to_vector(self) -> Vector:
        return Vector([self.range, self.bearing])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]), float(vector[1]))

    def ominus(self, other: RangeBearing) -> Vector:
        return Vector(
            [self.range - other.range, Angle.wrap(self.bearing - other.bearing)]
        )


@dataclass(frozen=True, slots=True)
class RelativePosition(Measurement["RelativePosition"]):
    """Cartesian position of a point in the sensor's frame (e.g. a lidar return
    or a stereo-triangulated feature)."""

    x: float
    y: float

    DOF: ClassVar[int] = 2

    def to_vector(self) -> Vector:
        return Vector([self.x, self.y])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]), float(vector[1]))


@dataclass(frozen=True, slots=True)
class Bearing(Measurement["Bearing"]):
    """Direction to a point only, in the sensor's frame (a monocular camera's
    pixel column, a direction-finding antenna). One reading does not fix the
    point: it only constrains it to a ray."""

    angle: float

    DOF: ClassVar[int] = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "angle", Angle.wrap(self.angle))

    def to_vector(self) -> Vector:
        return Vector([self.angle])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]))

    def ominus(self, other: Bearing) -> Vector:
        return Vector([Angle.wrap(self.angle - other.angle)])


@dataclass(frozen=True, slots=True)
class Range(Measurement["Range"]):
    """Distance to a point only (an ultra-wideband or acoustic beacon, the strength of
    a radio signal). One reading does not fix the point: it only constrains it to a
    circle around the sensor, or in space to a sphere."""

    distance: float

    DOF: ClassVar[int] = 1

    def to_vector(self) -> Vector:
        return Vector([self.distance])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]))


@dataclass(frozen=True, slots=True)
class RangeBearingElevation(Measurement["RangeBearingElevation"]):
    """Spherical coordinates of a point in the sensor's frame (a 3D lidar or radar
    return). The bearing is undefined straight up and down, so keep landmarks
    away from the sensor's z axis.

    An elevation past straight up or down is the same direction as one short of it
    with the bearing turned by π, and is stored as that. Noise can push a reading
    over the pole, and without this it would be compared the long way round.
    """

    range: float
    bearing: float
    """Angle in the sensor's x-y plane, from +x towards +y."""
    elevation: float
    """Angle above that plane, in ``[-π/2, π/2]``."""

    DOF: ClassVar[int] = 3

    def __post_init__(self) -> None:
        bearing, elevation = self.bearing, self.elevation
        if abs(elevation) > math.pi / 2.0:
            elevation = Angle.wrap(elevation)
        if abs(elevation) > math.pi / 2.0:  # over the pole, and down the far side
            bearing += math.pi
            elevation = math.copysign(math.pi, elevation) - elevation
        object.__setattr__(self, "bearing", Angle.wrap(bearing))
        object.__setattr__(self, "elevation", elevation)

    def to_vector(self) -> Vector:
        return Vector([self.range, self.bearing, self.elevation])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]), float(vector[1]), float(vector[2]))

    def ominus(self, other: RangeBearingElevation) -> Vector:
        return Vector(
            [
                self.range - other.range,
                Angle.wrap(self.bearing - other.bearing),
                self.elevation - other.elevation,
            ]
        )


@dataclass(frozen=True, slots=True)
class RelativePosition3(Measurement["RelativePosition3"]):
    """Cartesian position of a point of space in the sensor's frame."""

    x: float
    y: float
    z: float

    DOF: ClassVar[int] = 3

    def to_vector(self) -> Vector:
        return Vector([self.x, self.y, self.z])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]), float(vector[1]), float(vector[2]))


@dataclass(frozen=True, slots=True)
class Direction(Measurement["Direction"]):
    """Direction to a point of space only: a unit vector in the sensor's frame (a
    calibrated camera's pixel). The 3D counterpart of ``Bearing``.

    Directions form a sphere, so the tangent space has two dimensions although
    the vector has three components. Moving along it follows great circles, and
    ``‖z ⊖ ẑ‖`` is the angle between the two directions. Unlike an azimuth and
    elevation pair, no direction is singular.
    """

    x: float
    y: float
    z: float

    DOF: ClassVar[int] = 2

    def __post_init__(self) -> None:
        components = (self.x, self.y, self.z)
        norm = math.hypot(*components)
        if norm == 0.0:
            raise ValueError("the zero vector has no direction")
        for name, value in zip(("x", "y", "z"), components, strict=True):
            object.__setattr__(self, name, value / norm)

    def to_vector(self) -> Vec3:
        return Vec3([self.x, self.y, self.z])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]), float(vector[1]), float(vector[2]))

    @property
    def tangent_axes(self) -> Matrix:
        """Two orthonormal axes perpendicular to the direction, as columns.

        No choice of axes varies smoothly over the whole sphere. Tangent vectors at
        two different directions are therefore not comparable by component.
        """
        u = self.to_vector()
        least_aligned = Vector(np.eye(3)[int(np.argmin(np.abs(u)))])
        cross = SO3.hat(u)
        perpendicular = cross @ least_aligned
        first = Vector(perpendicular / np.linalg.norm(perpendicular))
        return Matrix(np.column_stack((first, cross @ first)))

    def oplus(self, delta: Vector) -> Self:
        angle = math.hypot(*delta)
        step = self.tangent_axes @ delta
        return self.from_vector(
            Vector(math.cos(angle) * self.to_vector() + Angle.sinc(angle) * step)
        )

    def ominus(self, other: Direction) -> Vector:
        """In the tangent axes of ``other``."""
        along = float(self.to_vector() @ other.to_vector())
        across = self.to_vector() @ other.tangent_axes
        sine = math.hypot(*across)
        if sine == 0.0:  # equal, or opposite: then every way round is as short
            return Vector([0.0 if along > 0.0 else math.pi, 0.0])
        return Vector(math.atan2(sine, along) / sine * across)

    def residual(self, predicted: Direction) -> Vector:
        """In the tangent axes of this reading, whatever the prediction."""
        return Vector(-predicted.ominus(self))
