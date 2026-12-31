"""
Point measurement models
========================
The sensor-specific part of observing a point landmark, and nothing else.

A ``PointMeasurementModel[S, M]`` only knows how a point *already expressed in the
sensor's frame* maps to a reading ``M``:

    project   : Point[S, SensorFrame] → M      (with ∂M/∂p)
    direction : M → unit vector in SensorFrame (the ray the reading allows), if any
    distance  : M → how far away the point is  (the sphere the reading allows), if any

An ``InvertiblePointMeasurementModel[S, M]`` additionally recovers the point from
a single reading -- range-bearing and cartesian sensors can, a bearing-only or
range-only sensor cannot:

    unproject : M → Point[S, SensorFrame]      (with ∂p/∂M)

Robot pose, extrinsic calibration and the chain rule through them are handled
once, generically, by ``PointSensor``. Adding a new point sensor therefore means
writing these few small functions -- no pose Jacobians, no estimator changes.
"""
# src/slamkit/sensing/models.py

import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np

from slamkit.core.arrays import Matrix, Vec2, Vec3, Vector
from slamkit.core.frames import SensorFrame
from slamkit.core.spaces import Planar, Space, Spatial
from slamkit.geometry.point import Point, Point2, Point3
from slamkit.geometry.pose import Situated
from slamkit.geometry.se2 import InPlane
from slamkit.geometry.se3 import InSpace
from slamkit.probability.covariance import Covariance
from slamkit.sensing.measurement import (
    Bearing,
    Direction,
    Measurement,
    Range,
    RangeBearing,
    RangeBearingElevation,
    RelativePosition,
    RelativePosition3,
)

__all__ = [
    "BearingModel",
    "CartesianModel",
    "CartesianModel3",
    "DirectionModel",
    "InvertiblePointMeasurementModel",
    "PointMeasurementModel",
    "RangeBearingElevationModel",
    "RangeBearingModel",
    "RangeModel",
    "RangeModel3",
]


@dataclass(frozen=True, slots=True)
class _LineOfSight:
    """The direction from the sensor to a point, and how fast it turns when the point
    moves sideways: the part that every model of an angle has in common.

    The rate is one over the distance, so it has no bound. At distance zero there is
    no direction at all, and an optimiser that is given contradictory readings can
    end up there: each step brings the point closer and makes the next one smaller.
    One reading that seems infinitely sharp then ruins the whole linear system. But
    the rate only holds for moves that are small against the distance, and estimates
    are off by a centimetre or more. So closer than a centimetre it would be wrong
    anyway, and stays what it is there.
    """

    direction: tuple[float, ...]
    turn_rate: float
    """In radians per metre."""

    _CLOSEST: ClassVar[float] = 0.01

    @classmethod
    def to(cls, *point: float) -> Self:
        distance = math.hypot(*point)
        if distance == 0.0:  # any direction will do: straight ahead, as for atan2
            return cls((1.0, *(0.0 for _ in point[1:])), 1.0 / cls._CLOSEST)
        return cls(
            tuple(component / distance for component in point),
            1.0 / max(distance, cls._CLOSEST),
        )


class PointMeasurementModel[S: Space, M: Measurement[Any]](Situated[S]):
    """``h: Point[S, SensorFrame] → M`` with additive Gaussian noise of covariance ``R``."""

    def __init__(self, covariance: Matrix) -> None:
        Covariance.validate(covariance, covariance.shape[0])
        self._covariance = covariance

    @property
    def covariance(self) -> Matrix:
        """``R``: measurement noise covariance, in ``M``'s tangent space."""
        return self._covariance

    @property
    def dim(self) -> int:
        return self._covariance.shape[0]

    @abstractmethod
    def project(self, point: Point[S, SensorFrame]) -> M:
        """``z = h(p)``."""

    @abstractmethod
    def project_jacobian(self, point: Point[S, SensorFrame]) -> Matrix:
        """``∂h/∂p``, shape ``(dim, point DOF)``."""

    def direction(self, measurement: M) -> Vector | None:
        """The unit direction, in the sensor frame, along which the point lies, or
        ``None`` if the reading does not tell."""
        return None

    def distance(self, measurement: M) -> float | None:
        """How far from the sensor the point lies, or ``None`` if the reading does not
        tell."""
        return None


class InvertiblePointMeasurementModel[S: Space, M: Measurement[Any]](
    PointMeasurementModel[S, M]
):
    """A point model whose single reading determines the point."""

    @abstractmethod
    def unproject(self, measurement: M) -> Point[S, SensorFrame]:
        """``p = h⁻¹(z)``."""

    @abstractmethod
    def unproject_jacobian(self, measurement: M) -> Matrix:
        """``∂h⁻¹/∂z``, shape ``(point DOF, dim)``."""

    def direction(self, measurement: M) -> Vector:
        point = self.unproject(measurement).to_vector()
        return Vector(point / np.linalg.norm(point))

    def distance(self, measurement: M) -> float:
        return math.hypot(*self.unproject(measurement).to_vector())


class _RangeOnlyModel[S: Space](PointMeasurementModel[S, Range]):
    """Distance only, in any space. Not invertible: landmarks seen by this sensor alone
    must be trilaterated from several places (see ``slamkit.initialization``)."""

    def __init__(self, range_std: float) -> None:
        super().__init__(Covariance.diagonal(range_std))

    def project(self, point: Point[S, SensorFrame]) -> Range:
        return Range(math.hypot(*point.to_vector()))

    def project_jacobian(self, point: Point[S, SensorFrame]) -> Matrix:
        return Matrix([_LineOfSight.to(*point.to_vector()).direction])

    def distance(self, measurement: Range) -> float:
        return measurement.distance


class RangeModel(InPlane, _RangeOnlyModel[Planar]):
    """Distance only, in the plane: the landmark is somewhere on a circle."""


class RangeModel3(InSpace, _RangeOnlyModel[Spatial]):
    """Distance only, in space: the landmark is somewhere on a sphere."""


class RangeBearingModel(InPlane, InvertiblePointMeasurementModel[Planar, RangeBearing]):
    """Polar coordinates of the point: the classic EKF-SLAM landmark sensor."""

    def __init__(self, range_std: float, bearing_std: float) -> None:
        super().__init__(Covariance.diagonal(range_std, bearing_std))

    def project(self, point: Point[Planar, SensorFrame]) -> RangeBearing:
        p = Point2.of(point)
        return RangeBearing(math.hypot(p.x, p.y), math.atan2(p.y, p.x))

    def project_jacobian(self, point: Point[Planar, SensorFrame]) -> Matrix:
        p = Point2.of(point)
        sight = _LineOfSight.to(p.x, p.y)
        (c, s), rate = sight.direction, sight.turn_rate
        return Matrix([[c, s], [-s * rate, c * rate]])

    def unproject(self, measurement: RangeBearing) -> Point2[SensorFrame]:
        r, b = measurement.range, measurement.bearing
        return Point2[SensorFrame](r * math.cos(b), r * math.sin(b))

    def unproject_jacobian(self, measurement: RangeBearing) -> Matrix:
        r, b = measurement.range, measurement.bearing
        c, s = math.cos(b), math.sin(b)
        return Matrix([[c, -r * s], [s, r * c]])


class CartesianModel(
    InPlane, InvertiblePointMeasurementModel[Planar, RelativePosition]
):
    """The point's coordinates themselves, with independent per-axis noise."""

    def __init__(self, x_std: float, y_std: float) -> None:
        super().__init__(Covariance.diagonal(x_std, y_std))

    def project(self, point: Point[Planar, SensorFrame]) -> RelativePosition:
        return RelativePosition.from_vector(point.to_vector())

    def project_jacobian(self, point: Point[Planar, SensorFrame]) -> Matrix:
        return Matrix([[1.0, 0.0], [0.0, 1.0]])

    def unproject(self, measurement: RelativePosition) -> Point2[SensorFrame]:
        return Point2[SensorFrame](measurement.x, measurement.y)

    def unproject_jacobian(self, measurement: RelativePosition) -> Matrix:
        return Matrix([[1.0, 0.0], [0.0, 1.0]])


class BearingModel(InPlane, PointMeasurementModel[Planar, Bearing]):
    """Direction only. Not invertible: landmarks seen by this sensor alone must
    be triangulated from several viewpoints (see ``slamkit.initialization``)."""

    def __init__(self, bearing_std: float) -> None:
        super().__init__(Covariance.diagonal(bearing_std))

    def project(self, point: Point[Planar, SensorFrame]) -> Bearing:
        p = Point2.of(point)
        return Bearing(math.atan2(p.y, p.x))

    def project_jacobian(self, point: Point[Planar, SensorFrame]) -> Matrix:
        p = Point2.of(point)
        sight = _LineOfSight.to(p.x, p.y)
        (c, s), rate = sight.direction, sight.turn_rate
        return Matrix([[-s * rate, c * rate]])

    def direction(self, measurement: Bearing) -> Vec2:
        return Vec2([math.cos(measurement.angle), math.sin(measurement.angle)])


class RangeBearingElevationModel(
    InSpace, InvertiblePointMeasurementModel[Spatial, RangeBearingElevation]
):
    """Spherical coordinates of the point: a 3D lidar or radar."""

    def __init__(
        self, range_std: float, bearing_std: float, elevation_std: float
    ) -> None:
        super().__init__(Covariance.diagonal(range_std, bearing_std, elevation_std))

    def project(self, point: Point[Spatial, SensorFrame]) -> RangeBearingElevation:
        p = Point3.of(point)
        return RangeBearingElevation(
            math.hypot(p.x, p.y, p.z),
            math.atan2(p.y, p.x),
            math.atan2(p.z, math.hypot(p.x, p.y)),
        )

    def project_jacobian(self, point: Point[Spatial, SensorFrame]) -> Matrix:
        p = Point3.of(point)
        level = _LineOfSight.to(p.x, p.y)  # straight up, the bearing is undefined
        upward = _LineOfSight.to(math.hypot(p.x, p.y), p.z)
        (cb, sb), (ce, se) = level.direction, upward.direction
        around, up = level.turn_rate, upward.turn_rate
        return Matrix(
            [
                [ce * cb, ce * sb, se],
                [-sb * around, cb * around, 0.0],
                [-cb * se * up, -sb * se * up, ce * up],
            ]
        )

    def unproject(self, measurement: RangeBearingElevation) -> Point3[SensorFrame]:
        return Point3[SensorFrame].from_vector(
            Vector(measurement.range * self.direction(measurement))
        )

    def unproject_jacobian(self, measurement: RangeBearingElevation) -> Matrix:
        r, b, e = measurement.range, measurement.bearing, measurement.elevation
        cb, sb, ce, se = math.cos(b), math.sin(b), math.cos(e), math.sin(e)
        return Matrix(
            [
                [ce * cb, -r * ce * sb, -r * se * cb],
                [ce * sb, r * ce * cb, -r * se * sb],
                [se, 0.0, r * ce],
            ]
        )

    def direction(self, measurement: RangeBearingElevation) -> Vec3:
        b, e = measurement.bearing, measurement.elevation
        return Vec3([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)])


class CartesianModel3(
    InSpace, InvertiblePointMeasurementModel[Spatial, RelativePosition3]
):
    """The point's three coordinates themselves, with independent per-axis noise."""

    def __init__(self, x_std: float, y_std: float, z_std: float) -> None:
        super().__init__(Covariance.diagonal(x_std, y_std, z_std))

    def project(self, point: Point[Spatial, SensorFrame]) -> RelativePosition3:
        return RelativePosition3.from_vector(point.to_vector())

    def project_jacobian(self, point: Point[Spatial, SensorFrame]) -> Matrix:
        return Matrix(np.eye(3))

    def unproject(self, measurement: RelativePosition3) -> Point3[SensorFrame]:
        return Point3[SensorFrame].from_vector(measurement.to_vector())

    def unproject_jacobian(self, measurement: RelativePosition3) -> Matrix:
        return Matrix(np.eye(3))


class DirectionModel(InSpace, PointMeasurementModel[Spatial, Direction]):
    """Direction only, in space: the 3D counterpart of ``BearingModel``, and like
    it not invertible.

    One ``angular_std`` for every way the direction can be off. The axes of the
    tangent plane are arbitrary, so noise that differed between them would mean
    nothing.
    """

    def __init__(self, angular_std: float) -> None:
        super().__init__(Covariance.diagonal(angular_std, angular_std))

    def project(self, point: Point[Spatial, SensorFrame]) -> Direction:
        p = Point3.of(point)
        return Direction(*_LineOfSight.to(p.x, p.y, p.z).direction)

    def project_jacobian(self, point: Point[Spatial, SensorFrame]) -> Matrix:
        """Moving the point sideways by ``d`` turns the direction by ``d / range``."""
        p = Point3.of(point)
        rate = _LineOfSight.to(p.x, p.y, p.z).turn_rate
        return Matrix(self.project(point).tangent_axes.T * rate)

    def direction(self, measurement: Direction) -> Vec3:
        return measurement.to_vector()
