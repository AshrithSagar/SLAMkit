"""
Point measurement models
========================
The sensor-specific part of observing a point landmark, and nothing else.

A ``PointMeasurementModel[S, M]`` only knows how a point *already expressed in the
sensor's frame* maps to a reading ``M``:

    project   : Point[S, SensorFrame] → M      (with ∂M/∂p)
    direction : M → unit vector in SensorFrame (the ray the reading allows)

An ``InvertiblePointMeasurementModel[S, M]`` additionally recovers the point from
a single reading -- range-bearing and cartesian sensors can, a bearing-only
sensor cannot:

    unproject : M → Point[S, SensorFrame]      (with ∂p/∂M)

Robot pose, extrinsic calibration and the chain rule through them are handled
once, generically, by ``PointSensor``. Adding a new point sensor therefore means
writing these few small functions -- no pose Jacobians, no estimator changes.
"""
# src/slamkit/sensing/models.py

import math
from abc import abstractmethod
from typing import Any

import numpy as np

from slamkit.core.arrays import Matrix, Vec2, Vector
from slamkit.core.frames import SensorFrame
from slamkit.core.spaces import Planar, Space
from slamkit.geometry.point import Point, Point2
from slamkit.geometry.pose import Situated
from slamkit.geometry.se2 import InPlane
from slamkit.probability.covariance import Covariance
from slamkit.sensing.measurement import (
    Bearing,
    Measurement,
    RangeBearing,
    RelativePosition,
)

__all__ = [
    "BearingModel",
    "CartesianModel",
    "InvertiblePointMeasurementModel",
    "PointMeasurementModel",
    "RangeBearingModel",
]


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

    @abstractmethod
    def direction(self, measurement: M) -> Vector:
        """The unit direction, in the sensor frame, along which the point lies."""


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


class RangeBearingModel(InPlane, InvertiblePointMeasurementModel[Planar, RangeBearing]):
    """Polar coordinates of the point: the classic EKF-SLAM landmark sensor."""

    def __init__(self, range_std: float, bearing_std: float) -> None:
        super().__init__(Covariance.diagonal(range_std, bearing_std))

    def project(self, point: Point[Planar, SensorFrame]) -> RangeBearing:
        p = Point2.of(point)
        return RangeBearing(math.hypot(p.x, p.y), math.atan2(p.y, p.x))

    def project_jacobian(self, point: Point[Planar, SensorFrame]) -> Matrix:
        p = Point2.of(point)
        q = p.x**2 + p.y**2
        r = math.sqrt(q)
        return Matrix([[p.x / r, p.y / r], [-p.y / q, p.x / q]])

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
        q = p.x**2 + p.y**2
        return Matrix([[-p.y / q, p.x / q]])

    def direction(self, measurement: Bearing) -> Vec2:
        return Vec2([math.cos(measurement.angle), math.sin(measurement.angle)])
