"""
Sensors
=======
A sensor = a measurement model + where it is mounted + what it can see.

``PointSensor[S, M]`` performs the frame bookkeeping for *any* point measurement
model: it moves the landmark from world to body to sensor frame, applies the
model, and chains the Jacobians through both rigid transforms. Mounting a
sensor off-centre is just a non-identity ``extrinsic``; nothing else changes.
"""
# src/slamkit/sensing/sensor.py

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, SensorFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.geometry.ray import Ray
from slamkit.geometry.sphere import Sphere
from slamkit.probability.covariance import Covariance
from slamkit.probability.gaussian import Gaussian
from slamkit.sensing.measurement import Measurement
from slamkit.sensing.models import (
    InvertiblePointMeasurementModel,
    PointMeasurementModel,
)
from slamkit.sensing.observation import (
    LandmarkInitialization,
    MeasurementLinearization,
    Observation,
)

__all__ = [
    "MeasurementPrediction",
    "PointObservation",
    "PointSensor",
    "SensingRange",
    "Sensor",
]


@dataclass(frozen=True, slots=True)
class SensingRange:
    """The region of the sensor frame in which landmarks are detectable."""

    max_range: float = math.inf
    min_range: float = 0.0
    field_of_view: float = 2.0 * math.pi
    """Total angular width, centred on the sensor's +x axis. In space, the opening
    angle of a cone around it."""

    def contains[S: Space](self, point: Point[S, SensorFrame]) -> bool:
        forward, *sideways = point.to_vector()
        off_axis = math.atan2(math.hypot(*sideways), forward)
        return (
            self.min_range <= math.hypot(forward, *sideways) <= self.max_range
            and off_axis <= self.field_of_view / 2.0
        )


@dataclass(frozen=True, slots=True)
class MeasurementPrediction[M: Measurement[Any]]:
    """``ẑ = h(x, l)`` with its Jacobians."""

    measurement: M
    wrt_pose: Matrix
    wrt_landmark: Matrix


class Sensor[S: Space](ABC):
    """Anything that can produce landmark observations from a (true) robot pose.

    This is the measurement-type-erased face of a sensor used by simulators
    and drivers, so heterogeneous sensors share one ``Sequence[Sensor]``.
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def observe(
        self,
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        tag: LandmarkId | None,
        rng: np.random.Generator,
    ) -> Observation[S] | None:
        """A noisy observation of ``landmark``, or ``None`` if it is not visible."""


class PointSensor[S: Space, M: Measurement[Any]](Sensor[S]):
    """A sensor that observes point landmarks through a ``PointMeasurementModel[S, M]``."""

    def __init__(
        self,
        name: str,
        model: PointMeasurementModel[S, M],
        extrinsic: Pose[S, BodyFrame, SensorFrame] | None = None,
        sensing_range: SensingRange | None = None,
    ) -> None:
        self._name = name
        self._model = model
        self._extrinsic: Pose[S, BodyFrame, SensorFrame] = (
            extrinsic if extrinsic is not None else model.geometry.identity()
        )
        self._sensing_range = (
            sensing_range if sensing_range is not None else SensingRange()
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> PointMeasurementModel[S, M]:
        return self._model

    @property
    def extrinsic(self) -> Pose[S, BodyFrame, SensorFrame]:
        return self._extrinsic

    def in_sensor_frame(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> Point[S, SensorFrame]:
        """``T_bs⁻¹ T_wb⁻¹ l``: the landmark as this sensor sees it."""
        return (pose @ self._extrinsic).inverse_transform(landmark)

    def covers(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> bool:
        """Whether ``landmark`` lies within the sensing range."""
        return self._sensing_range.contains(self.in_sensor_frame(pose, landmark))

    def predict_measurement(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> M:
        """``ẑ = h(x, l)`` alone, without Jacobians."""
        return self._model.project(self.in_sensor_frame(pose, landmark))

    def predict(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> MeasurementPrediction[M]:
        """``ẑ = h(T_bs⁻¹ T_wb⁻¹ l)``, chaining Jacobians through both transforms."""
        in_body = pose.inverse_transform_with_jacobians(landmark)
        in_sensor = self._extrinsic.inverse_transform_with_jacobians(in_body.point)
        dz_dbody = self._model.project_jacobian(in_sensor.point) @ in_sensor.wrt_point
        return MeasurementPrediction[M](
            measurement=self._model.project(in_sensor.point),
            wrt_pose=Matrix(dz_dbody @ in_body.wrt_transform),
            wrt_landmark=Matrix(dz_dbody @ in_body.wrt_point),
        )

    def residual(
        self,
        measurement: M,
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
    ) -> Vector:
        return measurement.residual(self.predict_measurement(pose, landmark))

    def linearize(
        self,
        measurement: M,
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
    ) -> MeasurementLinearization:
        predicted = self.predict(pose, landmark)
        return MeasurementLinearization(
            innovation=measurement.ominus(predicted.measurement),
            wrt_pose=predicted.wrt_pose,
            wrt_landmark=predicted.wrt_landmark,
            noise_covariance=self._model.covariance,
        )

    def initialize_landmark(
        self, measurement: M, pose: Pose[S, WorldFrame, BodyFrame]
    ) -> LandmarkInitialization[S] | None:
        """``l = T_wb T_bs h⁻¹(z)``, chaining Jacobians through both transforms;
        ``None`` if the model cannot invert a single reading."""
        if not isinstance(self._model, InvertiblePointMeasurementModel):
            return None
        model: InvertiblePointMeasurementModel[S, M] = self._model
        in_sensor = model.unproject(measurement)
        in_body = self._extrinsic.transform_with_jacobians(in_sensor)
        in_world = pose.transform_with_jacobians(in_body.point)
        wrt_measurement = Matrix(
            in_world.wrt_point
            @ in_body.wrt_point
            @ model.unproject_jacobian(measurement)
        )
        return LandmarkInitialization(
            position=in_world.point,
            wrt_pose=in_world.wrt_transform,
            measurement_covariance=Covariance.propagate(
                wrt_measurement, model.covariance
            ),
        )

    def ray(
        self, measurement: M, pose: Pose[S, WorldFrame, BodyFrame]
    ) -> Ray[S, WorldFrame] | None:
        direction = self._model.direction(measurement)
        if direction is None:
            return None
        sensor_pose = pose @ self._extrinsic
        return Ray(sensor_pose.position, Vector(sensor_pose.rotation @ direction))

    def sphere(
        self, measurement: M, pose: Pose[S, WorldFrame, BodyFrame]
    ) -> Sphere[S, WorldFrame] | None:
        distance = self._model.distance(measurement)
        if distance is None:
            return None
        return Sphere((pose @ self._extrinsic).position, distance)

    def measure(
        self,
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        rng: np.random.Generator,
    ) -> M | None:
        """Sample a noisy reading of ``landmark``, or ``None`` if out of range."""
        in_sensor = self.in_sensor_frame(pose, landmark)
        if not self._sensing_range.contains(in_sensor):
            return None
        noise = Gaussian.zero_mean(self._model.covariance).sample(rng)
        return self._model.project(in_sensor).oplus(noise)

    def observe(
        self,
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        tag: LandmarkId | None,
        rng: np.random.Generator,
    ) -> PointObservation[S, M] | None:
        measurement = self.measure(pose, landmark, rng)
        return None if measurement is None else PointObservation(self, measurement, tag)


class PointObservation[S: Space, M: Measurement[Any]](Observation[S]):
    """A reading ``M`` from a ``PointSensor[S, M]``; the two stay paired, so the
    measurement type can never be confused with another sensor's."""

    __slots__ = ("_measurement", "_sensor", "_tag")

    def __init__(
        self, sensor: PointSensor[S, M], measurement: M, tag: LandmarkId | None = None
    ) -> None:
        self._sensor = sensor
        self._measurement = measurement
        self._tag = tag

    @property
    def sensor(self) -> PointSensor[S, M]:
        return self._sensor

    @property
    def measurement(self) -> M:
        return self._measurement

    @property
    def tag(self) -> LandmarkId | None:
        return self._tag

    @property
    def sensor_name(self) -> str:
        return self._sensor.name

    @property
    def noise_covariance(self) -> Matrix:
        return self._sensor.model.covariance

    def residual(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> Vector:
        return self._sensor.residual(self._measurement, pose, landmark)

    def linearize(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> MeasurementLinearization:
        return self._sensor.linearize(self._measurement, pose, landmark)

    def initialize_landmark(
        self, pose: Pose[S, WorldFrame, BodyFrame]
    ) -> LandmarkInitialization[S] | None:
        return self._sensor.initialize_landmark(self._measurement, pose)

    def ray(self, pose: Pose[S, WorldFrame, BodyFrame]) -> Ray[S, WorldFrame] | None:
        return self._sensor.ray(self._measurement, pose)

    def sphere(
        self, pose: Pose[S, WorldFrame, BodyFrame]
    ) -> Sphere[S, WorldFrame] | None:
        return self._sensor.sphere(self._measurement, pose)

    def covers(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> bool:
        return self._sensor.covers(pose, landmark)

    def __repr__(self) -> str:
        return f"PointObservation(sensor={self.sensor_name!r}, measurement={self._measurement!r}, tag={self._tag})"
