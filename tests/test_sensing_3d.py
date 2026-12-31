import math
from typing import Any

import numpy as np
import pytest

from slamkit.core import BodyFrame, Matrix, SensorFrame, Spatial, Vector, WorldFrame
from slamkit.estimation.gaussian import AnalyticLinearizer, UnscentedLinearizer
from slamkit.geometry import SE3, SO3, NumericalJacobian, Point3
from slamkit.initialization import Sighting, TriangulatingInitializer
from slamkit.probability import Covariance
from slamkit.sensing import (
    CartesianModel3,
    Direction,
    DirectionModel,
    LandmarkInitialization,
    Measurement,
    MeasurementLinearization,
    PointMeasurementModel,
    PointObservation,
    PointSensor,
    RangeBearingElevation,
    RangeBearingElevationModel,
    SensingRange,
)

POSE = SE3[WorldFrame, BodyFrame](
    1.0, -2.0, 0.5, SO3[WorldFrame, BodyFrame].exp(Vector([0.2, -0.3, 0.7]))
)
LANDMARK = Point3[WorldFrame](4.0, 1.5, 2.0)
EXTRINSIC = SE3[BodyFrame, SensorFrame].exp(Vector([0.3, -0.1, 0.2, 0.4, 0.1, -0.5]))

CAMERA = PointSensor("direction", DirectionModel(0.01), extrinsic=EXTRINSIC)
INVERTIBLE: list[PointSensor[Spatial, Any]] = [
    PointSensor("spherical", RangeBearingElevationModel(0.1, 0.02, 0.03)),
    PointSensor(
        "spherical-offset",
        RangeBearingElevationModel(0.1, 0.02, 0.03),
        extrinsic=EXTRINSIC,
    ),
    PointSensor("cartesian-offset", CartesianModel3(0.1, 0.1, 0.2), EXTRINSIC),
]


class TestDirection:
    CASES = (
        Direction(1.0, 0.0, 0.0),
        Direction(0.0, 0.0, -1.0),
        Direction(1.0, 1.0, 1.0),
        Direction(-0.3, 2.0, 0.1),
    )

    @pytest.mark.parametrize("direction", CASES)
    @pytest.mark.parametrize("size", [0.0, 1e-9, 0.3, 3.0])
    def test_oplus_ominus_round_trip(self, direction: Direction, size: float) -> None:
        delta = Vector([0.6 * size, -0.8 * size])
        assert np.allclose(direction.oplus(delta).ominus(direction), delta, atol=1e-14)

    def test_ominus_measures_the_angle(self) -> None:
        difference = Direction(1.0, 0.0, 0.0).ominus(Direction(0.0, 5.0, 0.0))
        assert np.linalg.norm(difference) == pytest.approx(math.pi / 2)

    def test_opposite_directions_are_half_a_turn_apart(self) -> None:
        up, down = Direction(0.0, 0.0, 1.0), Direction(0.0, 0.0, -1.0)
        assert np.linalg.norm(up.ominus(down)) == pytest.approx(math.pi)

    def test_zero_vector_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            Direction(0.0, 0.0, 0.0)

    def test_residuals_against_nearby_predictions_share_their_axes(self) -> None:
        """The axes at the two predictions differ by a quarter turn or more; the
        residuals must not."""
        reading = Direction(1.0, 0.1, 0.1)
        a, b = Direction(1.0, 0.0, 1e-6), Direction(1.0, 1e-6, 0.0)
        assert np.linalg.norm(reading.ominus(a) - reading.ominus(b)) > 0.1
        assert np.allclose(reading.residual(a), reading.residual(b), atol=1e-5)


class TestRangeBearingElevation:
    def test_bearing_innovation_wraps(self) -> None:
        a = RangeBearingElevation(1.0, math.pi - 0.01, 0.2)
        b = RangeBearingElevation(1.0, -math.pi + 0.01, 0.1)
        assert np.allclose(a.ominus(b), [0.0, -0.02, 0.1])

    @pytest.mark.parametrize("elevation", [1.5, 1.7, -1.7, math.pi, 4.0, -4.6, 6.5])
    def test_elevation_folds_over_the_poles(self, elevation: float) -> None:
        """Past a pole the reading is put another way, but is of the same point."""
        reading = RangeBearingElevation(2.0, 0.4, elevation)
        horizontal = 2.0 * math.cos(elevation)
        point = RangeBearingElevationModel(0.1, 0.1, 0.1).unproject(reading)
        assert abs(reading.elevation) <= math.pi / 2
        assert np.allclose(
            point.to_vector(),
            [
                horizontal * math.cos(0.4),
                horizontal * math.sin(0.4),
                2.0 * math.sin(elevation),
            ],
        )

    def test_noise_over_the_pole_gives_what_the_sensor_would_read_there(self) -> None:
        model = RangeBearingElevationModel(0.1, 0.1, 0.1)
        pushed = RangeBearingElevation(5.0, 0.3, 1.55).oplus(Vector([0.0, 0.0, 0.05]))
        assert np.allclose(model.project(model.unproject(pushed)).ominus(pushed), 0.0)


@pytest.mark.parametrize("sensor", [*INVERTIBLE, CAMERA], ids=lambda s: s.name)
class TestPointSensor:
    jacobian = NumericalJacobian()

    def test_prediction_jacobians(
        self, sensor: PointSensor[Spatial, Measurement[Any]]
    ) -> None:
        prediction = sensor.predict(POSE, LANDMARK)
        assert np.allclose(
            self.jacobian(lambda x: sensor.predict(x, LANDMARK).measurement, POSE),
            prediction.wrt_pose,
            atol=1e-6,
        )
        assert np.allclose(
            self.jacobian(lambda lm: sensor.predict(POSE, lm).measurement, LANDMARK),
            prediction.wrt_landmark,
            atol=1e-6,
        )

    def test_ray_passes_through_landmark(
        self, sensor: PointSensor[Spatial, Measurement[Any]]
    ) -> None:
        ray = sensor.ray(sensor.predict(POSE, LANDMARK).measurement, POSE)
        assert ray is not None
        depth = ray.depth_of(LANDMARK)
        assert depth > 0.0
        assert np.allclose(ray.point_at(depth).to_vector(), LANDMARK.to_vector())

    def test_unscented_agrees_with_analytic_for_small_uncertainty(
        self, sensor: PointSensor[Spatial, Measurement[Any]]
    ) -> None:
        """Compared through ``HᵀR⁻¹H`` and ``HᵀR⁻¹ν``: what a filter does with a
        linearisation must not depend on the axes the innovation is written in."""
        reading = sensor.predict(POSE, Point3[WorldFrame](4.05, 1.45, 2.03)).measurement
        observation = PointObservation(sensor, reading)
        small = Matrix(np.eye(9) * 1e-8)
        exact, regressed = (
            linearizer.linearize_measurement(observation, POSE, LANDMARK, small)
            for linearizer in (AnalyticLinearizer(), UnscentedLinearizer())
        )
        for actual, expected in zip(
            self._normal_equations(regressed), self._normal_equations(exact)
        ):
            scale = float(np.max(np.abs(expected)))
            assert np.allclose(actual, expected, atol=2e-3 * scale)

    @staticmethod
    def _normal_equations(lin: MeasurementLinearization) -> tuple[Matrix, Vector]:
        h = np.hstack((lin.wrt_pose, lin.wrt_landmark))
        weighted = h.T @ np.linalg.inv(lin.noise_covariance)
        return Matrix(weighted @ h), Vector(weighted @ lin.innovation)


@pytest.mark.parametrize("sensor", INVERTIBLE, ids=lambda s: s.name)
class TestInvertibleSensor:
    jacobian = NumericalJacobian()

    def initialize(
        self,
        sensor: PointSensor[Spatial, Measurement[Any]],
        measurement: Measurement[Any],
        pose: SE3[WorldFrame, BodyFrame],
    ) -> LandmarkInitialization[Spatial]:
        initialization = sensor.initialize_landmark(measurement, pose)
        assert initialization is not None
        return initialization

    def test_initialization_inverts_prediction(
        self, sensor: PointSensor[Spatial, Measurement[Any]]
    ) -> None:
        measurement = sensor.predict(POSE, LANDMARK).measurement
        position = self.initialize(sensor, measurement, POSE).position
        assert np.allclose(position.to_vector(), LANDMARK.to_vector())

    def test_initialization_jacobians(
        self, sensor: PointSensor[Spatial, Measurement[Any]]
    ) -> None:
        measurement = sensor.predict(POSE, LANDMARK).measurement
        init = self.initialize(sensor, measurement, POSE)
        wrt_pose = self.jacobian(
            lambda x: self.initialize(sensor, measurement, x).position, POSE
        )
        assert np.allclose(wrt_pose, init.wrt_pose, atol=1e-6)
        wrt_measurement = self.jacobian(
            lambda z: self.initialize(sensor, z, POSE).position, measurement
        )
        assert np.allclose(
            Covariance.propagate(wrt_measurement, sensor.model.covariance),
            init.measurement_covariance,
            atol=1e-8,
        )


class TestTriangulation:
    def test_recovers_the_point_from_directions(self) -> None:
        sightings: list[Sighting[Spatial, None]] = []
        for x in (0.0, 1.5, 3.0):
            pose = POSE.oplus(Vector([x, 0.0, 0.3 * x, 0.0, 0.1 * x, 0.0]))
            reading = CAMERA.predict(pose, LANDMARK).measurement
            sightings.append(
                Sighting(
                    pose,
                    PointObservation(CAMERA, reading),
                    None,
                )
            )
        assert TriangulatingInitializer().initialize(sightings[:1]) is None
        initialization = TriangulatingInitializer().initialize(sightings)
        assert initialization is not None
        assert np.allclose(
            initialization.position.to_vector(), LANDMARK.to_vector(), atol=1e-6
        )
        assert [j.shape for j in initialization.wrt_poses] == [(3, 6)] * 3
        assert np.all(np.linalg.eigvalsh(initialization.measurement_covariance) > 0.0)


class TestSensingRange:
    def test_field_of_view_is_a_cone(self) -> None:
        sensing = SensingRange(max_range=5.0, field_of_view=math.pi / 2)
        assert sensing.contains(Point3[SensorFrame](3.0, 1.0, 1.0))
        assert not sensing.contains(Point3[SensorFrame](4.0, 3.0, 3.0))  # too far
        assert not sensing.contains(Point3[SensorFrame](1.0, 0.0, 1.1))  # too high
        assert not sensing.contains(Point3[SensorFrame](-1.0, 0.0, 0.0))  # behind


class TestSingularDirections:
    """At the sensor no direction is defined; straight above it, no bearing is."""

    AT = (0.0, 0.0, 0.0)
    ABOVE = (0.0, 0.0, 7.0)

    @pytest.mark.parametrize(
        ("model", "singularity"),
        [
            (DirectionModel(0.01), AT),
            (RangeBearingElevationModel(0.1, 0.01, 0.01), AT),
            (RangeBearingElevationModel(0.1, 0.01, 0.01), ABOVE),
        ],
        ids=["direction", "spherical-at", "spherical-above"],
    )
    def test_jacobian_is_exact_down_to_a_centimetre_and_bounded_below(
        self,
        model: PointMeasurementModel[Spatial, Measurement[Any]],
        singularity: tuple[float, float, float],
    ) -> None:
        def beside(distance: float) -> Point3[SensorFrame]:
            x, y, z = singularity
            return Point3[SensorFrame](x - 0.6 * distance, y + 0.8 * distance, z)

        for distance in (1.0, 0.1, 0.011):
            numeric = NumericalJacobian(1e-7)(model.project, beside(distance))
            analytic = model.project_jacobian(beside(distance))
            assert np.allclose(analytic, numeric, rtol=1e-6, atol=1e-6)
        for distance in (0.01, 1e-4, 1e-9, 0.0):
            fastest = np.linalg.norm(model.project_jacobian(beside(distance)), axis=1)
            assert float(fastest.max()) == pytest.approx(100.0)
            assert np.all(np.isfinite(model.project(beside(distance)).to_vector()))
