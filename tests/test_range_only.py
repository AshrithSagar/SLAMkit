"""Sensors that measure only a distance, and placing landmarks without a direction."""

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import (
    BodyFrame,
    LandmarkId,
    Matrix,
    Planar,
    SensorFrame,
    Space,
    Spatial,
    Vector,
    WorldFrame,
)
from slamkit.estimation import (
    EkfSlam,
    FastSlam,
    GraphSlam,
    SlamEstimator,
    UkfSlam,
)
from slamkit.estimation.particle import ObservationProposal
from slamkit.evaluation import Evaluator
from slamkit.geometry import (
    SE2,
    SE3,
    NumericalJacobian,
    Point,
    Point2,
    Point3,
    Pose,
    Sphere,
)
from slamkit.initialization import (
    FallbackInitializer,
    Sighting,
    TriangulatingInitializer,
    TrilateratingInitializer,
)
from slamkit.motion import (
    Odometry,
    OdometryMotionModel,
    OdometryMotionModel3,
)
from slamkit.pipeline import SlamRunner
from slamkit.sensing import (
    BearingModel,
    PointObservation,
    PointSensor,
    Range,
    RangeBearingModel,
    RangeModel,
    RangeModel3,
    SensingRange,
)
from slamkit.simulation import CircularPath, HelixPath, LandmarkWorld, Simulator

type SomeSensor = PointSensor[Any, Any]

FLAT: PointSensor[Planar, Range] = PointSensor(
    "uwb", RangeModel(0.1), extrinsic=SE2[BodyFrame, SensorFrame](0.3, -0.2, 0.5)
)
SOLID: PointSensor[Spatial, Range] = PointSensor(
    "uwb",
    RangeModel3(0.1),
    extrinsic=SE3[BodyFrame, SensorFrame].exp(Vector([0.3, -0.2, 0.1, 0.4, 0.5, 0.6])),
)
POSE = SE2[WorldFrame, BodyFrame](1.0, -2.0, 0.7)
POSE3 = SE3[WorldFrame, BodyFrame].exp(Vector([1.0, 2.0, 3.0, 0.5, -0.4, 0.3]))


def look[S: Space](
    sensor: PointSensor[S, Any],
    poses: Sequence[Pose[S, WorldFrame, BodyFrame]],
    landmark: Point[S, WorldFrame],
    rng: np.random.Generator | None = None,
) -> list[Sighting[S, None]]:
    """What the sensor reads from each pose, without noise unless there is an ``rng``."""
    sightings: list[Sighting[S, None]] = []
    for pose in poses:
        if rng is None:
            reading = sensor.predict_measurement(pose, landmark)
        else:
            reading = sensor.measure(pose, landmark, rng)
        assert reading is not None
        sightings.append(Sighting(pose, PointObservation(sensor, reading), None))
    return sightings


def arc(count: int, bend: float) -> list[Pose[Planar, WorldFrame, BodyFrame]]:
    """A path that turns by ``bend`` at every step of 1 m."""
    step = SE2[BodyFrame, BodyFrame](1.0, 0.0, bend)
    poses: list[Pose[Planar, WorldFrame, BodyFrame]] = [SE2[WorldFrame, BodyFrame]()]
    for _ in range(count - 1):
        poses.append(poses[-1] @ step)
    return poses


def spiral(count: int) -> list[Pose[Spatial, WorldFrame, BodyFrame]]:
    step = SE3[BodyFrame, BodyFrame].exp(Vector([1.0, 0.0, 0.8, 0.0, 0.3, 0.6]))
    poses: list[Pose[Spatial, WorldFrame, BodyFrame]] = [SE3[WorldFrame, BodyFrame]()]
    for _ in range(count - 1):
        poses.append(poses[-1] @ step)
    return poses


class TestSensor:
    @staticmethod
    def check[S: Space](
        sensor: PointSensor[S, Range],
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
    ) -> None:
        jacobian, predicted = NumericalJacobian(), sensor.predict(pose, landmark)
        assert np.allclose(
            jacobian(lambda x: sensor.predict_measurement(x, landmark), pose),
            predicted.wrt_pose,
            atol=1e-6,
        )
        assert np.allclose(
            jacobian(lambda lm: sensor.predict_measurement(pose, lm), landmark),
            predicted.wrt_landmark,
            atol=1e-6,
        )
        reading = predicted.measurement
        assert sensor.initialize_landmark(reading, pose) is None
        assert sensor.ray(reading, pose) is None
        sphere = sensor.sphere(reading, pose)
        assert sphere is not None
        assert sphere.center.distance_to(landmark) == pytest.approx(sphere.radius)

    def test_in_the_plane(self) -> None:
        self.check(FLAT, POSE, Point2[WorldFrame](4.0, 1.5))

    def test_in_space(self) -> None:
        self.check(SOLID, POSE3, Point3[WorldFrame](5.0, 1.0, 4.0))

    def test_what_other_sensors_say_about_the_distance(self) -> None:
        landmark = Point2[WorldFrame](4.0, 1.5)
        lidar = PointSensor("lidar", RangeBearingModel(0.1, 0.1))
        camera = PointSensor("camera", BearingModel(0.1))
        (seen,) = look(lidar, [POSE], landmark)
        sphere = seen.observation.sphere(POSE)
        assert sphere is not None
        assert sphere.radius == pytest.approx(POSE.position.distance_to(landmark))
        (seen,) = look(camera, [POSE], landmark)
        assert seen.observation.sphere(POSE) is None


class TestSphere:
    @pytest.mark.parametrize("kind", [Point2[WorldFrame], Point3[WorldFrame]])
    def test_common_points(self, kind: type[Point[Any, WorldFrame]]) -> None:
        """Exact, and one of the two is where the distances were measured to."""
        rng = np.random.default_rng(0)
        for _ in range(20):
            point = kind.from_vector(Vector(rng.normal(0.0, 5.0, kind.DOF)))
            centers = [
                kind.from_vector(Vector(rng.normal(0.0, 2.0, kind.DOF)))
                for _ in range(6)
            ]
            spheres = [Sphere(c, c.distance_to(point)) for c in centers]
            found = Sphere.common_points(spheres)
            assert min(p.distance_to(point) for p in found) < 1e-6

    def test_centres_on_a_line_leave_two_points(self) -> None:
        point = Point2[WorldFrame](2.0, 3.0)
        centers = [Point2[WorldFrame](float(x), 0.0) for x in range(4)]
        spheres = [Sphere(c, c.distance_to(point)) for c in centers]
        found = {
            (round(float(x), 9), round(float(y), 9))
            for x, y in (p.to_vector() for p in Sphere.common_points(spheres))
        }
        assert found == {(2.0, 3.0), (2.0, -3.0)}
        (mirrored,) = Sphere.mirror_images(point, spheres)
        assert np.allclose(mirrored.to_vector(), [2.0, -3.0])

    def test_centres_in_one_place_say_nothing(self) -> None:
        center = Point2[WorldFrame](1.0, 1.0)
        assert Sphere.common_points([Sphere(center, 2.0)] * 3) == ()

    def test_mirror_images_in_space(self) -> None:
        centers = [Point3[WorldFrame](float(x), 0.1 * x * x, 0.0) for x in range(5)]
        point = Point3[WorldFrame](2.0, 3.0, 4.0)
        images = Sphere.mirror_images(point, [Sphere(c, 1.0) for c in centers])
        assert len(images) == 3
        assert any(np.allclose(p.to_vector(), [2.0, 3.0, -4.0]) for p in images)


class TestTrilateration:
    LANDMARK = Point2[WorldFrame](7.0, -3.0)
    LANDMARK3 = Point3[WorldFrame](3.0, 5.0, -2.0)
    initializer = TrilateratingInitializer()

    def test_recovers_the_landmark(self) -> None:
        placement = self.initializer.initialize(look(FLAT, arc(8, 0.3), self.LANDMARK))
        assert placement is not None
        assert placement.position.distance_to(self.LANDMARK) < 1e-6

    def test_recovers_the_landmark_in_space(self) -> None:
        placement = self.initializer.initialize(look(SOLID, spiral(10), self.LANDMARK3))
        assert placement is not None
        assert placement.position.distance_to(self.LANDMARK3) < 1e-6

    def test_waits_while_the_path_is_straight(self) -> None:
        """However many readings there are, and however good."""
        exact = PointSensor("uwb", RangeModel(1e-4))
        sightings = look(exact, arc(20, 0.0), self.LANDMARK)
        assert self.initializer.initialize(sightings) is None

    def test_waits_for_ever_on_a_plane_in_space(self) -> None:
        exact = PointSensor("uwb", RangeModel3(1e-4))
        flat: list[Pose[Spatial, WorldFrame, BodyFrame]] = [
            SE3[WorldFrame, BodyFrame](math.cos(a), math.sin(a), 0.0)
            for a in np.linspace(0.0, 6.0, 20)
        ]
        assert self.initializer.initialize(look(exact, flat, self.LANDMARK3)) is None

    @pytest.mark.parametrize("count", [0, 1, 2])
    def test_waits_for_enough_readings(self, count: int) -> None:
        sightings = look(FLAT, arc(8, 0.9)[:count], self.LANDMARK)
        assert self.initializer.initialize(sightings) is None

    def test_a_wider_spread_is_accepted_only_on_request(self) -> None:
        sightings = look(FLAT, arc(5, 0.3), self.LANDMARK)
        strict, lax = (
            TrilateratingInitializer(max_spread=spread, min_advantage=0.0)
            for spread in (0.01, 1.0)
        )
        assert strict.initialize(sightings) is None
        assert lax.initialize(sightings) is not None

    def test_leaves_other_sensors_alone(self) -> None:
        camera = PointSensor("camera", BearingModel(0.01))
        sightings = look(camera, arc(8, 0.3), self.LANDMARK)
        assert self.initializer.initialize(sightings) is None
        assert (
            TriangulatingInitializer().initialize(
                look(FLAT, arc(8, 0.3), self.LANDMARK)
            )
            is None
        )

    def test_a_bearing_in_between_helps(self) -> None:
        """It has no sphere, but tells the two sides of a straight path apart."""
        camera = PointSensor("camera", BearingModel(0.01))
        path = arc(8, 0.0)
        ranges = look(FLAT, path, self.LANDMARK)
        assert self.initializer.initialize(ranges) is None
        both = [*look(camera, path[:1], self.LANDMARK), *ranges]
        placement = self.initializer.initialize(both)
        assert placement is not None
        assert placement.position.distance_to(self.LANDMARK) < 1e-6

    def test_picks_the_right_side_and_knows_how_well(self) -> None:
        """With exact poses the squared error in standard deviations averages two."""
        rng = np.random.default_rng(0)
        squares: list[float] = []
        for _ in range(300):
            angle, distance = rng.uniform(-math.pi, math.pi), rng.uniform(3.0, 8.0)
            landmark = Point2[WorldFrame](
                distance * math.cos(angle), distance * math.sin(angle)
            )
            placement = self.initializer.initialize(
                look(FLAT, arc(10, 0.25), landmark, rng)
            )
            if placement is None:
                continue
            error = placement.position.ominus(landmark)
            squares.append(
                float(error @ np.linalg.solve(placement.measurement_covariance, error))
            )
        assert len(squares) > 150
        assert np.mean(squares) == pytest.approx(2.0, abs=0.4)

    def test_dependence_on_every_pose(self) -> None:
        """Against placing the landmark again from poses that are slightly off."""
        poses = arc(6, 0.4)
        sightings = look(FLAT, poses, self.LANDMARK)
        placement = self.initializer.initialize(sightings)
        assert placement is not None
        for i, axis in itertools.product(range(len(poses)), range(3)):
            delta = Vector(1e-4 * np.eye(3)[axis])
            moved = list(sightings)
            moved[i] = Sighting(poses[i].oplus(delta), sightings[i].observation, None)
            again = self.initializer.initialize(moved)
            assert again is not None
            change = again.position.ominus(placement.position) / 1e-4
            assert np.allclose(change, placement.wrt_poses[i][:, axis], atol=2e-2)

    def test_goes_with_the_other_initializers(self) -> None:
        every = FallbackInitializer(
            TriangulatingInitializer(), TrilateratingInitializer()
        )
        camera: SomeSensor = PointSensor("camera", BearingModel(0.01))
        for sensor in (camera, FLAT):
            placement = every.initialize(look(sensor, arc(8, 0.3), self.LANDMARK))
            assert placement is not None
            assert placement.position.distance_to(self.LANDMARK) < 1e-6

    def test_spread_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            TrilateratingInitializer(max_spread=0.0)


MOTION = OdometryMotionModel(0.05, 0.05, drift_per_meter=0.02)
INITIALIZER = TrilateratingInitializer()
KNOWN = KnownCorrespondence()

ESTIMATORS: dict[str, Callable[[], SlamEstimator[Planar, Odometry]]] = {
    "ekf": lambda: EkfSlam(MOTION, KNOWN, initializer=INITIALIZER),
    "ukf": lambda: UkfSlam(MOTION, KNOWN, initializer=INITIALIZER),
    "fastslam2": lambda: FastSlam(
        MOTION,
        KNOWN,
        np.random.default_rng(1),
        num_particles=10,
        proposal=ObservationProposal(),
        initializer=INITIALIZER,
    ),
    "graph": lambda: GraphSlam(
        MOTION, KNOWN, optimize_every=8, initializer=INITIALIZER
    ),
}


# The iterated EKF is missing on purpose. It runs, but is less accurate than the EKF
# here: see docs/concepts/beliefs.md.
@pytest.mark.parametrize("name", ESTIMATORS)
def test_range_only_slam_in_the_plane(name: str) -> None:
    beacons = PointSensor(
        "uwb", RangeModel(0.1), sensing_range=SensingRange(max_range=10.0)
    )
    world = LandmarkWorld.ring(10, radius=9.0)
    path = CircularPath(radius=6.0, steps_per_loop=24, loops=2)
    dataset = Simulator(world, MOTION, [beacons], np.random.default_rng(3)).run(
        path.odometry()
    )
    truth = dataset.ground_truth
    assert truth is not None
    pose = dataset.initial_pose
    drift: list[float] = []
    for step, true in zip(dataset, truth.trajectory[1:], strict=True):
        pose = MOTION.predict(pose, step.control)
        drift.append(pose.position.distance_to(true.position))
    result = SlamRunner(ESTIMATORS[name](), runtime_checks=False).run(dataset)
    report = Evaluator().evaluate(result, truth)
    assert report.landmarks_matched >= 0.8 * len(world)
    assert report.position_rmse < 0.6 * float(np.sqrt(np.mean(np.square(drift))))


def test_range_only_slam_in_space() -> None:
    """With odometry that drifts less than the path climbs: see the initialiser."""
    motion = OdometryMotionModel3(0.02, 0.002, drift_per_meter=0.001)
    beacons = PointSensor("uwb", RangeModel3(0.05))
    world = LandmarkWorld.uniform_in_space(
        8, np.random.default_rng(0), (-8.0, 8.0), (-2.0, 14.0), (-4.0, 12.0)
    )
    path = HelixPath(radius=6.0, climb_per_loop=8.0, steps_per_loop=18)
    dataset = Simulator(world, motion, [beacons], np.random.default_rng(3)).run(
        path.odometry()
    )
    assert dataset.ground_truth is not None
    slam = EkfSlam(
        motion,
        KNOWN,
        initial_covariance=Matrix(1e-6 * np.eye(6)),
        initializer=INITIALIZER,
    )
    result = SlamRunner(slam, runtime_checks=False).run(dataset)
    report = Evaluator().evaluate(result, dataset.ground_truth)
    assert report.landmarks_matched >= 6
    assert report.landmark_rmse < 1.0


def test_tag_travels_with_the_reading() -> None:
    reading = FLAT.observe(
        POSE,
        Point2[WorldFrame](3.0, 1.0),
        LandmarkId(4),
        np.random.default_rng(0),
    )
    assert reading is not None and reading.tag == LandmarkId(4)
