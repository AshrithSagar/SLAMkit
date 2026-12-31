import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import (
    BodyFrame,
    LandmarkId,
    Matrix,
    Planar,
    Space,
    Spatial,
    Vector,
    WorldFrame,
)
from slamkit.estimation import GraphSlam, PriorMap
from slamkit.geometry import SE2, SE3, NumericalJacobian, Point, Point2, Point3, Pose
from slamkit.initialization import (
    FallbackInitializer,
    LandmarkInitializer,
    LandmarkPlacement,
    Sighting,
    SingleShotInitializer,
    TriangulatingInitializer,
)
from slamkit.motion import Odometry, OdometryMotionModel
from slamkit.sensing import (
    BearingModel,
    DirectionModel,
    Measurement,
    PointObservation,
    PointSensor,
    RangeBearingModel,
)

LANDMARK = Point2[WorldFrame](5.0, 3.0)
BEARING = PointSensor("cam", BearingModel(math.radians(0.5)))
RANGE_BEARING = PointSensor("rb", RangeBearingModel(0.1, 0.01))


def look_from[M: Measurement[Any]](
    sensor: PointSensor[Planar, M], *xs: float
) -> list[Sighting[Planar, None]]:
    """Noise-free sightings of ``LANDMARK`` from poses along the x-axis."""
    result: list[Sighting[Planar, None]] = []
    for x in xs:
        pose = SE2[WorldFrame, BodyFrame](x, 0.0, 0.3)
        measurement = sensor.predict(pose, LANDMARK).measurement
        result.append(
            Sighting(
                pose,
                PointObservation(sensor, measurement),
                None,
            )
        )
    return result


def look_from_in_space(*xs: float) -> list[Sighting[Spatial, None]]:
    """The same with a camera in space."""
    camera = PointSensor("cam", DirectionModel(math.radians(0.5)))
    landmark = Point3[WorldFrame](5.0, 3.0, 1.0)
    poses = [
        SE3[WorldFrame, BodyFrame].exp(Vector([x, 0.0, 0.1 * x, 0.1 * x, 0.0, 0.3]))
        for x in xs
    ]
    return [
        Sighting(
            pose,
            PointObservation(camera, camera.predict(pose, landmark).measurement),
            None,
        )
        for pose in poses
    ]


LOOKS_IN_SPACE = look_from_in_space(0.0, 1.0, 2.0, 4.0)


class TestSingleShot:
    def test_inverts_an_invertible_reading(self) -> None:
        initialization = SingleShotInitializer().initialize(
            look_from(RANGE_BEARING, 0.0)
        )
        assert initialization is not None
        assert np.allclose(initialization.position.to_vector(), LANDMARK.to_vector())

    def test_waits_on_a_bearing(self) -> None:
        assert SingleShotInitializer().initialize(look_from(BEARING, 0.0, 4.0)) is None


class TestTriangulation:
    def test_recovers_the_point_from_bearings(self) -> None:
        initialization = TriangulatingInitializer().initialize(
            look_from(BEARING, 0.0, 2.0, 4.0)
        )
        assert initialization is not None
        assert np.allclose(
            initialization.position.to_vector(), LANDMARK.to_vector(), atol=1e-6
        )
        assert np.all(np.linalg.eigvalsh(initialization.measurement_covariance) > 0.0)

    def test_waits_for_parallax(self) -> None:
        nearby = look_from(BEARING, 0.0, 0.05)
        assert (
            TriangulatingInitializer(min_parallax=math.radians(5.0)).initialize(nearby)
            is None
        )

    def test_waits_for_enough_sightings(self) -> None:
        assert TriangulatingInitializer().initialize(look_from(BEARING, 0.0)) is None

    def test_more_baseline_means_less_uncertainty(self) -> None:
        short = TriangulatingInitializer(min_parallax=0.0).initialize(
            look_from(BEARING, 0.0, 1.0)
        )
        long = TriangulatingInitializer(min_parallax=0.0).initialize(
            look_from(BEARING, 0.0, 4.0)
        )
        assert short is not None and long is not None
        assert np.trace(long.measurement_covariance) < np.trace(
            short.measurement_covariance
        )


@pytest.mark.parametrize(
    ("space", "sightings"),
    [("plane", look_from(BEARING, 0.0, 1.0, 2.0, 4.0)), ("space", LOOKS_IN_SPACE)],
)
class TestPlacement:
    """What a placement says about the poses, in the plane and in space."""

    DELTAS = tuple(np.random.default_rng(0).normal(0.0, 1e-4, (4, 6)))

    def moved(
        self, sightings: Sequence[Sighting[Any, None]], sign: float
    ) -> list[Sighting[Any, None]]:
        """The same readings, from poses that are ``DELTAS`` away."""
        return [
            replace(s, pose=s.pose.oplus(Vector(sign * delta[: s.pose.DOF])))
            for s, delta in zip(sightings, self.DELTAS, strict=True)
        ]

    def place(self, sightings: Sequence[Sighting[Any, None]]) -> LandmarkPlacement[Any]:
        placement = TriangulatingInitializer().initialize(sightings)
        assert placement is not None
        return placement

    def test_pose_jacobians(
        self, space: str, sightings: Sequence[Sighting[Any, None]]
    ) -> None:
        placement = self.place(sightings)
        assert len(placement.wrt_poses) == len(sightings)
        for i, sighting in enumerate(sightings):

            def position(pose: Pose[Any, WorldFrame, BodyFrame], i: int = i) -> Any:
                others = list(sightings)
                others[i] = replace(others[i], pose=pose)
                return self.place(others).position

            numeric = NumericalJacobian()(position, sighting.pose)
            assert np.allclose(numeric, placement.wrt_poses[i], atol=1e-5)

    def test_errors_of_the_poses_explain_that_of_the_landmark(
        self, space: str, sightings: Sequence[Sighting[Any, None]]
    ) -> None:
        """The true poses are ``DELTAS`` away from those that the readings are
        attributed to, and there is no other error."""
        truth = self.place(sightings).position
        placement = self.place(self.moved(sightings, -1.0))
        constraint = placement.constraint
        assert constraint is not None
        deltas = [Vector(d[: sightings[0].pose.DOF]) for d in self.DELTAS]
        shift = sum(j @ d for j, d in zip(placement.wrt_poses, deltas, strict=True))
        misfit = sum(j @ d for j, d in zip(constraint.wrt_poses, deltas, strict=True))
        error = truth.ominus(placement.position)
        assert np.linalg.norm(error - shift) < 0.01 * np.linalg.norm(error)
        assert np.linalg.norm(constraint.innovation) > 1e-3
        assert np.linalg.norm(constraint.innovation - misfit) < 0.01 * np.linalg.norm(
            constraint.innovation
        )

    def test_readings_are_used_up_exactly(
        self, space: str, sightings: Sequence[Sighting[Any, None]]
    ) -> None:
        """Every reading goes into the landmark or into the constraint."""
        placement = self.place(sightings)
        constraint = placement.constraint
        assert constraint is not None
        readings = sum(s.observation.noise_covariance.shape[0] for s in sightings)
        assert readings == placement.position.DOF + constraint.innovation.shape[0]


def test_two_bearings_in_the_plane_leave_nothing_to_learn_about_the_poses() -> None:
    placement = TriangulatingInitializer().initialize(look_from(BEARING, 0.0, 4.0))
    assert placement is not None
    assert placement.constraint is None


def test_single_shot_depends_on_the_newest_pose_only() -> None:
    placement = SingleShotInitializer().initialize(look_from(RANGE_BEARING, 0.0, 1.0))
    assert placement is not None
    assert placement.constraint is None
    earlier, newest = placement.wrt_poses
    assert not np.any(earlier)
    assert np.any(newest)


def look_from_both_sides(
    space: type[Planar | Spatial],
    offset: float,
    rng: np.random.Generator,
    *others: tuple[float, float],
) -> tuple[Point[Any, WorldFrame], list[Sighting[Any, None]]]:
    """Noisy readings of a landmark almost on the line between two viewpoints: the
    rays meet nearly head-on, and leave open where on that line it is. ``others`` are
    further viewpoints."""
    sensor: PointSensor[Any, Any]
    landmark: Point[Any, WorldFrame]
    poses: list[Pose[Any, WorldFrame, BodyFrame]]
    viewpoints = ((0.0, 0.0), (8.0, 0.0), *others)
    if space is Planar:
        sensor = PointSensor("cam", BearingModel(math.radians(1.0)))
        landmark = Point2[WorldFrame](4.0, offset)
        poses = [SE2[WorldFrame, BodyFrame](x, y, 0.0) for x, y in viewpoints]
    else:
        sensor = PointSensor("cam", DirectionModel(math.radians(1.0)))
        landmark = Point3[WorldFrame](4.0, offset, 0.0)
        poses = [SE3[WorldFrame, BodyFrame](x, y, 0.0) for x, y in viewpoints]
    sightings: list[Sighting[Any, None]] = []
    for pose in poses:
        reading = sensor.observe(pose, landmark, None, rng)
        assert reading is not None
        sightings.append(Sighting(pose, reading, None))
    return landmark, sightings


@pytest.mark.parametrize("space", [Planar, Spatial])
class TestOpposedRays:
    @pytest.mark.parametrize("offset", [0.03, 0.1, 0.3])
    def test_count_as_no_parallax(
        self, space: type[Planar | Spatial], offset: float
    ) -> None:
        rng = np.random.default_rng(0)
        for _ in range(50):
            _, sightings = look_from_both_sides(space, offset, rng)
            assert TriangulatingInitializer().initialize(sightings) is None

    @pytest.mark.parametrize("offset", [0.03, 0.1, 0.3])
    def test_are_refused_after_refinement_too(
        self, space: type[Planar | Spatial], offset: float
    ) -> None:
        """Without the parallax test, the refinement alone has to notice."""
        initializer = TriangulatingInitializer(min_parallax=0.0)
        rng = np.random.default_rng(1)
        for _ in range(100):
            landmark, sightings = look_from_both_sides(space, offset, rng)
            placement = initializer.initialize(sightings)
            if placement is None:
                continue
            assert placement.position.distance_to(landmark) < 2.0
            for sighting in sightings:
                ray = sighting.observation.ray(sighting.pose)
                assert ray is not None
                assert ray.depth_of(placement.position) > 0.0

    def test_are_no_obstacle_beside_a_view_from_the_side(
        self, space: type[Planar | Spatial]
    ) -> None:
        landmark, sightings = look_from_both_sides(
            space, 0.1, np.random.default_rng(2), (4.0, -3.0)
        )
        placement = TriangulatingInitializer().initialize(sightings)
        assert placement is not None
        assert placement.position.distance_to(landmark) < 0.5


class TestFallback:
    def test_prefers_single_shot_then_triangulates(self) -> None:
        standard = FallbackInitializer.standard()
        assert standard.initialize(look_from(RANGE_BEARING, 0.0)) is not None
        assert standard.initialize(look_from(BEARING, 0.0)) is None
        assert standard.initialize(look_from(BEARING, 0.0, 4.0)) is not None


class _Listener(LandmarkInitializer):
    """Never places anything; remembers the poses it was last asked about."""

    def __init__(self) -> None:
        self.poses: list[object] = []

    def initialize[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> LandmarkPlacement[S] | None:
        self.poses = [sighting.pose for sighting in sightings]
        return None


def test_graph_places_a_landmark_from_its_corrected_poses() -> None:
    """The robot moved 1.2 m a step where odometry says 1 m. A surveyed landmark
    tells, and the poses that saw the pending one are corrected."""
    listener = _Listener()
    known, pending = LandmarkId(0), LandmarkId(1)
    where = Point2[WorldFrame](9.0, 4.0)
    slam = GraphSlam(
        OdometryMotionModel(translation_noise=0.1),
        KnownCorrespondence(),
        initializer=listener,
        prior_map=PriorMap.surveyed({known: where}, Matrix(np.eye(2) * 1e-6)),
    )
    rng = np.random.default_rng(0)
    for step in range(1, 5):
        true = SE2[WorldFrame, BodyFrame](1.2 * step, 0.0, 0.0)
        beacon = RANGE_BEARING.observe(true, where, known, rng)
        sighting = BEARING.observe(true, LANDMARK, pending, rng)
        assert beacon is not None and sighting is not None
        slam.predict(Odometry(1.0, 0.0, 0.0))
        corrected = slam.trajectory()
        slam.update([beacon, sighting])
        assert len(listener.poses) == step
        for recalled, pose in zip(listener.poses, corrected[1:], strict=True):
            assert recalled is pose
