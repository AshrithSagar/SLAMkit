"""Landmarks that wait for parallax enter a Kalman filter with the correlation to
every pose that saw them, so the filter knows what the graph knows."""

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest
from typingkit.core import RuntimeOptions

from slamkit.association import KnownCorrespondence
from slamkit.core import Matrix, Vector
from slamkit.estimation import (
    EkfSlam,
    GaussianSlam,
    GraphSlam,
    MahalanobisMerging,
    UkfSlam,
)
from slamkit.estimation.gaussian import PoseStamp
from slamkit.motion import (
    MotionModel,
    OdometryMotionModel,
    OdometryMotionModel3,
)
from slamkit.pipeline import Dataset
from slamkit.probability import ChiSquare, Covariance, Innovation
from slamkit.sensing import (
    BearingModel,
    DirectionModel,
    PointSensor,
    RangeBearingModel,
    SensingRange,
)
from slamkit.simulation import CircularPath, HelixPath, LandmarkWorld, Simulator
from slamkit.visualization import GaussianSource

NEARBY = SensingRange(max_range=12.0)


@pytest.fixture(autouse=True)
def without_shape_checks() -> Iterator[None]:
    """Like ``SlamRunner(..., runtime_checks=False)``: these are many runs."""
    with RuntimeOptions.scoped(validate=False):
        yield


@dataclass(frozen=True, slots=True)
class Camera:
    """A robot with a camera, all of whose noise scales together."""

    motion_model: MotionModel[Any, Any]
    sensor: PointSensor[Any, Any]
    world: LandmarkWorld[Any]
    controls: tuple[Any, ...]
    prior: Matrix

    @classmethod
    def in_the_plane(cls, scale: float) -> Camera:
        return cls(
            OdometryMotionModel(0.05 * scale, 0.05 * scale, 0.01 * scale, 1e-3 * scale),
            PointSensor(
                "camera", BearingModel(math.radians(scale)), sensing_range=NEARBY
            ),
            LandmarkWorld.uniform(
                12, np.random.default_rng(0), (-8.0, 12.0), (-4.0, 16.0)
            ),
            tuple(CircularPath(6.0, steps_per_loop=18, loops=2).odometry()),
            Matrix(np.eye(3) * (1e-3 * scale) ** 2),
        )

    @classmethod
    def in_space(cls, scale: float) -> Camera:
        return cls(
            OdometryMotionModel3(
                0.05 * scale, 0.05 * scale, 0.01 * scale, 1e-3 * scale
            ),
            PointSensor(
                "camera", DirectionModel(math.radians(scale)), sensing_range=NEARBY
            ),
            LandmarkWorld.uniform_in_space(
                12, np.random.default_rng(0), (-8.0, 12.0), (-4.0, 16.0), (-4.0, 10.0)
            ),
            tuple(HelixPath(6.0, 3.0, steps_per_loop=18, loops=2).odometry()),
            Matrix(np.eye(6) * (1e-3 * scale) ** 2),
        )

    def drive(self, seed: int) -> Dataset[Any, Any]:
        return Simulator(
            self.world, self.motion_model, [self.sensor], np.random.default_rng(seed)
        ).run(self.controls)

    def filter(
        self, kind: type[EkfSlam[Any, Any] | UkfSlam[Any, Any]], **options: Any
    ) -> GaussianSlam[Any, Any]:
        return kind(
            self.motion_model,
            KnownCorrespondence(),
            initial_covariance=self.prior.copy(),
            **options,
        )


CAMERAS: Mapping[str, Callable[[float], Camera]] = {
    "plane": Camera.in_the_plane,
    "space": Camera.in_space,
}
in_both_spaces = pytest.mark.parametrize("space", CAMERAS)


def disagreement(camera: Camera, slam: GaussianSlam[Any, Any]) -> float:
    """How far the filter's final pose covariance is from the graph's marginal,
    relative to the latter."""
    graph = GraphSlam(
        camera.motion_model,
        KnownCorrespondence(),
        optimize_every=12,
        prior_covariance=camera.prior,
    )
    for step in camera.drive(seed=0):
        slam.step(step.control, step.observations)
        graph.step(step.control, step.observations)
    graph.optimize()
    assert set(slam.landmark_ids()) == set(graph.landmark_ids())
    marginal = graph.covariance([])
    difference = slam.state.pose_covariance - marginal
    return float(np.linalg.norm(difference) / np.linalg.norm(marginal))


@pytest.mark.parametrize("kind", [EkfSlam, UkfSlam])
@in_both_spaces
def test_covariance_approaches_the_graphs_as_noise_shrinks(
    space: str, kind: type[EkfSlam[Any, Any] | UkfSlam[Any, Any]]
) -> None:
    """The two linearise at different points, and that is the only difference: the
    filter loses no information, and counts none twice."""
    gaps: list[float] = []
    for scale in (0.5, 0.05):
        camera = CAMERAS[space](scale)
        gaps.append(disagreement(camera, camera.filter(kind)))
    assert gaps[1] < 0.02
    assert gaps[1] < 0.2 * gaps[0]


@in_both_spaces
def test_landmarks_enter_the_map_with_an_honest_covariance(space: str) -> None:
    """The last landmark that each run adds, because it is the one that most drift has
    gone into. One per run, so that the errors are independent and the sum of
    their squares is χ²-distributed."""
    camera = CAMERAS[space](0.25)
    squares: list[float] = []
    dof = 0
    for seed in range(30):
        slam = camera.filter(EkfSlam)
        newest: Innovation | None = None
        for step in camera.drive(seed):
            known = set(slam.landmark_ids())
            slam.step(step.control, step.observations)
            for landmark_id in set(slam.landmark_ids()) - known:
                error = camera.world.landmarks[landmark_id].ominus(
                    slam.landmark(landmark_id)
                )
                newest = Innovation(error, slam.state.landmark_covariance(landmark_id))
        assert newest is not None
        squares.append(newest.mahalanobis_squared())
        dof += newest.dim
    low, high = (ChiSquare.quantile(p, dof) for p in (0.005, 0.995))
    assert low < sum(squares) < high


class TestClones:
    @in_both_spaces
    def test_a_clone_stays_where_the_pose_was(self, space: str) -> None:
        camera = CAMERAS[space](1.0)
        slam = camera.filter(EkfSlam)
        start, stamp = slam.state.pose, slam.state.now
        prior = slam.state.pose_covariance.copy()
        slam.state.retain_poses([stamp])
        motion = camera.motion_model.linearize(start, camera.controls[0])
        slam.predict(camera.controls[0])
        state, dof = slam.state, start.DOF
        assert state.now == PoseStamp(1)
        assert state.pose_at(stamp) == start
        assert state.pose_at(state.now) == state.pose
        f = motion.wrt_pose
        expected = np.block(
            [
                [Covariance.propagate(f, prior) + motion.noise_covariance, f @ prior],
                [prior @ f.T, prior],
            ]
        )
        assert state.covariance.shape == (2 * dof, 2 * dof)
        assert np.allclose(state.covariance, expected, rtol=1e-12, atol=1e-18)

    @in_both_spaces
    def test_kept_only_while_a_pending_sighting_needs_them(self, space: str) -> None:
        camera = CAMERAS[space](1.0)
        slam = camera.filter(EkfSlam)
        used = 0
        for step in camera.drive(seed=0):
            slam.step(step.control, step.observations)
            used = max(used, len(slam.state.clones))
            assert bool(slam.state.clones) == bool(slam.pending_landmarks)
        assert used > 1
        assert not slam.pending_landmarks
        state = slam.state
        size = next(iter(state.landmarks.values())).DOF
        assert state.dim == state.pose.DOF + size * len(state.landmarks)

    def test_an_undelayed_landmark_needs_none(self) -> None:
        camera = replace(
            Camera.in_the_plane(1.0),
            sensor=PointSensor("lidar", RangeBearingModel(0.1, 0.02)),
        )
        slam = camera.filter(EkfSlam)
        for step in camera.drive(seed=0):
            slam.step(step.control, step.observations)
            assert not slam.state.clones

    def test_their_number_is_bounded(self) -> None:
        """The oldest pose goes, and the sightings made from it."""
        camera = Camera.in_the_plane(1.0)
        slam = camera.filter(EkfSlam, max_past_poses=3)
        crowded = False
        for step in camera.drive(seed=0):
            slam.step(step.control, step.observations)
            crowded = crowded or len(slam.state.clones) == 3
            assert len(slam.state.clones) <= 3
            assert bool(slam.state.clones) == bool(slam.pending_landmarks)
        assert crowded
        assert slam.landmark_ids()

    def test_at_least_one_is_needed_to_triangulate(self) -> None:
        with pytest.raises(ValueError):
            Camera.in_the_plane(1.0).filter(EkfSlam, max_past_poses=0)

    @in_both_spaces
    def test_nothing_outside_the_state_sees_them(self, space: str) -> None:
        """Not the estimate, not the associators and map managers, not a recording."""
        camera = CAMERAS[space](1.0)
        slam = camera.filter(UkfSlam, map_manager=MahalanobisMerging())
        both = False
        for step in camera.drive(seed=0):
            slam.step(step.control, step.observations)
            state = slam.state
            both = both or bool(state.clones and state.landmarks)
            snapshot = GaussianSource(slam).snapshot()
            ids = list(slam.landmark_ids())
            assert set(ids) <= set(camera.world.landmarks)
            assert set(slam.estimate().landmarks) == set(ids)
            assert set(snapshot.landmarks) == set(ids)
            assert set(snapshot.landmark_covariances) == set(ids)
            dof = state.pose.DOF
            size = dof + sum(point.DOF for point in state.landmarks.values())
            joint = slam.covariance(ids)
            assert joint.shape == (size, size)
            assert np.array_equal(joint[:dof, :dof], state.pose_covariance)
            assert slam.squared_separations(ids).shape == (len(ids), len(ids))
        assert both

    def test_corrections_reach_them(self) -> None:
        """A pending sighting is triangulated from where its pose is now believed to
        have been, not from where it was believed to be at the time."""
        camera = Camera.in_the_plane(1.0)
        slam = camera.filter(EkfSlam)
        slam.state.retain_poses([PoseStamp(0)])
        state = slam.state
        delta = Vector(np.arange(1.0, state.dim + 1.0) * 1e-3)
        before = state.pose_at(PoseStamp(0))
        slam.predict(camera.controls[0])
        state.correct(delta, state.covariance)
        moved = state.pose_at(PoseStamp(0)).ominus(before)
        assert np.allclose(moved, delta[before.DOF :])
