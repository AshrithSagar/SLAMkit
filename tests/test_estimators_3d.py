"""End-to-end in space: the estimators of ``test_estimators``, given 3D parts."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from slamkit.association import (
    DataAssociator,
    JointCompatibility,
    KnownCorrespondence,
    NearestNeighbor,
)
from slamkit.core import BodyFrame, Matrix, Spatial, Vector, WorldFrame
from slamkit.estimation import (
    EkfSlam,
    FastSlam,
    GraphSlam,
    SlamEstimate,
    SlamEstimator,
    UkfSlam,
)
from slamkit.estimation.graph import LandmarkKey, PoseKey, Values
from slamkit.estimation.particle import ObservationProposal
from slamkit.evaluation import EvaluationReport, Evaluator
from slamkit.geometry import SE3
from slamkit.motion import Odometry3, OdometryMotionModel3
from slamkit.pipeline import Dataset, GroundTruth, RunResult, SlamRunner
from slamkit.sensing import (
    DirectionModel,
    PointSensor,
    RangeBearingElevationModel,
    SensingRange,
)
from slamkit.simulation import HelixPath, LandmarkWorld, Simulator

MOTION = OdometryMotionModel3(
    translation_noise=0.05, rotation_noise=0.05, drift_per_meter=0.01
)
LIDAR = PointSensor(
    "lidar",
    RangeBearingElevationModel(0.1, math.radians(1.0), math.radians(1.0)),
    sensing_range=SensingRange(max_range=12.0),
)
CAMERA = PointSensor(
    "camera",
    DirectionModel(math.radians(1.0)),
    sensing_range=SensingRange(max_range=12.0),
)
WORLD = LandmarkWorld.uniform_in_space(
    12, np.random.default_rng(0), (-8.0, 12.0), (-4.0, 16.0), (-4.0, 10.0)
)
PATH = HelixPath(radius=6.0, climb_per_loop=3.0, steps_per_loop=18, loops=2)

type Factory = Callable[[DataAssociator], SlamEstimator[Spatial, Odometry3]]

ESTIMATORS: dict[str, Factory] = {
    "ekf": lambda a: EkfSlam(MOTION, a),
    "ukf": lambda a: UkfSlam(MOTION, a),
    "fastslam2": lambda a: FastSlam(
        MOTION,
        a,
        np.random.default_rng(1),
        num_particles=20,
        proposal=ObservationProposal(),
    ),
    "graph": lambda a: GraphSlam(MOTION, a, optimize_every=12),
}


def simulate(
    sensor: PointSensor[Spatial, Any], tagged: bool = True
) -> tuple[Dataset[Spatial, Odometry3], GroundTruth[Spatial]]:
    dataset = Simulator(
        WORLD, MOTION, [sensor], np.random.default_rng(3), tag_observations=tagged
    ).run(PATH.odometry())
    assert dataset.ground_truth is not None
    return dataset, dataset.ground_truth


def dead_reckoning(
    dataset: Dataset[Spatial, Odometry3], truth: GroundTruth[Spatial]
) -> EvaluationReport:
    trajectory = [dataset.initial_pose]
    for step in dataset:
        trajectory.append(MOTION.predict(trajectory[-1], step.control))
    estimates = tuple(SlamEstimate(pose) for pose in trajectory[1:])
    return Evaluator().evaluate(RunResult(estimates, tuple(trajectory), 0.0), truth)


def assert_beats_dead_reckoning(
    report: EvaluationReport, baseline: EvaluationReport
) -> None:
    assert report.position_rmse < 0.6 * baseline.position_rmse
    assert report.heading_rmse < 0.6 * baseline.heading_rmse
    assert report.final_position_error < baseline.final_position_error


@pytest.mark.parametrize("name", ESTIMATORS)
def test_known_correspondence(name: str) -> None:
    dataset, truth = simulate(LIDAR)
    slam = ESTIMATORS[name](KnownCorrespondence())
    result = SlamRunner(slam).run(dataset)
    report = Evaluator().evaluate(result, truth)
    assert report.landmarks_matched == len(WORLD)
    assert report.landmark_rmse < 1.0
    assert_beats_dead_reckoning(report, dead_reckoning(dataset, truth))


@pytest.mark.parametrize(
    "associator",
    # The nearest-neighbour thresholds are the χ² quantiles for three dimensions.
    [NearestNeighbor(gate=11.34, new_landmark=21.11), JointCompatibility()],
    ids=["nearest-neighbour", "joint-compatibility"],
)
def test_unknown_correspondence(associator: DataAssociator) -> None:
    dataset, truth = simulate(LIDAR, tagged=False)
    result = SlamRunner(EkfSlam(MOTION, associator)).run(dataset)
    report = Evaluator(match_radius=1.5).evaluate(result, truth)
    assert report.landmarks_matched >= len(WORLD) - 1
    assert_beats_dead_reckoning(report, dead_reckoning(dataset, truth))


def test_direction_only() -> None:
    """A camera: landmarks enter the map only once triangulated."""
    dataset, truth = simulate(CAMERA)
    slam = GraphSlam(MOTION, KnownCorrespondence(), optimize_every=12)
    result = SlamRunner(slam, runtime_checks=False).run(dataset)
    report = Evaluator().evaluate(result, truth)
    assert report.landmarks_matched >= 0.7 * len(WORLD)
    assert_beats_dead_reckoning(report, dead_reckoning(dataset, truth))


@pytest.mark.parametrize("sensor", [LIDAR, CAMERA], ids=lambda s: s.name)
def test_graph_noise_models_are_statistically_consistent(
    sensor: PointSensor[Spatial, Any],
) -> None:
    """As in the plane: at ground truth ½‖r‖² is about half the residual dimensions.
    Exercises every 3D residual, and the optimum its Jacobians lead to."""
    dataset, truth = simulate(sensor)
    slam = GraphSlam(MOTION, KnownCorrespondence(), optimize_every=0)
    SlamRunner(slam, runtime_checks=False).run(dataset)
    values = Values[Spatial]()
    for index, pose in enumerate(truth.trajectory):
        values.set_pose(PoseKey(index), pose)
    for landmark_id in slam.landmark_ids():
        values.set_landmark(LandmarkKey(landmark_id), truth.landmarks[landmark_id])
    dimensions = sum(factor.noise.dim for factor in slam.graph)
    error_at_truth = slam.graph.error(values)
    assert 0.4 * dimensions < error_at_truth < 0.6 * dimensions
    assert slam.optimize().final_error <= error_at_truth


def test_orientation_error_is_the_geodesic_angle() -> None:
    start = SE3[WorldFrame, BodyFrame].exp(Vector([1.0, 2.0, 3.0, 0.5, -0.4, 0.3]))
    tilted = start.oplus(Vector([0.0, 0.0, 0.0, 0.3, 0.0, 0.4]))
    truth = GroundTruth[Spatial]((start, start), {})
    result = RunResult((SlamEstimate(tilted),), (tilted, tilted), 0.0)
    report = Evaluator().evaluate(result, truth)
    assert report.heading_rmse == pytest.approx(0.5)
    assert report.position_rmse == pytest.approx(0.0, abs=1e-12)


def test_default_state_has_the_size_of_the_space() -> None:
    slam = EkfSlam(MOTION, KnownCorrespondence())
    covariance: Matrix | None = slam.estimate().pose_covariance
    assert covariance is not None
    assert covariance.shape == (6, 6)
