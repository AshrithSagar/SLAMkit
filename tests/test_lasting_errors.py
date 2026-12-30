"""A sensor whose error hardly changes from one sighting to the next."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import LandmarkId, Matrix, Planar, Vector, WorldFrame
from slamkit.estimation import EkfSlam, GaussianSlam, UkfSlam
from slamkit.estimation.gaussian import (
    ErrorPersistence,
    IndependentErrors,
    LastingErrors,
)
from slamkit.evaluation import Evaluator
from slamkit.geometry import Point2
from slamkit.motion import Odometry, OdometryMotionModel
from slamkit.pipeline import Dataset, SlamRunner, SlamStep
from slamkit.sensing import (
    Observation,
    PointObservation,
    PointSensor,
    RangeBearingModel,
)
from slamkit.sensing.measurement import RangeBearing
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

MOTION = OdometryMotionModel()
SENSOR = PointSensor("lidar", RangeBearingModel(0.2, 0.05))
LASTING = LastingErrors(share=0.95, duration=20.0)

type Slam = GaussianSlam[Planar, Odometry]
FILTERS: dict[str, Callable[[ErrorPersistence], Slam]] = {
    "ekf": lambda errors: EkfSlam(MOTION, KnownCorrespondence(), errors=errors),
    "ukf": lambda errors: UkfSlam(MOTION, KnownCorrespondence(), errors=errors),
}


def recording(seed: int) -> Dataset[Planar, Odometry]:
    """A drive on which the sensor is off as ``LASTING`` says."""
    rng = np.random.default_rng(seed)
    world = LandmarkWorld.ring(6, 9.0)
    controls = CircularPath(6.0, 80).odometry()
    clean = Simulator(world, MOTION, [SENSOR], rng).run(controls)
    truth = clean.ground_truth
    assert truth is not None
    root = np.linalg.cholesky(SENSOR.model.covariance)
    errors = {key: root @ rng.standard_normal(2) for key in truth.landmarks}
    steps: list[SlamStep[Planar, Odometry]] = []
    for step, pose in zip(clean, truth.trajectory[1:], strict=True):
        observations: list[Observation[Planar]] = []
        for key, landmark in truth.landmarks.items():
            fresh = root @ rng.standard_normal(2)
            errors[key] = (
                LASTING.retention * errors[key]
                + np.sqrt(1.0 - LASTING.retention**2) * fresh
            )
            noise = np.sqrt(LASTING.share) * errors[key] + np.sqrt(
                1.0 - LASTING.share
            ) * (root @ rng.standard_normal(2))
            exact = SENSOR.predict_measurement(pose, landmark)
            reading: RangeBearing = exact.oplus(Vector(noise))
            observations.append(PointObservation(SENSOR, reading, key))
        steps.append(replace(step, observations=tuple(observations)))
    return replace(clean, steps=tuple(steps))


@pytest.mark.parametrize("name", FILTERS)
def test_filter_that_knows_of_them_is_more_accurate_and_consistent(name: str) -> None:
    def scores(errors: ErrorPersistence) -> tuple[float, float]:
        nees: list[float] = []
        error: list[float] = []
        for seed in range(8):
            dataset = recording(seed)
            truth = dataset.ground_truth
            assert truth is not None
            result = SlamRunner(FILTERS[name](errors), runtime_checks=False).run(
                dataset
            )
            for estimate, pose in zip(
                result.estimates[19::20], truth.trajectory[20::20], strict=True
            ):
                assert estimate.pose_covariance is not None
                nees.append(
                    Evaluator.pose_nees(estimate.pose, estimate.pose_covariance, pose)
                )
            error.append(Evaluator().evaluate(result, truth).position_rmse)
        return float(np.mean(nees)), float(np.mean(error))

    nees, error = scores(LASTING)
    naive_nees, naive_error = scores(IndependentErrors())
    assert nees < 5.0  # 3 would be right
    assert naive_nees > 1.6 * nees
    assert error < naive_error


def test_repeated_sightings_leave_the_landmark_uncertain() -> None:
    """Standing still, a hundred sightings are worth hardly more than one."""

    def spread(errors: ErrorPersistence) -> float:
        slam = FILTERS["ekf"](errors)
        reading = PointObservation(SENSOR, RangeBearing(5.0, 0.0), LandmarkId(0))
        for _ in range(100):
            slam.update([reading])
        return float(np.sqrt(np.trace(slam.state.landmark_covariance(LandmarkId(0)))))

    assert spread(IndependentErrors()) < 0.2 * spread(LASTING)


def test_errors_leave_the_state_when_forgotten_or_dropped() -> None:
    slam = FILTERS["ekf"](LastingErrors(0.9, 2.0))
    points = {LandmarkId(i): Point2[WorldFrame](3.0 + i, 1.0) for i in range(2)}
    pose = slam.state.pose
    slam.update(
        [
            PointObservation(SENSOR, SENSOR.predict_measurement(pose, point), key)
            for key, point in points.items()
        ]
    )
    assert len(slam.state.sighting_errors) == 2
    slam.state.drop(LandmarkId(1))
    assert [key.landmark_id for key in slam.state.sighting_errors] == [LandmarkId(0)]
    for _ in range(3):
        slam.predict(Odometry(0.1, 0.0, 0.0))
    assert slam.state.sighting_errors  # the landmark still depends on it
    for _ in range(30):
        slam.predict(Odometry(0.1, 0.0, 0.0))
    assert not slam.state.sighting_errors
    assert slam.state.dim == 5


def test_nothing_changes_without_them() -> None:
    dataset = recording(0)
    plain = SlamRunner(EkfSlam(MOTION, KnownCorrespondence())).run(dataset)
    same = SlamRunner(FILTERS["ekf"](LastingErrors(0.0, 5.0))).run(dataset)
    for a, b in zip(plain.estimates, same.estimates, strict=True):
        assert a.pose_covariance is not None
        assert b.pose_covariance is not None
        assert np.array_equal(Matrix(a.pose_covariance), b.pose_covariance)


def test_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="share"):
        LastingErrors(1.0, 5.0)
    with pytest.raises(ValueError, match="duration"):
        LastingErrors(0.5, 0.0)
