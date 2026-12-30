"""Robust losses, and what they do for estimators that are given wrong readings."""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import LandmarkId, Planar
from slamkit.estimation import EkfSlam, GraphSlam, SlamEstimator, UkfSlam
from slamkit.evaluation import Evaluator
from slamkit.motion import Odometry, OdometryMotionModel
from slamkit.pipeline import Dataset, SlamRunner, SlamStep
from slamkit.probability import CauchyLoss, HuberLoss, RobustLoss, SquaredLoss
from slamkit.sensing import (
    Observation,
    PointObservation,
    PointSensor,
    RangeBearingModel,
)
from slamkit.sensing.measurement import RangeBearing
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

LOSSES = [SquaredLoss(), HuberLoss(), CauchyLoss()]


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: type(loss).__name__)
class TestLosses:
    def test_is_the_square_for_small_residuals(self, loss: RobustLoss) -> None:
        assert loss.cost(1e-6) == pytest.approx(0.5e-6, rel=1e-5)
        assert loss.weight(0.0) == 1.0

    def test_weight_is_the_slope_of_the_cost(self, loss: RobustLoss) -> None:
        for square in (0.5, 3.0, 40.0):
            slope = (loss.cost(square + 1e-5) - loss.cost(square - 1e-5)) / 2e-5
            assert 2.0 * slope == pytest.approx(loss.weight(square), rel=1e-6)


def test_how_hard_a_large_residual_pulls() -> None:
    def pull(loss: RobustLoss, distance: float) -> float:
        return loss.weight(distance**2) * distance

    assert pull(HuberLoss(), 100.0) == pytest.approx(pull(HuberLoss(), 10.0))
    assert pull(CauchyLoss(), 100.0) < 0.2 * pull(CauchyLoss(), 10.0)


def test_scale_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        HuberLoss(0.0)


type Factory = Callable[[RobustLoss], SlamEstimator[Planar, Odometry]]
MOTION = OdometryMotionModel()
ESTIMATORS: dict[str, Factory] = {
    "ekf": lambda loss: EkfSlam(MOTION, KnownCorrespondence(), loss=loss),
    "ukf": lambda loss: UkfSlam(MOTION, KnownCorrespondence(), loss=loss),
    "graph": lambda loss: GraphSlam(
        MOTION, KnownCorrespondence(), optimize_every=20, loss=loss
    ),
}


def with_wrong_readings(
    dataset: Dataset[Planar, Odometry],
    sensor: PointSensor[Planar, RangeBearing],
    share: float,
) -> Dataset[Planar, Odometry]:
    """Some sightings of landmarks that are already mapped point somewhere else."""
    rng = np.random.default_rng(5)
    seen: set[LandmarkId | None] = set()
    steps: list[SlamStep[Planar, Odometry]] = []
    for step in dataset:
        observations: list[Observation[Planar]] = []
        for observation in step.observations:
            if observation.tag in seen and rng.random() < share:
                wrong = RangeBearing(rng.uniform(1.0, 10.0), rng.uniform(-math.pi, 3.0))
                observation = PointObservation(sensor, wrong, observation.tag)
            seen.add(observation.tag)
            observations.append(observation)
        steps.append(replace(step, observations=tuple(observations)))
    return replace(dataset, steps=tuple(steps))


@pytest.mark.parametrize("name", ESTIMATORS)
def test_wrong_readings_do_little_harm(name: str) -> None:
    rng = np.random.default_rng(3)
    world = LandmarkWorld.ring(15, 12.0)
    sensor = PointSensor("lidar", RangeBearingModel(0.1, 0.02))
    simulator = Simulator(world, MOTION, [sensor], rng)
    clean = simulator.run(CircularPath(8.0, 60).odometry())
    dirty = with_wrong_readings(clean, sensor, 0.05)
    truth = clean.ground_truth
    assert truth is not None

    def error(loss: RobustLoss, dataset: Dataset[Planar, Odometry]) -> float:
        runner = SlamRunner(ESTIMATORS[name](loss), runtime_checks=False)
        return Evaluator().evaluate(runner.run(dataset), truth).position_rmse

    plain, robust = error(SquaredLoss(), dirty), error(CauchyLoss(), dirty)
    undisturbed = error(SquaredLoss(), clean)
    assert plain > 3.0 * undisturbed
    assert robust < 2.0 * undisturbed
