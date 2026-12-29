"""The runner, and the observers it tells about a run."""

import math

import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.core import Planar
from slamkit.estimation import EkfSlam, SlamEstimate
from slamkit.motion import Odometry, OdometryMotionModel
from slamkit.pipeline import Dataset, RunObserver, SlamRunner, SlamStep
from slamkit.sensing import PointSensor, RangeBearingModel
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

MOTION = OdometryMotionModel()


class Log(RunObserver[Planar, Odometry]):
    def __init__(self) -> None:
        self.started: list[SlamEstimate[Planar]] = []
        self.steps: list[SlamStep[Planar, Odometry]] = []
        self.estimates: list[SlamEstimate[Planar]] = []

    def on_start(self, estimate: SlamEstimate[Planar]) -> None:
        self.started.append(estimate)

    def on_step(
        self, step: SlamStep[Planar, Odometry], estimate: SlamEstimate[Planar]
    ) -> None:
        self.steps.append(step)
        self.estimates.append(estimate)


def simulate(controls: list[Odometry]) -> Dataset[Planar, Odometry]:
    sensor = PointSensor("rb", RangeBearingModel(0.1, math.radians(1.0)))
    world = LandmarkWorld.ring(4, radius=5.0)
    return Simulator(world, MOTION, [sensor], np.random.default_rng(0)).run(controls)


def test_observers_see_every_step_in_order() -> None:
    dataset, log = simulate(CircularPath(3.0, 6).odometry()), Log()
    runner = SlamRunner(EkfSlam(MOTION, KnownCorrespondence()), observers=[log])
    result = runner.run(dataset)
    assert len(log.started) == 1
    assert tuple(log.steps) == dataset.steps
    assert tuple(log.estimates) == result.estimates


def test_an_empty_dataset_still_starts() -> None:
    log = Log()
    runner = SlamRunner(EkfSlam(MOTION, KnownCorrespondence()), observers=[log])
    result = runner.run(simulate([]))
    assert log.steps == []
    assert result.final is log.started[0]
