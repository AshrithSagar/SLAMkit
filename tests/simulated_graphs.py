"""Factor graphs of simulated runs, with the odometry as the initial values, or solved
on the way by a strategy."""

import math

import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.core import Planar, Space, Spatial
from slamkit.estimation import GraphSlam
from slamkit.estimation.graph import FactorGraph, SmoothingStrategy, Values
from slamkit.motion import (
    Control,
    MotionModel,
    OdometryMotionModel,
    OdometryMotionModel3,
)
from slamkit.pipeline import Dataset, SlamRunner
from slamkit.sensing import (
    PointSensor,
    RangeBearingElevationModel,
    RangeBearingModel,
    SensingRange,
)
from slamkit.simulation import CircularPath, HelixPath, LandmarkWorld, Simulator

__all__ = ["SimulatedGraph"]


class SimulatedGraph[S: Space]:
    """What there is to optimise after a run in which every landmark had a tag."""

    def __init__(self, graph: FactorGraph[S], values: Values[S]) -> None:
        self.graph = graph
        self.values = values

    @staticmethod
    def planar(
        noise: float = 0.05,
        loops: int = 1,
        seed: int = 3,
        strategy: SmoothingStrategy | None = None,
    ) -> SimulatedGraph[Planar]:
        motion = OdometryMotionModel(noise, noise, drift_per_meter=0.02)
        sensor = PointSensor(
            "lidar",
            RangeBearingModel(0.1, math.radians(1.0)),
            sensing_range=SensingRange(max_range=8.0),
        )
        path = CircularPath(radius=6.0, steps_per_loop=24, loops=loops)
        world = LandmarkWorld.ring(10, radius=9.0)
        rng = np.random.default_rng(seed)
        return SimulatedGraph.of(
            Simulator(world, motion, [sensor], rng).run(path.odometry()),
            motion,
            strategy,
        )

    @staticmethod
    def spatial(
        noise: float = 0.05,
        loops: int = 1,
        seed: int = 3,
        strategy: SmoothingStrategy | None = None,
    ) -> SimulatedGraph[Spatial]:
        motion = OdometryMotionModel3(noise, noise, drift_per_meter=0.01)
        sensor = PointSensor(
            "lidar",
            RangeBearingElevationModel(0.1, math.radians(1.0), math.radians(1.0)),
            sensing_range=SensingRange(max_range=12.0),
        )
        path = HelixPath(radius=6.0, climb_per_loop=3.0, steps_per_loop=18, loops=loops)
        world = LandmarkWorld.uniform_in_space(
            10, np.random.default_rng(0), (-8.0, 12.0), (-4.0, 16.0), (-4.0, 10.0)
        )
        rng = np.random.default_rng(seed)
        return SimulatedGraph.of(
            Simulator(world, motion, [sensor], rng).run(path.odometry()),
            motion,
            strategy,
        )

    @staticmethod
    def of[R: Space, C: Control](
        dataset: Dataset[R, C],
        motion: MotionModel[R, C],
        strategy: SmoothingStrategy | None = None,
    ) -> SimulatedGraph[R]:
        slam = GraphSlam(
            motion,
            KnownCorrespondence(),
            strategy,
            optimize_every=int(strategy is not None),
        )
        SlamRunner(slam, runtime_checks=False).run(dataset)
        return SimulatedGraph(slam.graph, slam.values)
