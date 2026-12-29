"""Two short simulated runs, for the visualization tests to record and draw."""

import math

import numpy as np

from slamkit.core import Planar, Spatial
from slamkit.motion import (
    Odometry,
    Odometry3,
    OdometryMotionModel,
    OdometryMotionModel3,
)
from slamkit.pipeline import Dataset
from slamkit.sensing import (
    PointSensor,
    RangeBearingElevationModel,
    RangeBearingModel,
)
from slamkit.simulation import CircularPath, HelixPath, LandmarkWorld, Simulator

MOTION = OdometryMotionModel(0.05, 0.05, 0.02)
MOTION3 = OdometryMotionModel3(0.05, 0.05, 0.01)
STEPS = 12
LANDMARKS = 5


def drive() -> Dataset[Planar, Odometry]:
    lidar = PointSensor("lidar", RangeBearingModel(0.1, math.radians(1.0)))
    world = LandmarkWorld.ring(LANDMARKS, radius=6.0)
    controls = CircularPath(radius=4.0, steps_per_loop=STEPS).odometry()
    return Simulator(world, MOTION, [lidar], np.random.default_rng(0)).run(controls)


def climb() -> Dataset[Spatial, Odometry3]:
    lidar = PointSensor("lidar", RangeBearingElevationModel(0.1, 0.02, 0.02))
    rng = np.random.default_rng(0)
    world = LandmarkWorld.uniform_in_space(LANDMARKS, rng)
    controls = HelixPath(4.0, climb_per_loop=2.0, steps_per_loop=STEPS).odometry()
    return Simulator(world, MOTION3, [lidar], rng).run(controls)
