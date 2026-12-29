"""
Compare estimators
==================
Runs EKF-, UKF-, FastSLAM 1.0/2.0- and Graph-SLAM through four scenarios --
known correspondence, nearest-neighbour association, joint-compatibility
association, and a bearing-only camera -- and prints their accuracy against
ground truth.

Every run is assembled from the *same* motion model, sensors, associators and
landmark initialiser; only the estimator differs.
"""
# examples/compare_estimators.py

import math

import numpy as np
from comparison import Comparison, Scenario

from slamkit.association import (
    JointCompatibility,
    KnownCorrespondence,
    NearestNeighbor,
)
from slamkit.core import BodyFrame, SensorFrame
from slamkit.evaluation import Evaluator
from slamkit.geometry import SE2
from slamkit.motion import OdometryMotionModel
from slamkit.sensing import (
    BearingModel,
    CartesianModel,
    PointSensor,
    RangeBearingModel,
    SensingRange,
)
from slamkit.simulation import CircularPath, LandmarkWorld


class Demo:
    SEED = 7

    def run(self) -> None:
        lidar = PointSensor(
            "lidar",
            RangeBearingModel(range_std=0.15, bearing_std=math.radians(2.0)),
            sensing_range=SensingRange(
                max_range=8.0, field_of_view=math.radians(180.0)
            ),
        )
        stereo = PointSensor(
            "stereo",
            CartesianModel(x_std=0.2, y_std=0.2),
            extrinsic=SE2[BodyFrame, SensorFrame](0.3, 0.0, math.radians(-90.0)),
            sensing_range=SensingRange(max_range=5.0, field_of_view=math.radians(90.0)),
        )
        camera = PointSensor(
            "camera",
            BearingModel(bearing_std=math.radians(1.0)),
            sensing_range=SensingRange(
                max_range=10.0, field_of_view=math.radians(360.0)
            ),
        )
        by_id, by_distance = Evaluator(), Evaluator(match_radius=1.5)
        Comparison(
            LandmarkWorld.uniform(
                15,
                np.random.default_rng(self.SEED),
                x_range=(-12.0, 12.0),
                y_range=(-4.0, 20.0),
            ),
            OdometryMotionModel(
                translation_noise=0.05, rotation_noise=0.05, drift_per_meter=0.02
            ),
            CircularPath(radius=8.0, steps_per_loop=40, loops=2).odometry(),
            self.SEED,
        ).run(
            [
                Scenario(
                    "known correspondence",
                    (lidar, stereo),
                    True,
                    KnownCorrespondence,
                    by_id,
                ),
                Scenario(
                    "nearest-neighbour association",
                    (lidar, stereo),
                    False,
                    NearestNeighbor,
                    by_distance,
                ),
                Scenario(
                    "joint-compatibility association",
                    (lidar, stereo),
                    False,
                    JointCompatibility,
                    by_distance,
                ),
                Scenario(
                    "omnidirectional bearing-only camera (delayed init)",
                    (camera,),
                    True,
                    KnownCorrespondence,
                    by_id,
                ),
            ]
        )


if __name__ == "__main__":
    Demo().run()
