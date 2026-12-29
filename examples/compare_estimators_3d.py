"""
Compare estimators in 3D
========================
The estimators of ``compare_estimators.py``, unchanged, on a robot that climbs a
helix: a 3D lidar with known correspondence, then a camera that only measures
directions.
"""
# examples/compare_estimators_3d.py

import math

import numpy as np
from comparison import Comparison, Scenario

from slamkit.association import KnownCorrespondence
from slamkit.core import BodyFrame, SensorFrame, Vector
from slamkit.evaluation import Evaluator
from slamkit.geometry import SE3, SO3
from slamkit.motion import OdometryMotionModel3
from slamkit.sensing import (
    DirectionModel,
    PointSensor,
    RangeBearingElevationModel,
    SensingRange,
)
from slamkit.simulation import HelixPath, LandmarkWorld


class Demo:
    SEED = 7

    def run(self) -> None:
        lidar = PointSensor(
            "lidar",
            RangeBearingElevationModel(
                range_std=0.1,
                bearing_std=math.radians(1.0),
                elevation_std=math.radians(1.0),
            ),
            sensing_range=SensingRange(max_range=12.0),
        )
        nose_down = SO3[BodyFrame, SensorFrame].exp(
            Vector([0.0, math.radians(15.0), 0.0])
        )
        camera = PointSensor(
            "camera",
            DirectionModel(angular_std=math.radians(0.5)),
            extrinsic=SE3[BodyFrame, SensorFrame](0.3, 0.0, 0.2, nose_down),
            sensing_range=SensingRange(
                max_range=15.0, field_of_view=math.radians(200.0)
            ),
        )
        Comparison(
            LandmarkWorld.uniform_in_space(
                20,
                np.random.default_rng(self.SEED),
                x_range=(-10.0, 14.0),
                y_range=(-5.0, 17.0),
                z_range=(-5.0, 12.0),
            ),
            OdometryMotionModel3(
                translation_noise=0.05, rotation_noise=0.05, drift_per_meter=0.01
            ),
            HelixPath(
                radius=6.0, climb_per_loop=3.0, steps_per_loop=30, loops=2
            ).odometry(),
            self.SEED,
        ).run(
            [
                Scenario("3D lidar", (lidar,), True, KnownCorrespondence, Evaluator()),
                Scenario(
                    "direction-only camera (delayed init)",
                    (camera,),
                    True,
                    KnownCorrespondence,
                    Evaluator(),
                ),
            ]
        )


if __name__ == "__main__":
    Demo().run()
