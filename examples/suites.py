"""
Benchmark suites
================
The robots, worlds and estimators of the examples. The comparison examples run a
suite once and print every line; ``benchmark.py`` runs it over many seeds.
"""
# examples/suites.py

import math
from collections.abc import Sequence

import numpy as np

from slamkit.association import (
    JointCompatibility,
    KnownCorrespondence,
    NearestNeighbor,
)
from slamkit.core import BodyFrame, Planar, SensorFrame, Space, Spatial, Vector
from slamkit.estimation import EkfSlam, FastSlam, GraphSlam, UkfSlam
from slamkit.estimation.particle import ObservationProposal
from slamkit.evaluation import BenchmarkSuite, Evaluator, Experiment, Scenario
from slamkit.geometry import SE2, SE3, SO3
from slamkit.motion import (
    Control,
    MotionModel,
    Odometry,
    Odometry3,
    OdometryMotionModel,
    OdometryMotionModel3,
)
from slamkit.sensing import (
    BearingModel,
    CartesianModel,
    DirectionModel,
    PointSensor,
    RangeBearingElevationModel,
    RangeBearingModel,
    SensingRange,
)
from slamkit.simulation import CircularPath, HelixPath, LandmarkWorld

__all__ = [
    "EveryEstimator",
    "PlanarSuite",
    "SpatialSuite",
]


class EveryEstimator[S: Space, C: Control](BenchmarkSuite[S, C]):
    """Tries the same five estimators, whatever the robot and its world."""

    def experiments(self) -> Sequence[Experiment[S, C]]:
        return (
            Experiment("EKF", lambda a: EkfSlam(a.motion_model, a.associator)),
            Experiment("UKF", lambda a: UkfSlam(a.motion_model, a.associator)),
            Experiment(
                "FastSLAM 1.0",
                lambda a: FastSlam(
                    a.motion_model, a.associator, a.rng, num_particles=20
                ),
            ),
            Experiment(
                "FastSLAM 2.0",
                lambda a: FastSlam(
                    a.motion_model,
                    a.associator,
                    a.rng,
                    num_particles=20,
                    proposal=ObservationProposal(),
                ),
            ),
            Experiment(
                "GraphSLAM",
                lambda a: GraphSlam(
                    a.motion_model,
                    a.associator,
                    optimize_every=20,
                    report_covariance=True,
                ),
            ),
        )


class PlanarSuite(EveryEstimator[Planar, Odometry]):
    """Two laps of a circle with a lidar and a sideways-looking stereo camera, or
    with an omnidirectional camera that only measures bearings."""

    @property
    def motion_model(self) -> MotionModel[Planar, Odometry]:
        return OdometryMotionModel(
            translation_noise=0.05, rotation_noise=0.05, drift_per_meter=0.02
        )

    def world(self, rng: np.random.Generator) -> LandmarkWorld[Planar]:
        return LandmarkWorld.uniform(
            15, rng, x_range=(-12.0, 12.0), y_range=(-4.0, 20.0)
        )

    def controls(self) -> Sequence[Odometry]:
        return CircularPath(radius=8.0, steps_per_loop=40, loops=2).odometry()

    def scenarios(self) -> Sequence[Scenario[Planar]]:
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
        return (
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
        )


class SpatialSuite(EveryEstimator[Spatial, Odometry3]):
    """A climb along a helix with a 3D lidar, or with a camera that only measures
    directions."""

    @property
    def motion_model(self) -> MotionModel[Spatial, Odometry3]:
        return OdometryMotionModel3(
            translation_noise=0.05, rotation_noise=0.05, drift_per_meter=0.01
        )

    def world(self, rng: np.random.Generator) -> LandmarkWorld[Spatial]:
        return LandmarkWorld.uniform_in_space(
            20, rng, x_range=(-10.0, 14.0), y_range=(-5.0, 17.0), z_range=(-5.0, 12.0)
        )

    def controls(self) -> Sequence[Odometry3]:
        return HelixPath(
            radius=6.0, climb_per_loop=3.0, steps_per_loop=30, loops=2
        ).odometry()

    def scenarios(self) -> Sequence[Scenario[Spatial]]:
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
        return (
            Scenario("3D lidar", (lidar,), True, KnownCorrespondence, Evaluator()),
            Scenario(
                "direction-only camera (delayed init)",
                (camera,),
                True,
                KnownCorrespondence,
                Evaluator(),
            ),
        )
