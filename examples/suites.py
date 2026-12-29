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
from slamkit.estimation import (
    Confirmation,
    EkfSlam,
    FastSlam,
    GraphSlam,
    KeepEverything,
    MahalanobisMerging,
    ManagerSequence,
    MapManager,
    UkfSlam,
    UnseenPruning,
)
from slamkit.estimation.graph import LevenbergMarquardt
from slamkit.estimation.particle import (
    LateMotionProposal,
    MotionProposal,
    ObservationProposal,
    OwnUncertainty,
    PoseProposal,
    SharedDrift,
)
from slamkit.evaluation import (
    Assembly,
    BenchmarkSuite,
    Evaluator,
    Experiment,
    Scenario,
)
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
    """Tries the same five estimators, whatever the robot and its world.

    Where the readings are not tagged, measures are taken against duplicate
    landmarks: particles associate before they sample and allow for their common
    drift, the graph is kept current between optimisations, and a map manager
    tidies up. A ``baseline`` leaves all of that out.
    """

    def __init__(self, baseline: bool = False) -> None:
        self._baseline = baseline

    def map_manager(self) -> MapManager:
        """For scenarios in which the estimator has to tell landmarks apart."""
        if self._baseline:
            return KeepEverything()
        return ManagerSequence(
            MahalanobisMerging(confidence=0.99),
            Confirmation(min_sightings=3),
            UnseenPruning(patience=3, confirmed_patience=5),
        )

    def experiments(self) -> Sequence[Experiment[S, C]]:
        return (
            Experiment(
                "EKF",
                lambda a: EkfSlam(
                    a.motion_model, a.associator, map_manager=a.map_manager
                ),
            ),
            Experiment(
                "UKF",
                lambda a: UkfSlam(
                    a.motion_model, a.associator, map_manager=a.map_manager
                ),
            ),
            Experiment(
                "FastSLAM 1.0",
                lambda a: self._fastslam(
                    a,
                    LateMotionProposal() if self._takes_care(a) else MotionProposal(),
                ),
            ),
            Experiment(
                "FastSLAM 2.0", lambda a: self._fastslam(a, ObservationProposal())
            ),
            Experiment("GraphSLAM", self._graph_slam),
        )

    def _takes_care(self, assembly: Assembly[S, C]) -> bool:
        return not (assembly.tagged or self._baseline)

    def _fastslam(
        self, assembly: Assembly[S, C], proposal: PoseProposal
    ) -> FastSlam[S, C]:
        return FastSlam(
            assembly.motion_model,
            assembly.associator,
            assembly.rng,
            num_particles=20,
            proposal=proposal,
            map_manager=assembly.map_manager,
            gating=SharedDrift() if self._takes_care(assembly) else OwnUncertainty(),
        )

    def _graph_slam(self, assembly: Assembly[S, C]) -> GraphSlam[S, C]:
        return GraphSlam(
            assembly.motion_model,
            assembly.associator,
            optimize_every=20,
            report_covariance=True,
            interim_optimizer=(
                LevenbergMarquardt(max_iterations=1)
                if self._takes_care(assembly)
                else None
            ),
            map_manager=assembly.map_manager,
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
                self.map_manager,
            ),
            Scenario(
                "joint-compatibility association",
                (lidar, stereo),
                False,
                JointCompatibility,
                by_distance,
                self.map_manager,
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
    """A climb along a helix with a 3D lidar, with and without known correspondence,
    or with a camera that only measures directions."""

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
                "short-range 3D lidar, nearest-neighbour association",
                (PointSensor("lidar", lidar.model, sensing_range=SensingRange(8.0)),),
                False,
                NearestNeighbor,
                Evaluator(match_radius=1.5),
                self.map_manager,
            ),
            Scenario(
                "direction-only camera (delayed init)",
                (camera,),
                True,
                KnownCorrespondence,
                Evaluator(),
            ),
        )
