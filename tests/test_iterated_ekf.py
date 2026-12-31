"""The iterated EKF: its update is a small nonlinear least-squares problem, so an
optimiser that knows nothing of filters has to find the same answer."""

import itertools
import math
from typing import Any

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import (
    BodyFrame,
    LandmarkId,
    Matrix,
    Planar,
    Space,
    Spatial,
    Vector,
    WorldFrame,
)
from slamkit.estimation import (
    EkfSlam,
    IteratedEkfSlam,
    LandmarkBelief,
    PriorMap,
)
from slamkit.estimation.gaussian import (
    AnalyticLinearizer,
    IteratedLinearizer,
    LastingErrors,
)
from slamkit.estimation.graph import (
    Factor,
    FactorGraph,
    LandmarkKey,
    LandmarkObservationFactor,
    LandmarkPriorFactor,
    LevenbergMarquardt,
    NormalEquations,
    PoseKey,
    PosePriorFactor,
    Values,
)
from slamkit.evaluation import Evaluator
from slamkit.geometry import SE2, SE3, Point, Point2, Point3, Pose
from slamkit.motion import Odometry, OdometryMotionModel, OdometryMotionModel3
from slamkit.motion.model import MotionModel
from slamkit.pipeline import SlamRunner
from slamkit.probability import Covariance, GaussianNoise
from slamkit.sensing import (
    BearingModel,
    CartesianModel,
    DirectionModel,
    Observation,
    PointObservation,
    PointSensor,
    RangeBearingElevationModel,
    RangeBearingModel,
)
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

L0 = LandmarkId(0)
POSE = SE2[WorldFrame, BodyFrame](1.0, -2.0, 0.7)
LANDMARK = Point2[WorldFrame](4.0, 1.5)
POSE3 = SE3[WorldFrame, BodyFrame].exp(Vector([1.0, 2.0, 3.0, 0.5, -0.4, 0.3]))
LANDMARK3 = Point3[WorldFrame](5.0, 1.0, 4.0)


def filter_and_graph[S: Space](
    motion: MotionModel[S, Any],
    pose: Pose[S, WorldFrame, BodyFrame],
    landmark: Point[S, WorldFrame],
    spread: tuple[Matrix, Matrix],
    observation: Observation[S],
) -> None:
    """One reading, folded into a wide prior by the filter and by an optimiser."""
    slam = IteratedEkfSlam(
        motion,
        KnownCorrespondence(),
        initial_pose=pose,
        initial_covariance=spread[0],
        prior_map=PriorMap({L0: LandmarkBelief(landmark, spread[1])}),
        max_iterations=50,
    )
    slam.update([observation])

    x, lm = PoseKey(0), LandmarkKey(L0)
    values = Values[S]()
    values.set_pose(x, pose)
    values.set_landmark(lm, landmark)
    graph = FactorGraph[S](
        [
            PosePriorFactor(x, pose, GaussianNoise(spread[0])),
            LandmarkPriorFactor(lm, landmark, GaussianNoise(spread[1])),
            LandmarkObservationFactor(x, lm, observation),
        ]
    )
    optimum = LevenbergMarquardt(relative_tolerance=1e-14).optimize(graph, values)
    expected = optimum.values
    assert np.allclose(slam.state.pose.ominus(expected[x]), 0.0, atol=1e-5)
    assert np.allclose(slam.landmark(L0).ominus(expected[lm]), 0.0, atol=1e-5)

    # The filter writes its covariance in the axes of the prediction, the graph in
    # those of the solution.
    turn = np.eye(slam.state.dim)
    offset = expected[x].ominus(pose)
    turn[: pose.DOF, : pose.DOF] = pose.right_jacobian(offset)
    actual = Covariance.propagate(Matrix(turn), slam.state.covariance)
    assert np.allclose(actual, NormalEquations(graph, expected).covariance(), atol=1e-5)

    ekf = EkfSlam(
        motion,
        KnownCorrespondence(),
        initial_pose=pose,
        initial_covariance=spread[0],
        prior_map=PriorMap({L0: LandmarkBelief(landmark, spread[1])}),
    )
    ekf.update([observation])
    corrected = Values[S]()
    corrected.set_pose(x, ekf.state.pose)
    corrected.set_landmark(lm, ekf.landmark(L0))
    # Else the prior would be too narrow to tell the two filters apart.
    assert graph.error(corrected) > 1.005 * optimum.final_error


class TestUpdateIsTheMostLikelyState:
    @pytest.mark.parametrize(
        "model",
        [RangeBearingModel(0.05, 0.01), BearingModel(0.01)],
        ids=lambda m: type(m).__name__,
    )
    def test_in_the_plane(self, model: RangeBearingModel | BearingModel) -> None:
        sensor: PointSensor[Planar, Any] = PointSensor("s", model)
        true = POSE.oplus(Vector([0.5, -0.7, 0.4]))
        reading = sensor.predict_measurement(true, Point2[WorldFrame](4.6, 0.8))
        filter_and_graph(
            OdometryMotionModel(),
            POSE,
            LANDMARK,
            (Covariance.diagonal(0.6, 0.6, 0.4), Covariance.diagonal(0.5, 0.8)),
            PointObservation(sensor, reading, L0),
        )

    @pytest.mark.parametrize(
        "model",
        [RangeBearingElevationModel(0.05, 0.01, 0.01), DirectionModel(0.01)],
        ids=lambda m: type(m).__name__,
    )
    def test_in_space(self, model: RangeBearingElevationModel | DirectionModel) -> None:
        sensor: PointSensor[Spatial, Any] = PointSensor("s", model)
        true = POSE3.oplus(Vector([0.5, -0.7, 0.2, 0.3, -0.2, 0.3]))
        reading = sensor.predict_measurement(true, Point3[WorldFrame](5.5, 0.4, 4.5))
        filter_and_graph(
            OdometryMotionModel3(),
            POSE3,
            LANDMARK3,
            (
                Covariance.diagonal(0.6, 0.6, 0.6, 0.3, 0.3, 0.3),
                Covariance.diagonal(0.5, 0.8, 0.5),
            ),
            PointObservation(sensor, reading, L0),
        )


class _JointPrior(Factor[Planar]):
    """A Gaussian over the pose and all landmarks at once, correlations included."""

    def __init__(self, mean: Values[Planar], covariance: Matrix) -> None:
        self._mean = mean
        self._landmarks = tuple(mean.landmarks)
        super().__init__((PoseKey(0), *self._landmarks), GaussianNoise(covariance))

    def evaluate(self, values: Values[Planar]) -> tuple[Vector, tuple[Matrix, ...]]:
        x = PoseKey(0)
        in_pose = values[x].ominus(self._mean[x])
        parts = [in_pose, *(values[k].ominus(self._mean[k]) for k in self._landmarks)]
        residual = Vector(np.concatenate(parts))
        jacobian = np.eye(len(residual))
        jacobian[:3, :3] = values[x].right_jacobian_inverse(in_pose)
        ends = [3 + 2 * i for i in range(len(self._landmarks) + 1)]
        columns = [slice(0, 3), *(slice(a, b) for a, b in itertools.pairwise(ends))]
        return residual, tuple(Matrix(jacobian[:, c]) for c in columns)


@pytest.mark.parametrize("seed", range(5))
def test_correlated_landmarks_follow(seed: int) -> None:
    """Two readings of the first two landmarks, one after the other. The third is
    corrected too, through its correlation with them, and the optimiser agrees."""
    motion = OdometryMotionModel(0.05, 0.3)
    sensor = PointSensor("rb", RangeBearingModel(0.1, 0.05))
    slam = IteratedEkfSlam(
        motion,
        KnownCorrespondence(),
        initial_covariance=Covariance.diagonal(0.3, 0.3, 0.2),
        max_iterations=100,
    )
    rng = np.random.default_rng(seed)
    pose = SE2[WorldFrame, BodyFrame](0.1, -0.2, 0.1)
    world = [Point2[WorldFrame](x, y) for x, y in ((4.0, 1.0), (3.0, -2.0), (5.0, 3.0))]
    seen = [
        sensor.observe(pose, point, LandmarkId(i), rng) for i, point in enumerate(world)
    ]
    slam.update([observation for observation in seen if observation is not None])
    slam.predict(Odometry(1.0, 0.0, 0.3))

    for index in (0, 1):
        landmark_id = LandmarkId(index)
        prior = Values[Planar]()
        prior.set_pose(PoseKey(0), slam.state.pose)
        for lid in slam.landmark_ids():
            prior.set_landmark(LandmarkKey(lid), slam.landmark(lid))
        true = pose @ motion.increment(Odometry(1.0, 0.2, 0.7))
        reading = sensor.observe(true, world[index], landmark_id, rng)
        assert reading is not None
        graph = FactorGraph[Planar](
            [
                _JointPrior(prior, slam.state.covariance),
                LandmarkObservationFactor(
                    PoseKey(0), LandmarkKey(landmark_id), reading
                ),
            ]
        )
        slam.update([reading])
        optimum = LevenbergMarquardt(relative_tolerance=1e-14).optimize(graph, prior)
        solved = optimum.values
        assert np.allclose(slam.state.pose.ominus(solved[PoseKey(0)]), 0.0, atol=1e-5)
        for key, landmark in solved.landmarks.items():
            assert landmark.distance_to(slam.landmark(key.landmark_id)) < 1e-5
        assert optimum.final_error < optimum.initial_error


class TestLinearizer:
    WIDE = Covariance.diagonal(0.6, 0.6, 0.4, 0.5, 0.8)

    def test_linear_reading_needs_no_iteration(self) -> None:
        """With a known pose, a cartesian reading is linear in the landmark."""
        sensor = PointSensor("cart", CartesianModel(0.1, 0.1))
        true = Point2[WorldFrame](4.5, 1.0)
        reading = PointObservation(sensor, sensor.predict_measurement(POSE, true))
        landmark_only = Matrix(np.diag([0.0, 0.0, 0.0, 0.5, 0.8]))
        once, iterated = (
            linearizer.linearize_measurement(reading, POSE, LANDMARK, landmark_only)
            for linearizer in (AnalyticLinearizer(), IteratedLinearizer())
        )
        assert np.allclose(iterated.innovation, once.innovation)
        assert np.allclose(iterated.wrt_landmark, once.wrt_landmark)

    def test_certain_state_is_left_alone(self) -> None:
        """A singular covariance, as particles and surveyed starts have."""
        sensor = PointSensor("rb", RangeBearingModel(0.1, 0.02))
        reading = PointObservation(
            sensor, sensor.predict_measurement(POSE, Point2[WorldFrame](4.5, 1.0))
        )
        certain = Matrix(np.zeros((5, 5)))
        once, iterated = (
            linearizer.linearize_measurement(reading, POSE, LANDMARK, certain)
            for linearizer in (AnalyticLinearizer(), IteratedLinearizer())
        )
        assert np.allclose(iterated.innovation, once.innovation)
        assert np.allclose(iterated.wrt_pose, once.wrt_pose)

    def test_hopeless_reading_still_gives_an_answer(self) -> None:
        """A bearing that points the other way: full steps would jump about."""
        sensor = PointSensor("camera", BearingModel(0.01))
        for degrees in range(-180, 180, 15):
            seen = sensor.predict_measurement(POSE, LANDMARK)
            reading = PointObservation(
                sensor, seen.oplus(Vector([math.radians(degrees)]))
            )
            result = IteratedLinearizer(max_iterations=50).linearize_measurement(
                reading, POSE, LANDMARK, self.WIDE
            )
            assert np.all(np.isfinite(result.innovation))
            assert np.all(np.isfinite(result.wrt_pose))

    def test_needs_an_iteration(self) -> None:
        with pytest.raises(ValueError):
            IteratedLinearizer(max_iterations=0)


def test_works_with_lasting_errors() -> None:
    motion = OdometryMotionModel(0.05, 0.05, drift_per_meter=0.02)
    sensor = PointSensor("rb", RangeBearingModel(0.1, math.radians(1.0)))
    path = CircularPath(radius=6.0, steps_per_loop=24)
    dataset = Simulator(
        LandmarkWorld.ring(10, radius=9.0), motion, [sensor], np.random.default_rng(3)
    ).run(path.odometry())
    assert dataset.ground_truth is not None
    errors = LastingErrors(share=0.5, duration=5.0)
    slam = IteratedEkfSlam(motion, KnownCorrespondence(), errors=errors)
    result = SlamRunner(slam, runtime_checks=False).run(dataset)
    report = Evaluator().evaluate(result, dataset.ground_truth)
    assert report.landmarks_matched == 10
    assert report.position_rmse < 0.5
