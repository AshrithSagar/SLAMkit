import math

import numpy as np
import pytest

from slamkit.core import (
    BodyFrame,
    LandmarkId,
    Matrix,
    Planar,
    Space,
    Vector,
    WorldFrame,
)
from slamkit.estimation.graph import (
    BetweenFactor,
    Dogleg,
    Factor,
    FactorGraph,
    GaussNewton,
    Key,
    LandmarkKey,
    LandmarkObservationFactor,
    LandmarkPriorFactor,
    LevenbergMarquardt,
    NormalEquations,
    Optimizer,
    Ordering,
    PoseKey,
    PosePriorFactor,
    ScaledDamping,
    SpanningTree,
    UniformDamping,
    Values,
)
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.geometry import SE2, SE3, Point, Point2, Point3, Pose
from slamkit.probability import Covariance, GaussianNoise
from slamkit.sensing import (
    Bearing,
    BearingModel,
    Observation,
    PointObservation,
    PointSensor,
    RangeBearing,
    RangeBearingElevation,
    RangeBearingElevationModel,
    RangeBearingModel,
)

X0, X1, L0 = PoseKey(0), PoseKey(1), LandmarkKey(LandmarkId(0))
NOISE3 = GaussianNoise.from_standard_deviations(0.1, 0.1, 0.05)
SENSOR = PointSensor("rb", RangeBearingModel(0.1, 0.02))


def make_values() -> Values[Planar]:
    values = Values[Planar]()
    values.set_pose(X0, SE2[WorldFrame, BodyFrame](0.1, -0.2, 0.3))
    values.set_pose(X1, SE2[WorldFrame, BodyFrame](1.3, 0.4, 1.1))
    values.set_landmark(L0, Point2[WorldFrame](3.0, 2.0))
    return values


FACTORS: list[Factor[Planar]] = [
    PosePriorFactor(X0, SE2[WorldFrame, BodyFrame](0.0, 0.0, 0.2), NOISE3),
    BetweenFactor(X0, X1, SE2[BodyFrame, BodyFrame](1.0, 0.5, 0.7), NOISE3),
    LandmarkObservationFactor(X1, L0, PointObservation(SENSOR, RangeBearing(2.0, 0.1))),
]


class TestFactors:
    @pytest.mark.parametrize("factor", FACTORS, ids=lambda f: type(f).__name__)
    def test_jacobians_match_finite_differences(self, factor: Factor[Planar]) -> None:
        values = make_values()
        _, jacobians = factor.evaluate(values)
        for key, analytic in zip(factor.keys, jacobians, strict=True):
            assert np.allclose(self._numeric(factor, values, key), analytic, atol=1e-5)

    @staticmethod
    def _numeric(
        factor: Factor[Planar], values: Values[Planar], key: Key, h: float = 1e-6
    ) -> Matrix:
        columns: list[Vector] = []
        dof = values[key].DOF
        for i in range(dof):
            d = np.zeros(dof)
            d[i] = h
            plus, _ = factor.evaluate(values.retract({key: Vector(d)}))
            minus, _ = factor.evaluate(values.retract({key: Vector(-d)}))
            columns.append(Vector((plus - minus) / (2 * h)))
        return Matrix(np.column_stack(columns))


def test_dense_covariance_is_symmetric_however_precise_the_sensor() -> None:
    """Inverting leaves an asymmetry that grows with the spread of the precisions,
    and a covariance has to pass for one."""
    sharp = PointSensor("rb", RangeBearingModel(0.1, 1e-7))
    graph = FactorGraph(
        [
            *FACTORS[:2],
            LandmarkObservationFactor(
                X1, L0, PointObservation(sharp, RangeBearing(2.0, 0.1))
            ),
        ]
    )
    covariance = NormalEquations(graph, make_values()).covariance()
    assert np.array_equal(covariance, covariance.T)


class TestOrdering:
    def test_blocks_are_contiguous(self) -> None:
        ordering = Ordering.of(make_values())
        assert ordering.dim == 3 + 3 + 2
        assert ordering.indices(X1, L0) == [3, 4, 5, 6, 7]

    def test_join_undoes_split(self) -> None:
        ordering, vector = Ordering.of(make_values()), Vector(np.arange(8.0))
        assert np.array_equal(ordering.join(ordering.split(vector)), vector)


@pytest.mark.parametrize(
    "optimizer",
    [
        GaussNewton(),
        LevenbergMarquardt(),
        LevenbergMarquardt(damping=ScaledDamping()),
        Dogleg(),
    ],
    ids=["GN", "LM", "LM scaled", "dogleg"],
)
class TestOptimizers:
    def test_recovers_consistent_configuration(self, optimizer: Optimizer) -> None:
        truth = SE2[WorldFrame, BodyFrame](1.0, 0.5, 0.7)
        landmark = Point2[WorldFrame](3.0, 2.0)
        graph = FactorGraph(
            [
                PosePriorFactor(X0, SE2[WorldFrame, BodyFrame](), NOISE3),
                BetweenFactor(X0, X1, SE2[BodyFrame, BodyFrame](1.0, 0.5, 0.7), NOISE3),
                LandmarkObservationFactor(
                    X1,
                    L0,
                    PointObservation(
                        SENSOR, SENSOR.predict(truth, landmark).measurement
                    ),
                ),
            ]
        )
        result = optimizer.optimize(graph, make_values())
        assert result.converged
        assert result.final_error < 1e-10
        assert np.allclose(result.values[X1].to_vector(), truth.to_vector(), atol=1e-5)
        assert np.allclose(result.values[L0].to_vector(), landmark.to_vector())


class TestDamping:
    DIAGONAL = Vector([1.0, 100.0])

    def test_weights(self) -> None:
        assert np.array_equal(UniformDamping().weights(self.DIAGONAL), [1.0, 1.0])
        assert np.array_equal(ScaledDamping().weights(self.DIAGONAL), self.DIAGONAL)

    def test_uniform_damping_lets_a_long_chain_swing_round(self) -> None:
        """A ring of 200 poses whose odometry turns a little too much, so that its
        ends are apart until the closure pulls them together."""
        count = 200
        turn = 2.0 * math.pi / count
        noise = GaussianNoise.from_standard_deviations(0.01, 0.01, 0.01)
        step = SE2[BodyFrame, BodyFrame](1.0, 0.0, turn + 0.005)
        edges = [
            BetweenFactor[Planar](PoseKey(i), PoseKey(i + 1), step, noise)
            for i in range(count - 1)
        ]
        origin = SE2[WorldFrame, BodyFrame]()
        start = SpanningTree().initialize(edges, PoseKey(0), origin)
        closure = BetweenFactor[Planar](
            PoseKey(count - 1),
            PoseKey(0),
            SE2[BodyFrame, BodyFrame](1.0, 0.0, turn),
            noise,
        )
        graph = FactorGraph[Planar](
            [PosePriorFactor(PoseKey(0), origin, noise), *edges, closure]
        )
        uniform, scaled = (
            LevenbergMarquardt(damping=damping, solver=SparseSolver()).optimize(
                graph, start
            )
            for damping in (UniformDamping(), ScaledDamping())
        )
        assert uniform.converged
        assert uniform.final_error <= scaled.final_error * (1.0 + 1e-6)
        assert uniform.iterations < scaled.iterations


class TestSpanningTree:
    @staticmethod
    def edge(first: int, second: int, x: float) -> BetweenFactor[Planar]:
        relative = SE2[BodyFrame, BodyFrame](x, 0.0, 0.0)
        return BetweenFactor(PoseKey(first), PoseKey(second), relative, NOISE3)

    def test_takes_the_path_with_the_fewest_edges(self) -> None:
        edges = [self.edge(0, 1, 1.0), self.edge(1, 2, 1.0), self.edge(0, 2, 5.0)]
        root = SE2[WorldFrame, BodyFrame](10.0, 0.0, 0.0)
        values = SpanningTree().initialize(edges, PoseKey(0), root)
        assert [SE2.of(values[PoseKey(i)]).x for i in range(3)] == [10.0, 11.0, 15.0]

    def test_follows_edges_backwards(self) -> None:
        root = SE2[WorldFrame, BodyFrame](0.0, 0.0, math.pi / 2)
        values = SpanningTree().initialize([self.edge(3, 7, 2.0)], PoseKey(7), root)
        pose = SE2.of(values[PoseKey(3)])
        assert (pose.x, pose.y) == pytest.approx((0.0, -2.0))

    def test_unreachable_poses_are_an_error(self) -> None:
        edges = [self.edge(0, 1, 1.0), self.edge(5, 6, 1.0)]
        root = SE2[WorldFrame, BodyFrame]()
        with pytest.raises(ValueError, match="2 poses are not connected to x0"):
            SpanningTree().initialize(edges, PoseKey(0), root)


class TestContradictoryReadings:
    """After a wrong match, a bearing may point away from where a landmark is known to
    be. The solution is then where the bearing can jump: at the robot, or in space
    right above it. It has to be a solution one can go on working with."""

    @staticmethod
    def solve[S: Space](
        pose: Pose[S, WorldFrame, BodyFrame],
        known: Point[S, WorldFrame],
        known_to: float,
        start: Point[S, WorldFrame],
        reading: Observation[S],
    ) -> tuple[Point[S, BodyFrame], Matrix]:
        """Where the robot sees the landmark in the end, and the joint covariance."""
        values = Values[S]()
        values.set_pose(X0, pose)
        values.set_landmark(L0, start)
        certain = GaussianNoise(Matrix(np.eye(pose.DOF) * 1e-4))
        vague = GaussianNoise(Matrix(np.eye(known.DOF) * known_to**2))
        graph = FactorGraph[S](
            [
                PosePriorFactor(X0, pose, certain),
                LandmarkPriorFactor(L0, known, vague),
                LandmarkObservationFactor(X0, L0, reading),
            ]
        )
        solved = LevenbergMarquardt().optimize(graph, values).values
        seen = solved[X0].inverse_transform(solved[L0])
        return seen, NormalEquations(graph, solved).covariance()

    @pytest.mark.parametrize("degrees", [170.0, 120.0])
    def test_landmark_that_ends_up_at_the_robot(self, degrees: float) -> None:
        camera = PointSensor("camera", BearingModel(0.02))
        seen, covariance = self.solve(
            SE2[WorldFrame, BodyFrame](),
            Point2[WorldFrame](1.0, 0.0),
            1.0,
            Point2[WorldFrame](1.0, 0.1),
            PointObservation(camera, Bearing(math.radians(degrees))),
        )
        assert np.linalg.norm(seen.to_vector()) < 0.01
        Covariance.validate(covariance, 5)
        assert np.all(np.linalg.eigvalsh(covariance) > 0.0)

    @pytest.mark.parametrize("degrees", [170.0, 120.0])
    def test_landmark_that_ends_up_above_the_robot(self, degrees: float) -> None:
        lidar = PointSensor("lidar", RangeBearingElevationModel(0.1, 0.02, 0.02))
        reading = RangeBearingElevation(7.0, math.radians(degrees), math.radians(89.0))
        seen, covariance = self.solve(
            SE3[WorldFrame, BodyFrame](),
            Point3[WorldFrame](0.3, 0.0, 7.0),
            0.1,
            Point3[WorldFrame](0.3, 0.02, 7.0),
            PointObservation(lidar, reading),
        )
        assert np.linalg.norm(seen.to_vector()[:2]) < 0.01
        Covariance.validate(covariance, 9)
        assert np.all(np.linalg.eigvalsh(covariance) > 0.0)
