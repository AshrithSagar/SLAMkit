"""iSAM2: the same solution as a batch optimiser, from much less work."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from simulated_graphs import SimulatedGraph

from slamkit.association import KnownCorrespondence, NearestNeighbor
from slamkit.core import (
    BodyFrame,
    LandmarkId,
    Matrix,
    Planar,
    Space,
    Vector,
    WorldFrame,
)
from slamkit.estimation import (
    Confirmation,
    GraphSlam,
    MahalanobisMerging,
    ManagerSequence,
    UnseenPruning,
)
from slamkit.estimation.graph import (
    BetweenFactor,
    Factor,
    FactorGraph,
    Isam2,
    Key,
    LandmarkFactor,
    LandmarkKey,
    LevenbergMarquardt,
    LinearizedFactor,
    NormalEquations,
    PoseKey,
    PosePriorFactor,
    Smoother,
    Values,
)
from slamkit.estimation.graph.bayes_tree import BayesTree, Conditional, MinimumDegree
from slamkit.evaluation import Evaluator
from slamkit.geometry import SE2, Point2
from slamkit.motion import Odometry, OdometryMotionModel
from slamkit.pipeline import Dataset, SlamRunner
from slamkit.probability import CauchyLoss, GaussianNoise
from slamkit.sensing import PointSensor, RangeBearingModel, SensingRange
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

EXACT = Isam2(
    relinearization_threshold=1e-7, wildfire_threshold=1e-11, max_iterations=30
)
"""Thresholds so small that it has to end where a batch optimiser does."""

GRAPHS: dict[str, Callable[[], SimulatedGraph[Any]]] = {
    "plane": SimulatedGraph.planar,
    "space": SimulatedGraph.spatial,
}


class Growing[S: Space]:
    """Hands a finished graph over one pose after the other, as a robot would."""

    def __init__(self, simulated: SimulatedGraph[S]) -> None:
        self._simulated = simulated
        self.graph = FactorGraph[S]()
        self.values = Values[S]()
        self._last = max(key.index for key in simulated.values.poses)

    @property
    def steps(self) -> range:
        return range(self._last + 1)

    def advance(self, step: int) -> None:
        """Add the factors about the pose of this step, and what else they are about."""
        now = PoseKey(step)
        for factor in self._simulated.graph:
            poses = [key for key in factor.keys if isinstance(key, PoseKey)]
            if max(poses, default=PoseKey(0)) != now:
                continue
            self.graph.add(factor)
            self.values.take(
                self._simulated.values,
                [key for key in factor.keys if key not in self.values],
            )


def assert_same_values[S: Space](
    actual: Values[S], expected: Values[S], tolerance: float
) -> None:
    assert list(actual) == list(expected)
    for key, pose in expected.poses.items():
        assert np.allclose(actual[key].ominus(pose), 0.0, atol=tolerance)
    for landmark_key, landmark in expected.landmarks.items():
        assert actual[landmark_key].distance_to(landmark) < tolerance


@pytest.mark.parametrize("name", GRAPHS)
class TestAgainstBatch:
    def test_every_step_reaches_the_batch_optimum(self, name: str) -> None:
        growing = Growing(GRAPHS[name]())
        smoother: Smoother[Any] = EXACT.smoother()
        for step in growing.steps:
            growing.advance(step)
            result = smoother.solve(growing.graph, growing.values)
            expected = LevenbergMarquardt(relative_tolerance=1e-14).optimize(
                growing.graph, growing.values
            )
            assert result.converged
            assert growing.graph.error(result.values) == pytest.approx(
                expected.final_error, rel=1e-7, abs=1e-7
            )
            assert_same_values(result.values, expected.values, 1e-4)
            growing.values = result.values

    def test_marginals(self, name: str) -> None:
        growing = Growing(GRAPHS[name]())
        smoother: Smoother[Any] = EXACT.smoother()
        for step in growing.steps:
            growing.advance(step)
            growing.values = smoother.solve(growing.graph, growing.values).values
        dense = NormalEquations(growing.graph, growing.values)
        marginals = smoother.marginals(growing.graph, growing.values)
        first, second = list(growing.values.landmarks)[:2]
        for keys in ((PoseKey(5),), (second, PoseKey(9), first), (first, PoseKey(0))):
            assert np.allclose(
                marginals.marginal_covariance(*keys),
                dense.marginal_covariance(*keys),
                rtol=1e-5,
                atol=1e-9,
            )


@pytest.mark.parametrize("make", [SimulatedGraph.planar, SimulatedGraph.spatial])
def test_default_thresholds_stay_close(
    make: Callable[..., SimulatedGraph[Any]],
) -> None:
    """Solved on the way, one step after each reading, and never as a whole."""
    solved = make(loops=2, strategy=Isam2())
    best = LevenbergMarquardt().optimize(solved.graph, solved.values).final_error
    assert best <= solved.graph.error(solved.values) < 1.05 * best


class _Counted(Factor[Planar]):
    """Counts how often a factor is linearised."""

    count = 0

    def __init__(self, factor: Factor[Planar]) -> None:
        super().__init__(factor.keys, factor.noise)
        self._factor = factor

    def evaluate(self, values: Values[Planar]) -> tuple[Vector, tuple[Matrix, ...]]:
        _Counted.count += 1
        return self._factor.evaluate(values)


class TestWork:
    NOISE = GaussianNoise.from_standard_deviations(0.05, 0.05, 0.02)
    STEP = SE2[BodyFrame, BodyFrame](1.0, 0.0, 2.0 * np.pi / 100)

    def edge(self, first: int, second: int) -> Factor[Planar]:
        origin = SE2[WorldFrame, BodyFrame]()
        poses = [origin, origin]
        for i, count in enumerate((first, second)):
            for _ in range(count):
                poses[i] = poses[i] @ self.STEP
        return _Counted(
            BetweenFactor(
                PoseKey(first),
                PoseKey(second),
                poses[0].between(poses[1]),
                self.NOISE,
            )
        )

    def test_exploring_costs_the_same_however_long_the_path(self) -> None:
        graph, values = FactorGraph[Planar](), Values[Planar]()
        smoother: Smoother[Planar] = Isam2().smoother()
        pose = SE2[WorldFrame, BodyFrame]()
        graph.add(PosePriorFactor(PoseKey(0), pose, self.NOISE))
        values.set_pose(PoseKey(0), pose)
        for i in range(1, 90):
            pose = pose @ self.STEP
            values.set_pose(PoseKey(i), pose.oplus(Vector([0.01, 0.0, 0.0])))
            graph.add(self.edge(i - 1, i))
            _Counted.count = 0
            values = smoother.solve(graph, values).values
            assert _Counted.count <= 2

    def test_nothing_new_means_nothing_to_do(self) -> None:
        growing = Growing(SimulatedGraph.planar())
        smoother: Smoother[Planar] = EXACT.smoother()
        for step in growing.steps:
            growing.advance(step)
        first = smoother.solve(growing.graph, growing.values)
        second = smoother.solve(growing.graph, first.values)
        assert second.iterations == 1
        assert second.converged
        for key, pose in first.values.poses.items():
            assert second.values[key] is pose


class TestChanges:
    """The graph may change in any way between two calls."""

    def solved(self) -> tuple[Smoother[Planar], FactorGraph[Planar], Values[Planar]]:
        simulated = SimulatedGraph.planar()
        smoother: Smoother[Planar] = EXACT.smoother()
        result = smoother.solve(simulated.graph, simulated.values)
        return smoother, simulated.graph, result.values

    @staticmethod
    def check(
        smoother: Any, graph: FactorGraph[Planar], values: Values[Planar]
    ) -> None:
        result = smoother.solve(graph, values)
        expected = LevenbergMarquardt(relative_tolerance=1e-14).optimize(graph, values)
        assert_same_values(result.values, expected.values, 1e-4)
        assert np.allclose(
            smoother.marginals(graph, result.values).marginal_covariance(PoseKey(7)),
            NormalEquations(graph, result.values).marginal_covariance(PoseKey(7)),
            rtol=1e-4,
            atol=1e-9,
        )

    def test_landmark_dropped(self) -> None:
        smoother, graph, values = self.solved()
        for key in list(values.landmarks)[:3]:
            graph.drop(key)
            values.drop_landmark(key)
            self.check(smoother, graph, values)

    def test_landmarks_merged(self) -> None:
        """The later sightings of a landmark are taken for another one at first. Once
        the two are merged, the solution has to be that of the original graph."""
        simulated = SimulatedGraph.planar()
        landmark, twin = (
            next(iter(simulated.values.landmarks)),
            LandmarkKey(LandmarkId(99)),
        )
        about = [
            factor
            for factor in simulated.graph
            if isinstance(factor, LandmarkFactor) and factor.landmark == landmark
        ]
        later = set(about[len(about) // 2 :])
        graph = FactorGraph[Planar](
            [
                factor.about(twin)
                if isinstance(factor, LandmarkFactor) and factor in later
                else factor
                for factor in simulated.graph
            ]
        )
        values = simulated.values
        values.set_landmark(twin, values[landmark])
        smoother: Smoother[Planar] = EXACT.smoother()
        values = smoother.solve(graph, values).values
        assert values[twin].distance_to(values[landmark]) > 1e-3
        graph.rekey(twin, landmark)
        values.drop_landmark(twin)
        self.check(smoother, graph, values)
        original = LevenbergMarquardt().optimize(simulated.graph, values).final_error
        merged = smoother.solve(graph, values).values
        assert simulated.graph.error(merged) == pytest.approx(original)

    def test_values_moved_by_the_caller(self) -> None:
        smoother, graph, values = self.solved()
        for index in (3, 11):
            key = PoseKey(index)
            values.set_pose(key, values[key].oplus(Vector([0.3, -0.2, 0.1])))
        self.check(smoother, graph, values)

    def test_another_graph(self) -> None:
        smoother, _, _ = self.solved()
        other = SimulatedGraph.planar(seed=8)
        self.check(smoother, other.graph, other.values)

    def test_undetermined_variable_is_an_error_and_can_be_put_right(self) -> None:
        smoother, graph, values = self.solved()
        stray = LandmarkKey(LandmarkId(99))
        values.set_landmark(stray, Point2[WorldFrame](0.0, 0.0))
        with pytest.raises(np.linalg.LinAlgError, match="l99"):
            smoother.solve(graph, values)
        values.drop_landmark(stray)
        self.check(smoother, graph, values)

    def test_one_strategy_serves_several_graphs(self) -> None:
        first, second = (SimulatedGraph.planar(seed=seed) for seed in (3, 8))
        smoothers: list[Smoother[Planar]] = [EXACT.smoother() for _ in range(2)]
        for smoother, simulated in zip(smoothers, (first, second), strict=True):
            self.check(smoother, simulated.graph, simulated.values)
        self.check(smoothers[0], first.graph, first.values)


class TestBayesTree:
    @staticmethod
    def factor(keys: tuple[Key, ...], rng: np.random.Generator) -> LinearizedFactor:
        return LinearizedFactor(
            keys,
            Vector(rng.normal(size=3)),
            tuple(Matrix(rng.normal(size=(3, 2))) for _ in keys),
        )

    def test_solves_a_random_problem(self) -> None:
        """Against ``lstsq`` on the whole matrix."""
        rng = np.random.default_rng(0)
        keys: list[Key] = [PoseKey(i) for i in range(12)]
        factors = [self.factor((key,), rng) for key in keys]
        for _ in range(12):
            i, j = (int(x) for x in rng.choice(12, 2, replace=False))
            factors.append(self.factor((keys[i], keys[j]), rng))
        tree = BayesTree()
        tree.replace((), keys, factors, MinimumDegree())
        corrections = {key: Vector(np.zeros(2)) for key in keys}
        before = tree.error(corrections, keys)
        assert tree.substitute(corrections, keys, 0.0) == set(keys)

        jacobian = np.zeros((3 * len(factors), 24))
        for row, factor in enumerate(factors):
            for key, block in zip(factor.keys, factor.jacobians, strict=True):
                at = 2 * keys.index(key)
                jacobian[3 * row : 3 * row + 3, at : at + 2] = block
        residual = np.concatenate([factor.residual for factor in factors])
        expected = np.linalg.lstsq(jacobian, -residual)[0]
        assert np.allclose(np.concatenate(list(corrections.values())), expected)
        assert before == pytest.approx(0.5 * residual @ residual)
        remaining = residual + jacobian @ expected
        assert tree.error(corrections, ()) == pytest.approx(0.5 * remaining @ remaining)
        covariance = np.linalg.inv(jacobian.T @ jacobian)
        assert np.allclose(tree.marginal_covariance(*keys), covariance)

    def test_a_variable_that_is_not_fixed_is_an_error(self) -> None:
        a, b = PoseKey(0), PoseKey(1)
        flat = LinearizedFactor(
            (a, b), Vector([1.0]), (Matrix([[1.0, 0.0]]), Matrix([[1.0, 0.0]]))
        )
        with pytest.raises(np.linalg.LinAlgError, match="do not determine x0"):
            Conditional.eliminate(a, [flat])
        with pytest.raises(np.linalg.LinAlgError, match="no factor is about x1"):
            Conditional.eliminate(b, [])


class TestMinimumDegree:
    def test_leaves_go_before_the_hub(self) -> None:
        keys: list[Key] = [PoseKey(i) for i in range(5)]
        hub, *leaves = keys
        order = MinimumDegree().order(keys, [(hub, leaf) for leaf in leaves])
        assert order.index(hub) >= 3

    def test_last_is_last(self) -> None:
        keys: list[Key] = [PoseKey(i) for i in range(6)]
        chain = [(keys[i], keys[i + 1]) for i in range(5)]
        order = MinimumDegree([keys[0], keys[3]]).order(keys, chain)
        assert set(order[-2:]) == {keys[0], keys[3]}
        assert sorted(order) == keys


MOTION = OdometryMotionModel(0.05, 0.05, drift_per_meter=0.02)
WORLD = LandmarkWorld.ring(10, radius=9.0)


def drive(*, tagged: bool, loops: int = 2) -> Dataset[Planar, Odometry]:
    sensor = PointSensor(
        "rb", RangeBearingModel(0.1, 0.02), sensing_range=SensingRange(max_range=10.0)
    )
    rng = np.random.default_rng(3)
    path = CircularPath(radius=6.0, steps_per_loop=24, loops=loops)
    return Simulator(WORLD, MOTION, [sensor], rng, tag_observations=tagged).run(
        path.odometry()
    )


class TestGraphSlam:
    def test_ends_where_batch_ends(self) -> None:
        dataset = drive(tagged=True)
        batch, incremental = (
            GraphSlam(MOTION, KnownCorrespondence(), strategy)
            for strategy in (LevenbergMarquardt(), EXACT)
        )
        for slam in (batch, incremental):
            SlamRunner(slam, runtime_checks=False).run(dataset)
        assert_same_values(incremental.values, batch.values, 1e-3)

    def test_default_thresholds(self) -> None:
        dataset = drive(tagged=True)
        assert dataset.ground_truth is not None
        slam = GraphSlam(MOTION, KnownCorrespondence(), Isam2(), report_covariance=True)
        result = SlamRunner(slam, runtime_checks=False).run(dataset)
        report = Evaluator().evaluate(result, dataset.ground_truth)
        assert report.landmarks_matched == len(WORLD)
        assert report.position_rmse < 0.5
        assert report.pose_nees < 10.0

    def test_unknown_correspondence_with_map_management(self) -> None:
        """Association asks for marginals, and the managers merge and remove landmarks:
        the graph changes in the middle, not only at its end."""
        dataset = drive(tagged=False)
        assert dataset.ground_truth is not None
        slam = GraphSlam(
            MOTION,
            NearestNeighbor(),
            Isam2(),
            map_manager=ManagerSequence(
                MahalanobisMerging(0.99),
                Confirmation(3),
                UnseenPruning(3, confirmed_patience=5),
            ),
        )
        result = SlamRunner(slam, runtime_checks=False).run(dataset)
        report = Evaluator(match_radius=1.0).evaluate(result, dataset.ground_truth)
        assert report.landmarks_matched >= len(WORLD) - 1
        assert report.position_rmse < 0.5

    def test_robust_loss(self) -> None:
        dataset = drive(tagged=True, loops=1)
        batch, incremental = (
            GraphSlam(MOTION, KnownCorrespondence(), strategy, loss=CauchyLoss())
            for strategy in (LevenbergMarquardt(relative_tolerance=1e-12), EXACT)
        )
        for slam in (batch, incremental):
            SlamRunner(slam, runtime_checks=False).run(dataset)
        error = incremental.graph.error(incremental.values)
        assert error == pytest.approx(batch.graph.error(batch.values), rel=1e-3)


@pytest.mark.parametrize(
    "arguments",
    [
        {"relinearization_threshold": -1.0},
        {"wildfire_threshold": -1.0},
        {"max_iterations": 0},
    ],
)
def test_nonsense_is_refused(arguments: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Isam2(**arguments)
