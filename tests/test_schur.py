"""Eliminating the landmarks first gives what solving everything at once gives."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from simulated_graphs import SimulatedGraph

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
    Dogleg,
    Factor,
    FactorGraph,
    Key,
    LandmarkKey,
    LandmarkPriorFactor,
    LevenbergMarquardt,
    NormalEquations,
    Ordering,
    PoseKey,
    PosePriorFactor,
    SchurComplement,
    SchurSolver,
    Values,
)
from slamkit.geometry import SE2, Point2
from slamkit.probability import GaussianNoise

GRAPHS: dict[str, Callable[[], SimulatedGraph[Any]]] = {
    "plane": SimulatedGraph.planar,
    "space": SimulatedGraph.spatial,
}
L0, L1 = LandmarkKey(LandmarkId(0)), LandmarkKey(LandmarkId(1))
UNIT = GaussianNoise(Matrix(np.eye(2)))


@pytest.mark.parametrize("name", GRAPHS)
class TestAgainstTheDenseSystem:
    def test_solution(self, name: str) -> None:
        simulated = GRAPHS[name]()
        dense = NormalEquations(simulated.graph, simulated.values)
        schur = SchurComplement(simulated.graph, simulated.values)
        assert np.allclose(schur.gradient, dense.gradient)
        assert np.allclose(schur.diagonal, dense.diagonal)
        rng = np.random.default_rng(0)
        vector = Vector(rng.normal(size=dense.ordering.dim))
        assert np.allclose(schur.multiply(vector), dense.hessian @ vector)
        for damping in (None, Vector(rng.uniform(0.0, 5.0, dense.ordering.dim))):
            expected, actual = dense.solve(damping), schur.solve(damping)
            for key in simulated.values:
                assert np.allclose(actual[key], expected[key], atol=1e-8)

    def test_marginals(self, name: str) -> None:
        simulated = GRAPHS[name]()
        dense = NormalEquations(simulated.graph, simulated.values)
        schur = SchurComplement(simulated.graph, simulated.values)
        first, second = list(simulated.values.landmarks)[:2]
        for keys in ((second, PoseKey(9), first), (PoseKey(3),), (first,)):
            assert np.allclose(
                schur.marginal_covariance(*keys), dense.marginal_covariance(*keys)
            )
        assert np.allclose(schur.covariance(), dense.covariance())

    @pytest.mark.parametrize("optimizer", [LevenbergMarquardt, Dogleg])
    def test_optimum(
        self, name: str, optimizer: type[LevenbergMarquardt | Dogleg]
    ) -> None:
        simulated = GRAPHS[name]()
        graph, values = simulated.graph, simulated.values
        expected = optimizer().optimize(graph, values)
        actual = optimizer(solver=SchurSolver()).optimize(graph, values)
        assert actual.iterations == expected.iterations
        assert actual.final_error == pytest.approx(expected.final_error, rel=1e-9)


def test_the_order_of_the_variables_does_not_matter() -> None:
    """Landmarks may lie between the poses."""
    simulated = SimulatedGraph.planar()
    keys = list(simulated.values)
    shuffled: list[Key] = [
        keys[i] for i in np.random.default_rng(0).permutation(len(keys))
    ]
    ordering = Ordering({key: simulated.values[key].DOF for key in shuffled})
    expected = NormalEquations(simulated.graph, simulated.values).solve()
    actual = SchurComplement(simulated.graph, simulated.values, ordering).solve()
    for key in keys:
        assert np.allclose(actual[key], expected[key], atol=1e-8)


class _Distance(Factor[Planar]):
    """A factor between two landmarks."""

    def __init__(self) -> None:
        super().__init__((L0, L1), UNIT)

    def evaluate(self, values: Values[Planar]) -> tuple[Vector, tuple[Matrix, ...]]:
        identity = Matrix(np.eye(2))
        return values[L0].ominus(values[L1]), (identity, Matrix(-identity))


class TestUnusualGraphs:
    ORIGIN = Point2[WorldFrame](0.0, 0.0)

    def solve[S: Space](self, graph: FactorGraph[S], values: Values[S]) -> None:
        expected = NormalEquations(graph, values).solve()
        actual = SchurComplement(graph, values).solve()
        for key in values:
            assert np.allclose(actual[key], expected[key])

    def test_without_landmarks(self) -> None:
        values, start = Values[Planar](), SE2[WorldFrame, BodyFrame](1.0, 2.0, 0.3)
        values.set_pose(PoseKey(0), start)
        noise = GaussianNoise.from_standard_deviations(0.1, 0.2, 0.3)
        prior = PosePriorFactor(PoseKey(0), SE2[WorldFrame, BodyFrame](), noise)
        self.solve(FactorGraph[Planar]([prior]), values)

    def test_without_poses(self) -> None:
        values = Values[Planar]()
        values.set_landmark(L0, Point2[WorldFrame](1.0, 2.0))
        self.solve(
            FactorGraph[Planar]([LandmarkPriorFactor(L0, self.ORIGIN, UNIT)]), values
        )

    def test_connected_landmarks_are_an_error(self) -> None:
        values = Values[Planar]()
        for key in (L0, L1):
            values.set_landmark(key, self.ORIGIN)
        with pytest.raises(ValueError, match="connects two landmarks, l0 and l1"):
            SchurSolver().linearize(FactorGraph[Planar]([_Distance()]), values)

    def test_landmark_without_readings_is_singular(self) -> None:
        values = Values[Planar]()
        values.set_landmark(L0, self.ORIGIN)
        with pytest.raises(np.linalg.LinAlgError):
            SchurSolver().linearize(FactorGraph[Planar](), values).solve()
