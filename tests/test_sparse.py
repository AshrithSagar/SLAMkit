import numpy as np
import pytest

from slamkit.core import BodyFrame, Planar, Vector, WorldFrame
from slamkit.estimation.graph import (
    BetweenFactor,
    DenseSolver,
    FactorGraph,
    GaussNewton,
    LevenbergMarquardt,
    LinearSolver,
    NormalEquations,
    Optimizer,
    PoseKey,
    PosePriorFactor,
    Values,
)
from slamkit.estimation.graph.sparse import SparseNormalEquations, SparseSolver
from slamkit.geometry import SE2
from slamkit.probability import GaussianNoise

POSES = 12


def make_loop() -> tuple[FactorGraph[Planar], Values[Planar]]:
    """A noisy square-ish loop with one closure, so that ``H`` has fill-in."""
    rng = np.random.default_rng(3)
    noise = GaussianNoise.from_standard_deviations(0.1, 0.1, 0.05)
    step = SE2[BodyFrame, BodyFrame](1.0, 0.0, 2.0 * np.pi / POSES)
    pose = SE2[WorldFrame, BodyFrame]()
    graph = FactorGraph[Planar]([PosePriorFactor(PoseKey(0), pose, noise)])
    values = Values[Planar]()
    for i in range(POSES):
        values.set_pose(PoseKey(i), pose.oplus(SE2(*rng.normal(0, 0.1, 3)).log()))
        pose = pose @ step
    for i in range(POSES):
        graph.add(BetweenFactor(PoseKey(i), PoseKey((i + 1) % POSES), step, noise))
    return graph, values


class TestSparseNormalEquations:
    def test_step_matches_dense(self) -> None:
        graph, values = make_loop()
        dense = NormalEquations(graph, values)
        sparse = SparseNormalEquations(graph, values)
        assert np.allclose(sparse.gradient, dense.gradient)
        assert np.allclose(sparse.diagonal, dense.diagonal)
        assert np.allclose(
            sparse.multiply(dense.gradient), dense.hessian @ dense.gradient
        )
        for damping in (None, Vector(np.linspace(0.0, 5.0, 3 * POSES))):
            expected, actual = dense.solve(damping), sparse.solve(damping)
            for key in values:
                assert np.allclose(actual[key], expected[key])

    def test_marginals_match_dense(self) -> None:
        graph, values = make_loop()
        dense = NormalEquations(graph, values)
        sparse = SparseNormalEquations(graph, values)
        keys = (PoseKey(7), PoseKey(2))
        expected = dense.marginal_covariance(*keys)
        assert expected.shape == (6, 6)
        assert np.allclose(sparse.marginal_covariance(*keys), expected)
        assert np.allclose(sparse.covariance(), dense.covariance())

    @pytest.mark.parametrize("solver", [DenseSolver(), SparseSolver()])
    def test_singular_system_raises(self, solver: LinearSolver) -> None:
        _, values = make_loop()
        with pytest.raises(np.linalg.LinAlgError):
            solver.linearize(FactorGraph[Planar](), values).solve()

    @pytest.mark.parametrize("optimizer", [GaussNewton, LevenbergMarquardt])
    def test_optimum_matches_dense(self, optimizer: type[Optimizer]) -> None:
        graph, values = make_loop()
        dense = optimizer().optimize(graph, values)
        sparse = optimizer(solver=SparseSolver()).optimize(graph, values)
        assert sparse.converged
        assert sparse.final_error == pytest.approx(dense.final_error, abs=1e-9)
        for key, pose in dense.values.poses.items():
            assert np.allclose(sparse.values[key].ominus(pose), 0.0)
