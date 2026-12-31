"""Powell's dogleg: the path itself, and the optimiser against Levenberg-Marquardt."""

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
    DenseSolver,
    Dogleg,
    Factor,
    FactorGraph,
    GaussNewton,
    LandmarkKey,
    LevenbergMarquardt,
    LinearSolver,
    NormalEquations,
    Ordering,
    PoseKey,
    PosePriorFactor,
    Values,
)
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.geometry import SE2, Point2
from slamkit.probability import CauchyLoss, GaussianNoise, RobustLoss

VALLEY = LandmarkKey(LandmarkId(0))


class Rosenbrock(Factor[Planar]):
    """``r = (10 (y - x²), 1 - x)``: the banana-shaped valley that every trust-region
    method is tried on. Its floor leads to (1, 1), but hardly slopes."""

    def __init__(self, loss: RobustLoss | None = None) -> None:
        noise = GaussianNoise(Matrix(np.eye(2)))
        super().__init__((VALLEY,), noise, loss)

    def evaluate(self, values: Values[Planar]) -> tuple[Vector, tuple[Matrix, ...]]:
        x, y = values[VALLEY].to_vector()
        residual = Vector([10.0 * (y - x**2), 1.0 - x])
        return residual, (Matrix([[-20.0 * x, 10.0], [-1.0, 0.0]]),)

    @staticmethod
    def start(x: float, y: float) -> Values[Planar]:
        values = Values[Planar]()
        values.set_landmark(VALLEY, Point2[WorldFrame](x, y))
        return values


class CountingSolver(DenseSolver):
    """Counts how often a graph is linearised."""

    def __init__(self) -> None:
        self.count = 0

    def linearize[S: Space](
        self, graph: FactorGraph[S], values: Values[S], ordering: Ordering | None = None
    ) -> NormalEquations:
        self.count += 1
        return super().linearize(graph, values, ordering)


class TestRosenbrock:
    @pytest.mark.parametrize("start", [(-1.2, 1.0), (0.0, 0.0), (5.0, -3.0)])
    def test_reaches_the_minimum(self, start: tuple[float, float]) -> None:
        graph = FactorGraph[Planar]([Rosenbrock()])
        result = Dogleg().optimize(graph, Rosenbrock.start(*start))
        assert result.converged
        assert result.final_error < 1e-15
        assert np.allclose(result.values[VALLEY].to_vector(), [1.0, 1.0])

    def test_first_step_goes_down_the_gradient_if_the_radius_is_small(self) -> None:
        graph, start = FactorGraph[Planar]([Rosenbrock()]), Rosenbrock.start(-1.2, 1.0)
        gradient = NormalEquations(graph, start).gradient
        result = Dogleg(max_iterations=1, initial_radius=1e-3).optimize(graph, start)
        step = result.values[VALLEY].ominus(start[VALLEY])
        assert np.allclose(step, -1e-3 * gradient / np.linalg.norm(gradient))

    def test_first_step_is_gauss_newton_if_the_radius_is_large(self) -> None:
        graph, start = FactorGraph[Planar]([Rosenbrock()]), Rosenbrock.start(0.9, 0.8)
        dogleg = Dogleg(max_iterations=1, initial_radius=100.0).optimize(graph, start)
        newton = GaussNewton(max_iterations=1).optimize(graph, start)
        assert np.allclose(
            dogleg.values[VALLEY].to_vector(), newton.values[VALLEY].to_vector()
        )

    def test_step_in_between_is_the_best_on_the_path(self) -> None:
        """Compared with a fine sampling of the two legs."""
        graph, start = FactorGraph[Planar]([Rosenbrock()]), Rosenbrock.start(-1.2, 1.0)
        system = NormalEquations(graph, start)
        g, h = system.gradient, system.hessian
        cauchy = -(g @ g) / (g @ h @ g) * g
        newton = np.linalg.solve(h, -g)
        radius = 0.5 * float(np.linalg.norm(cauchy) + np.linalg.norm(newton))
        # The first step is turned down if the error grows; look at the one taken when
        # the linear model is exact, by asking a linear problem.
        path = [t * cauchy for t in np.linspace(0.0, 1.0, 2001)]
        path += [cauchy + t * (newton - cauchy) for t in np.linspace(0.0, 1.0, 20001)]
        within = [p for p in path if np.linalg.norm(p) <= radius]
        best = min(within, key=lambda p: float(g @ p + 0.5 * p @ h @ p))
        linear = FactorGraph[Planar]([_Linear(h, g)])
        result = Dogleg(max_iterations=1, initial_radius=radius).optimize(
            linear, Rosenbrock.start(0.0, 0.0)
        )
        step = result.values[VALLEY].to_vector()
        assert np.linalg.norm(step) == pytest.approx(radius)
        assert np.allclose(step, best, atol=1e-3 * radius)


class _Linear(Factor[Planar]):
    """The least-squares problem with a given ``H`` and ``g`` at the origin."""

    def __init__(self, hessian: Matrix, gradient: Vector) -> None:
        super().__init__((VALLEY,), GaussianNoise(Matrix(np.eye(2))))
        self._jacobian = Matrix(np.linalg.cholesky(hessian).T)
        self._offset = np.linalg.solve(self._jacobian.T, gradient)

    def evaluate(self, values: Values[Planar]) -> tuple[Vector, tuple[Matrix, ...]]:
        at = values[VALLEY].to_vector()
        return Vector(self._jacobian @ at + self._offset), (self._jacobian,)


def assert_same_optimum[S: Space](
    simulated: SimulatedGraph[S], solver: LinearSolver
) -> None:
    graph, values = simulated.graph, simulated.values
    expected = LevenbergMarquardt(relative_tolerance=1e-12).optimize(graph, values)
    actual = Dogleg(relative_tolerance=1e-12, solver=solver).optimize(graph, values)
    assert actual.converged
    assert actual.final_error < 0.5 * actual.initial_error
    assert actual.final_error == pytest.approx(expected.final_error, rel=1e-9)
    for key, pose in expected.values.poses.items():
        assert np.allclose(actual.values[key].ominus(pose), 0.0, atol=1e-5)


@pytest.mark.parametrize("solver", [DenseSolver(), SparseSolver()])
class TestSameOptimumAsLevenbergMarquardt:
    def test_in_the_plane(self, solver: LinearSolver) -> None:
        assert_same_optimum(SimulatedGraph.planar(noise=0.1), solver)

    def test_in_space(self, solver: LinearSolver) -> None:
        assert_same_optimum(SimulatedGraph.spatial(), solver)


def test_error_never_grows_and_a_rejected_step_costs_no_new_linearisation() -> None:
    """Each iteration linearises once, however many radii it tries."""
    graph = FactorGraph[Planar]([Rosenbrock()])
    solver = CountingSolver()
    values, error = Rosenbrock.start(-1.2, 1.0), float("inf")
    for iterations in range(1, 12):
        solver.count = 0
        result = Dogleg(max_iterations=iterations, solver=solver).optimize(
            graph, values
        )
        assert solver.count == result.iterations
        assert result.final_error <= error
        error = result.final_error


def test_robust_loss() -> None:
    graph = FactorGraph[Planar]([Rosenbrock(CauchyLoss())])
    result = Dogleg(max_iterations=200).optimize(graph, Rosenbrock.start(-1.2, 1.0))
    assert np.allclose(result.values[VALLEY].to_vector(), [1.0, 1.0], atol=1e-4)


def test_starts_afresh_every_time() -> None:
    graph, start = FactorGraph[Planar]([Rosenbrock()]), Rosenbrock.start(-1.2, 1.0)
    optimizer = Dogleg()
    first, second = (optimizer.optimize(graph, start) for _ in range(2))
    assert first.iterations == second.iterations
    assert first.final_error == second.final_error


def test_at_the_optimum_it_stays() -> None:
    values = Values[Planar]()
    origin = SE2[WorldFrame, BodyFrame]()
    values.set_pose(PoseKey(0), origin)
    noise = GaussianNoise.from_standard_deviations(0.1, 0.1, 0.1)
    graph = FactorGraph[Planar]([PosePriorFactor(PoseKey(0), origin, noise)])
    result = Dogleg().optimize(graph, values)
    assert result.converged and result.final_error == 0.0


def test_undetermined_variable_is_an_error() -> None:
    graph = FactorGraph[Planar]([Rosenbrock()])
    values = Rosenbrock.start(0.0, 0.0)
    values.set_landmark(LandmarkKey(LandmarkId(1)), Point2[WorldFrame](0.0, 0.0))
    with pytest.raises(np.linalg.LinAlgError):
        Dogleg().optimize(graph, values)
