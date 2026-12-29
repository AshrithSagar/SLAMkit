"""
Optimisers
==========
Nonlinear least squares on manifolds: iterate "linearise, solve, retract".
Which ``LinearSolver`` does the solving is the caller's choice.
"""
# src/slamkit/estimation/graph/optimizers.py

from abc import ABC, abstractmethod
from dataclasses import dataclass

from slamkit.core.arrays import Vector
from slamkit.core.spaces import Space
from slamkit.estimation.graph.damping import Damping, UniformDamping
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.linear import DenseSolver, LinearSolver
from slamkit.estimation.graph.values import Values

__all__ = [
    "GaussNewton",
    "LevenbergMarquardt",
    "OptimizationResult",
    "Optimizer",
]


@dataclass(frozen=True, slots=True)
class OptimizationResult[S: Space]:
    values: Values[S]
    iterations: int
    initial_error: float
    final_error: float
    converged: bool


@dataclass(frozen=True, slots=True)
class _Step[S: Space]:
    values: Values[S]
    error: float


class Optimizer(ABC):
    """The shared outer loop; subclasses decide how one iteration moves."""

    def __init__(
        self,
        max_iterations: int = 50,
        relative_tolerance: float = 1e-8,
        absolute_tolerance: float = 1e-12,
        solver: LinearSolver | None = None,
    ) -> None:
        self._max_iterations = max_iterations
        self._relative_tolerance = relative_tolerance
        self._absolute_tolerance = absolute_tolerance
        self._solver = solver if solver is not None else DenseSolver()

    @property
    def solver(self) -> LinearSolver:
        return self._solver

    def optimize[S: Space](
        self, graph: FactorGraph[S], values: Values[S]
    ) -> OptimizationResult[S]:
        self._reset()
        initial_error = error = graph.error(values)
        for iteration in range(1, self._max_iterations + 1):
            step = self._iterate(graph, values, error)
            if step is None:
                return OptimizationResult(
                    values, iteration, initial_error, error, converged=True
                )
            improvement = error - step.error
            values, error = step.values, step.error
            if (
                improvement
                <= self._relative_tolerance * error + self._absolute_tolerance
            ):
                return OptimizationResult(
                    values, iteration, initial_error, error, converged=True
                )
        return OptimizationResult(
            values, self._max_iterations, initial_error, error, converged=False
        )

    def _reset(self) -> None:
        """Hook to clear per-run state (e.g. a damping factor)."""

    @abstractmethod
    def _iterate[S: Space](
        self, graph: FactorGraph[S], values: Values[S], error: float
    ) -> _Step[S] | None:
        """One iteration from ``values``; ``None`` if no improving step exists."""


class GaussNewton(Optimizer):
    """Full Gauss-Newton steps. Fast near the optimum; can overshoot far from it."""

    def _iterate[S: Space](
        self, graph: FactorGraph[S], values: Values[S], error: float
    ) -> _Step[S] | None:
        candidate = values.retract(self.solver.linearize(graph, values).solve())
        return _Step(candidate, graph.error(candidate))


class LevenbergMarquardt(Optimizer):
    """Damped Gauss-Newton: only accepts error-decreasing steps, increasing the
    damping ``λ`` after a rejection and relaxing it after an acceptance.

    ``damping`` says how ``λ`` is spread over the variables.
    """

    def __init__(
        self,
        max_iterations: int = 50,
        relative_tolerance: float = 1e-8,
        absolute_tolerance: float = 1e-12,
        initial_damping: float = 1e-4,
        damping_factor: float = 10.0,
        max_damping: float = 1e10,
        solver: LinearSolver | None = None,
        damping: Damping | None = None,
    ) -> None:
        super().__init__(max_iterations, relative_tolerance, absolute_tolerance, solver)
        self._initial_damping = initial_damping
        self._damping_factor = damping_factor
        self._max_damping = max_damping
        self._damping = damping if damping is not None else UniformDamping()
        self._strength = initial_damping

    def _reset(self) -> None:
        self._strength = self._initial_damping

    def _iterate[S: Space](
        self, graph: FactorGraph[S], values: Values[S], error: float
    ) -> _Step[S] | None:
        system = self.solver.linearize(graph, values)
        weights = self._damping.weights(system.diagonal)
        while self._strength <= self._max_damping:
            candidate = values.retract(system.solve(Vector(self._strength * weights)))
            candidate_error = graph.error(candidate)
            if candidate_error < error:
                self._strength /= self._damping_factor
                return _Step(candidate, candidate_error)
            self._strength *= self._damping_factor
        return None
