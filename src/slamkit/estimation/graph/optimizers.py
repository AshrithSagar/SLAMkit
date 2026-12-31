"""
Optimisers
==========
Nonlinear least squares on manifolds: iterate "linearise, solve, retract".
Which ``LinearSolver`` does the solving is the caller's choice.
"""
# src/slamkit/estimation/graph/optimizers.py

from abc import abstractmethod
from dataclasses import dataclass
from typing import Self, final

import numpy as np

from slamkit.core.arrays import Vector
from slamkit.core.spaces import Space
from slamkit.estimation.graph.damping import Damping, UniformDamping
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.linear import DenseSolver, LinearSolver, LinearSystem
from slamkit.estimation.graph.smoothing import (
    OptimizationResult,
    Smoother,
    SmoothingStrategy,
)
from slamkit.estimation.graph.values import Values

__all__ = [
    "BatchSmoother",
    "Dogleg",
    "GaussNewton",
    "LevenbergMarquardt",
    "OptimizationResult",
    "Optimizer",
]


@dataclass(frozen=True, slots=True)
class _Step[S: Space]:
    values: Values[S]
    error: float


class Optimizer(SmoothingStrategy):
    """Solves a whole graph from scratch. The outer loop is shared; subclasses decide
    how one iteration moves."""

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

    def smoother[S: Space](self) -> BatchSmoother[S]:
        return BatchSmoother(self)

    def _reset(self) -> None:
        """Hook to clear per-run state (e.g. a damping factor)."""

    @abstractmethod
    def _iterate[S: Space](
        self, graph: FactorGraph[S], values: Values[S], error: float
    ) -> _Step[S] | None:
        """One iteration from ``values``; ``None`` if no improving step exists."""


@final
class BatchSmoother[S: Space](Smoother[S]):
    """Lets an optimiser solve everything again each time."""

    def __init__(self, optimizer: Optimizer) -> None:
        self._optimizer = optimizer

    def solve(self, graph: FactorGraph[S], values: Values[S]) -> OptimizationResult[S]:
        return self._optimizer.optimize(graph, values)

    def marginals(self, graph: FactorGraph[S], values: Values[S]) -> LinearSystem:
        return self._optimizer.solver.linearize(graph, values)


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


@dataclass(frozen=True, slots=True)
class _Path:
    """Powell's dogleg: from where we are to the lowest point down the gradient (the
    Cauchy point), and from there to the Gauss-Newton step."""

    system: LinearSystem
    cauchy: Vector
    gauss_newton: Vector

    @classmethod
    def of(cls, system: LinearSystem) -> Self:
        gradient = system.gradient
        steepness = float(gradient @ gradient)
        if steepness == 0.0:  # at a stationary point there is nowhere to go
            return cls(system, gradient, gradient)
        curvature = float(gradient @ system.multiply(gradient))
        return cls(
            system,
            Vector(-steepness / curvature * gradient),
            system.ordering.join(system.solve()),
        )

    def step(self, radius: float) -> Vector:
        """The point of the path that is ``radius`` away, or its end if that is nearer.

        The distance grows along the path while the model falls, so of all its points
        within the radius this is the best.
        """
        if float(np.linalg.norm(self.gauss_newton)) <= radius:
            return self.gauss_newton
        reach = float(np.linalg.norm(self.cauchy))
        if reach >= radius:
            return Vector(radius / reach * self.cauchy)
        # ‖cauchy + t · leg‖ = radius. The product of the roots is negative, so exactly
        # one is positive; written like this, it involves no cancellation.
        leg = self.gauss_newton - self.cauchy
        a, b = float(leg @ leg), float(self.cauchy @ leg)
        c = radius**2 - reach**2
        root = float(np.sqrt(b * b + a * c))
        t = c / (b + root) if b > 0.0 else (root - b) / a
        return Vector(self.cauchy + t * leg)

    def predicted_decrease(self, step: Vector) -> float:
        """By how much the linearised problem says that ``step`` lowers the error."""
        system = self.system
        return -float(system.gradient @ step + 0.5 * step @ system.multiply(step))


class Dogleg(Optimizer):
    """Powell's dogleg: Gauss-Newton steps, bent towards steepest descent if they
    are longer than the linearisation can be trusted.

    How far that is, the *trust radius*, is learnt on the way. It shrinks when the
    error falls much less than the linearised problem predicts, and grows when the
    prediction is good. Where Levenberg-Marquardt has to solve again with every other
    damping, this tries another radius on the same solution. That pays when solving
    is the expensive part.

    It needs the undamped system to have a solution. Where some variable is not fixed
    by the factors, Levenberg-Marquardt still works and this raises ``LinAlgError``, as
    Gauss-Newton does. The radius adds metres to radians, so the unit of length matters.
    """

    def __init__(
        self,
        max_iterations: int = 50,
        relative_tolerance: float = 1e-8,
        absolute_tolerance: float = 1e-12,
        initial_radius: float = 1.0,
        max_radius: float = 1e4,
        min_radius: float = 1e-12,
        solver: LinearSolver | None = None,
    ) -> None:
        if not 0.0 < min_radius <= initial_radius <= max_radius:
            raise ValueError("radii must satisfy 0 < min <= initial <= max")
        super().__init__(max_iterations, relative_tolerance, absolute_tolerance, solver)
        self._initial_radius = initial_radius
        self._max_radius = max_radius
        self._min_radius = min_radius
        self._radius = initial_radius

    def _reset(self) -> None:
        self._radius = self._initial_radius

    def _iterate[S: Space](
        self, graph: FactorGraph[S], values: Values[S], error: float
    ) -> _Step[S] | None:
        path = _Path.of(self.solver.linearize(graph, values))
        while self._radius >= self._min_radius:
            step = path.step(self._radius)
            predicted = path.predicted_decrease(step)
            if predicted <= 0.0:
                return None
            candidate = values.retract(path.system.ordering.split(step))
            candidate_error = graph.error(candidate)
            self._adapt(
                (error - candidate_error) / predicted, float(np.linalg.norm(step))
            )
            if candidate_error < error:
                return _Step(candidate, candidate_error)
        return None

    def _adapt(self, gain: float, length: float) -> None:
        """Nocedal & Wright, Algorithm 4.1; ``gain`` is actual over predicted decrease."""
        if not gain >= 0.25:  # also when the error is not a number
            self._radius = 0.25 * length
        elif gain > 0.75:
            self._radius = min(max(self._radius, 2.0 * length), self._max_radius)
