"""
Smoothing
=========
How the graph of a running estimator is kept solved while it grows.

A ``SmoothingStrategy`` is only a choice, and one can serve any number of graphs. What
is remembered about one graph lives in the ``Smoother`` that it makes for it. An
``Optimizer`` remembers nothing and solves everything again; ``Isam2`` remembers how it
solved the graph last time.
"""
# src/slamkit/estimation/graph/smoothing.py

from abc import ABC, abstractmethod
from dataclasses import dataclass

from slamkit.core.spaces import Space
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.linear import Marginals
from slamkit.estimation.graph.values import Values

__all__ = [
    "OptimizationResult",
    "Smoother",
    "SmoothingStrategy",
]


@dataclass(frozen=True, slots=True)
class OptimizationResult[S: Space]:
    values: Values[S]
    iterations: int
    initial_error: float
    final_error: float
    converged: bool


class Smoother[S: Space](ABC):
    """Solves one graph, again and again as it changes.

    The graph and the values are the caller's. Each call gets them as they are now, and
    may find factors and variables that are new, changed or gone.
    """

    @abstractmethod
    def solve(self, graph: FactorGraph[S], values: Values[S]) -> OptimizationResult[S]:
        """Better values for ``graph``, starting from ``values``."""

    @abstractmethod
    def marginals(self, graph: FactorGraph[S], values: Values[S]) -> Marginals:
        """The uncertainty of ``values``. Good until the next call of either method."""


class SmoothingStrategy(ABC):
    """A way to keep a graph solved."""

    @abstractmethod
    def smoother[S: Space](self) -> Smoother[S]:
        """What will solve one particular graph."""
