"""
iSAM2
=====
Incremental smoothing: when the graph grows, only the part of the solution that this
concerns is computed again.

It keeps the linearised graph as a ``BayesTree`` and does three things less often than a
batch optimiser (Kaess et al. 2012):

* a factor is linearised again only when one of its variables has moved too far from
  where that was done last (*fluid relinearisation*);
* a variable is eliminated again only when a new or relinearised factor concerns it, or
  a variable below it in the tree;
* a correction is passed on only when it has changed noticeably.
"""
# src/slamkit/estimation/graph/isam2.py

import itertools
from collections.abc import Collection, Iterable
from typing import final

import numpy as np

from slamkit.core.arrays import Vector
from slamkit.core.spaces import Space
from slamkit.estimation.graph.bayes_tree import BayesTree, MinimumDegree
from slamkit.estimation.graph.factors import Factor, LinearizedFactor
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.smoothing import (
    OptimizationResult,
    Smoother,
    SmoothingStrategy,
)
from slamkit.estimation.graph.values import Key, Values

__all__ = [
    "IncrementalSmoother",
    "Isam2",
]


@final
class IncrementalSmoother[S: Space](Smoother[S]):
    """The iSAM2 solution of one graph.

    The estimate is ``x = x̄ ⊕ δ``: the point ``x̄`` at which the factors were linearised,
    and the correction ``δ`` that solves the linearised problem. What has changed since
    the last call it finds by identity: factors and values are immutable, so one that is
    the same object is the same.
    """

    def __init__(
        self,
        relinearization_threshold: float,
        wildfire_threshold: float,
        max_iterations: int,
    ) -> None:
        self._relinearization_threshold = relinearization_threshold
        self._wildfire_threshold = wildfire_threshold
        self._max_iterations = max_iterations
        self._forget()

    def _forget(self) -> None:
        self._linearized: dict[Factor[S], LinearizedFactor] = {}
        self._about: dict[Key, dict[Factor[S], None]] = {}
        self._point = Values[S]()
        self._estimate = Values[S]()
        self._corrections: dict[Key, Vector] = {}
        self._tree = BayesTree()
        self._outdated: set[Key] = set()
        self._strayed: set[Key] = set()
        self._recent: frozenset[Key] = frozenset()

    def solve(self, graph: FactorGraph[S], values: Values[S]) -> OptimizationResult[S]:
        initial_error: float | None = None
        iteration = 0
        while True:
            iteration += 1
            self._take_in(graph, values, frozenset(self._strayed))
            before = self._tree.error(self._corrections, self._outdated)
            if initial_error is None:
                initial_error = before
            self._substitute()
            values = self._estimate.copy()
            if not self._strayed or iteration >= self._max_iterations:
                return OptimizationResult(
                    values,
                    iteration,
                    initial_error,
                    self._tree.error(self._corrections, ()),
                    converged=not self._strayed,
                )

    def marginals(self, graph: FactorGraph[S], values: Values[S]) -> BayesTree:
        """At the points of linearisation, from which the values may have moved by up to
        the threshold."""
        self._take_in(graph, values, frozenset())
        return self._tree

    # ── Changes ───────────────────────────────────────────────────────────────

    def _take_in(
        self, graph: FactorGraph[S], values: Values[S], strayed: Collection[Key]
    ) -> None:
        """Bring the tree up to date with the graph, and linearise anew what concerns
        the ``strayed`` variables. The corrections are not solved for yet."""
        try:
            self._rebuild(graph, values, strayed)
        except np.linalg.LinAlgError:
            self._forget()  # the tree has lost its top; the next call starts afresh
            raise

    def _rebuild(
        self, graph: FactorGraph[S], values: Values[S], strayed: Collection[Key]
    ) -> None:
        current = dict.fromkeys(graph)
        added = [factor for factor in current if factor not in self._linearized]
        removed = [factor for factor in self._linearized if factor not in current]
        dropped = {key for key in self._keys(self._point) if key not in values}
        moved = {
            key
            for key in self._keys(values)
            if key not in self._estimate or values[key] is not self._estimate[key]
        }

        for factor in removed:
            del self._linearized[factor]
            for key in factor.keys:
                del self._about[key][factor]
        for key in dropped:
            del self._about[key], self._corrections[key]
        for key in moved - self._about.keys():
            self._about[key] = {}
        for factor in added:
            for key in factor.keys:
                self._about[key][factor] = None

        restarted = moved.union(strayed) - dropped
        self._point.drop(dropped)
        self._estimate.drop(dropped)
        self._point.take(values, restarted)
        self._estimate.take(values, moved)
        for key in restarted:
            self._corrections[key] = Vector(np.zeros(values[key].DOF))
        self._strayed -= restarted | dropped

        stale = dict.fromkeys(added)
        for key in restarted:
            stale.update(self._about[key])
        for factor in stale:
            self._linearized[factor] = factor.linearize(self._point)
        if added:
            self._recent = frozenset(key for factor in added for key in factor.keys)

        touched = moved | dropped
        for factor in itertools.chain(stale, removed):
            touched.update(factor.keys)
        self._eliminate(touched, dropped)

    def _eliminate(self, touched: Collection[Key], dropped: Collection[Key]) -> None:
        """Eliminate the ``touched`` variables again, and all above them."""
        if not touched:
            return
        above = self._tree.with_ancestors(touched)
        affected = above.union(touched).difference(dropped)
        # In the order of the graph's variables, so that ties are settled the same way
        # every time.
        keys = [key for key in self._about if key in affected]
        factors = {
            factor: self._linearized[factor]
            for key in keys
            for factor in self._about[key]
            if affected.issuperset(factor.keys)
        }
        self._tree.replace(
            above, keys, list(factors.values()), MinimumDegree(self._recent)
        )
        self._outdated = (self._outdated | affected).difference(dropped)

    def _substitute(self) -> None:
        """Solve for the corrections and apply them."""
        changed = self._tree.substitute(
            self._corrections, self._outdated, self._wildfire_threshold
        )
        self._outdated.clear()
        corrections = {key: self._corrections[key] for key in changed}
        self._estimate.take(self._point.retract(corrections), changed)
        for key, correction in corrections.items():
            if float(np.max(np.abs(correction))) > self._relinearization_threshold:
                self._strayed.add(key)
            else:
                self._strayed.discard(key)

    @staticmethod
    def _keys[R: Space](values: Values[R]) -> Iterable[Key]:
        """All keys, without the cost of sorting them."""
        return itertools.chain(values.poses, values.landmarks)


@final
class Isam2(SmoothingStrategy):
    """Incremental smoothing with a Bayes tree. Pass it to ``GraphSlam`` in place of an
    optimiser::

        GraphSlam(motion, associator, Isam2())

    An update costs about as much as there is to change. Exploring adds a few variables
    at the top of the tree. Closing a large loop changes most of it, and then costs as
    much as solving from scratch.

    A variable is linearised again when some component of its correction exceeds
    ``relinearization_threshold``, in metres or radians. A larger one is faster, and lets
    the estimate be further from the optimum: 0.1 is customary, but 0.1 rad is five
    standard deviations of a sensor that is good to a degree. ``wildfire_threshold`` is
    the change below which a correction is not passed on.

    Each solve does one Gauss-Newton step, and variables that stray in it are linearised
    again in the next. With a larger ``max_iterations`` it goes on until none does. With
    small thresholds as well, it finds the optimum that a batch optimiser finds.

    There is no damping, so a bad start can make it diverge where Levenberg-Marquardt
    does not. In an ``OptimizationResult``, the errors are those of the linearised
    problem: the true ones would take every factor to compute.
    """

    def __init__(
        self,
        relinearization_threshold: float = 0.02,
        wildfire_threshold: float = 1e-3,
        max_iterations: int = 1,
    ) -> None:
        if relinearization_threshold < 0.0 or wildfire_threshold < 0.0:
            raise ValueError("thresholds must not be negative")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self._relinearization_threshold = relinearization_threshold
        self._wildfire_threshold = wildfire_threshold
        self._max_iterations = max_iterations

    def smoother[S: Space](self) -> IncrementalSmoother[S]:
        return IncrementalSmoother(
            self._relinearization_threshold,
            self._wildfire_threshold,
            self._max_iterations,
        )
