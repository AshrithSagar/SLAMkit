"""
Bayes tree
==========
A linearised graph after elimination, in a form that can be changed in part.

Eliminating a variable splits the factors about it into two: a *conditional*, which says
where the variable is once some others are known (its *separator*), and a message to those
others. The first of them to be eliminated next is its parent. That makes a tree. The
last variable is the root, and depends on nothing.

A new factor concerns some variables, and what was found out about them has been passed
on to their ancestors, and to nobody else. So only the way from there up to the root has
to be eliminated again. The subtrees that hang below stay, with their messages (Kaess et
al., *iSAM2: Incremental smoothing and mapping using the Bayes tree*, 2012).

In the paper, a node is a clique: a run of variables whose separators nest. Here each
variable is a node of its own. That is the same tree with the cliques taken apart, and it
gives the same numbers.

Everything here is linear algebra on corrections ``δ``. It knows neither poses nor spaces.
"""
# src/slamkit/estimation/graph/bayes_tree.py

import heapq
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.estimation.graph.factors import LinearizedFactor
from slamkit.estimation.graph.linear import Marginals
from slamkit.estimation.graph.values import Key
from slamkit.probability.covariance import Covariance

__all__ = [
    "BayesTree",
    "Conditional",
    "MinimumDegree",
]


@dataclass(frozen=True, slots=True)
class Conditional:
    """``R δ + Σₖ Sₖ δₖ + d = 0``: one variable, given those in its separator."""

    key: Key
    separator: tuple[Key, ...]
    r: Matrix
    """``R``, upper triangular."""
    s: tuple[Matrix, ...]
    """One ``Sₖ`` for each variable of the separator."""
    d: Vector
    message: LinearizedFactor
    """What the eliminated factors say about the separator."""
    leftover: float
    """The squared residual that remains whatever the variables are."""

    _SINGULAR: ClassVar[float] = 1e-12

    @classmethod
    def eliminate(cls, key: Key, factors: Sequence[LinearizedFactor]) -> Self:
        """Split ``factors``, which are all those left about ``key``."""
        widths = {
            other: jacobian.shape[1]
            for factor in factors
            for other, jacobian in zip(factor.keys, factor.jacobians, strict=True)
        }
        if key not in widths:
            raise np.linalg.LinAlgError(f"no factor is about {key}")
        separator = tuple(other for other in widths if other != key)
        dim = widths[key]
        columns = {key: slice(0, dim)}
        width = dim
        for other in separator:
            columns[other] = slice(width, width + widths[other])
            width += widths[other]

        rows = sum(factor.residual.shape[0] for factor in factors)
        stack = np.zeros((rows, width + 1))
        row = 0
        for factor in factors:
            below = row + factor.residual.shape[0]
            for other, jacobian in zip(factor.keys, factor.jacobians, strict=True):
                stack[row:below, columns[other]] = jacobian
            stack[row:below, width] = factor.residual
            row = below
        upper = np.linalg.qr(stack, mode="r")

        pivots = np.abs(np.diag(upper)[:dim])
        if rows < dim or float(pivots.min()) <= cls._SINGULAR * float(pivots.max()):
            raise np.linalg.LinAlgError(f"the factors do not determine {key}")
        return cls(
            key,
            separator,
            Matrix(upper[:dim, :dim]),
            tuple(Matrix(upper[:dim, columns[other]]) for other in separator),
            Vector(upper[:dim, width]),
            LinearizedFactor(
                separator,
                Vector(upper[dim:width, width]),
                tuple(Matrix(upper[dim:width, columns[other]]) for other in separator),
            ),
            float(np.sum(np.square(upper[width:, width]))),
        )

    def _pull(self, corrections: Mapping[Key, Vector]) -> Vector:
        """``Σₖ Sₖ δₖ + d``."""
        total = self.d.copy()
        for other, block in zip(self.separator, self.s, strict=True):
            total += block @ corrections[other]
        return Vector(total)

    def solve(self, corrections: Mapping[Key, Vector]) -> Vector:
        """``δ``, given those of the separator."""
        return Vector(np.linalg.solve(self.r, -self._pull(corrections)))

    def squared_residual(self, corrections: Mapping[Key, Vector]) -> float:
        residual = self.r @ corrections[self.key] + self._pull(corrections)
        return float(residual @ residual)


class MinimumDegree:
    """Orders variables for elimination: next is always the one with the fewest
    neighbours left, because all of these become connected with each other.

    Those in ``last`` go to the end. The next factors will most likely be about them
    again, and near the root there is little to be done again.
    """

    def __init__(self, last: Collection[Key] = ()) -> None:
        self._last = frozenset(last)

    def order(
        self, keys: Collection[Key], cliques: Iterable[Collection[Key]]
    ) -> list[Key]:
        """``cliques`` are the groups of variables that are connected already."""
        neighbours: dict[Key, set[Key]] = {key: set() for key in keys}
        for clique in cliques:
            for key in clique:
                neighbours[key].update(clique)
        for key, others in neighbours.items():
            others.discard(key)
        rank = {key: i for i, key in enumerate(keys)}  # settles ties
        queue = [self._entry(key, neighbours, rank) for key in keys]
        heapq.heapify(queue)
        ordered: list[Key] = []
        while queue:
            _, degree, _, key = heapq.heappop(queue)
            if key not in neighbours or degree != len(neighbours[key]):
                continue  # an entry that has been replaced since
            ordered.append(key)
            left = neighbours.pop(key)
            for other in left:
                neighbours[other] |= left
                neighbours[other] -= {key, other}
                heapq.heappush(queue, self._entry(other, neighbours, rank))
        return ordered

    def _entry(
        self, key: Key, neighbours: Mapping[Key, set[Key]], rank: Mapping[Key, int]
    ) -> tuple[bool, int, int, Key]:
        return key in self._last, len(neighbours[key]), rank[key], key


class BayesTree(Marginals):
    """The conditionals of all variables, each below the one it depends on first."""

    def __init__(self) -> None:
        self._nodes: dict[Key, Conditional] = {}
        self._parents: dict[Key, Key] = {}
        self._children: dict[Key, set[Key]] = {}
        self._roots: set[Key] = set()

    def __len__(self) -> int:
        return len(self._nodes)

    def __getitem__(self, key: Key) -> Conditional:
        return self._nodes[key]

    def with_ancestors(self, keys: Iterable[Key]) -> set[Key]:
        """Those of ``keys`` that are in the tree, and all that lies above them."""
        found: set[Key] = set()
        for key in keys:
            at: Key | None = key if key in self._nodes else None
            while at is not None and at not in found:
                found.add(at)
                at = self._parents.get(at)
        return found

    def replace(
        self,
        removed: Collection[Key],
        keys: Collection[Key],
        factors: Sequence[LinearizedFactor],
        ordering: MinimumDegree,
    ) -> None:
        """Take out the top of the tree and put a new one on.

        ``removed`` holds every ancestor of its members. ``keys`` are the variables of
        the new top, and ``factors`` all those about nothing else. What the subtrees
        in between have to say is in the tree already.
        """
        orphans = [
            child
            for key in removed
            for child in self._children[key]
            if child not in removed
        ]
        for key in removed:
            del self._nodes[key], self._children[key]
            self._parents.pop(key, None)
            self._roots.discard(key)

        waiting = [*factors, *(self._nodes[orphan].message for orphan in orphans)]
        ordered = ordering.order(keys, [factor.keys for factor in waiting])
        position = {key: i for i, key in enumerate(ordered)}
        about: dict[Key, list[LinearizedFactor]] = {key: [] for key in ordered}
        for factor in waiting:
            about[min(factor.keys, key=position.__getitem__)].append(factor)
        for key in ordered:
            self._children[key] = set()
        for key in ordered:
            node = Conditional.eliminate(key, about[key])
            self._nodes[key] = node
            if node.separator:
                parent = self._hang(node, position)
                about[parent].append(node.message)
            else:
                self._roots.add(key)
        for orphan in orphans:
            self._hang(self._nodes[orphan], position)

    def _hang(self, node: Conditional, position: Mapping[Key, int]) -> Key:
        parent = min(node.separator, key=position.__getitem__)
        self._parents[node.key] = parent
        self._children[parent].add(node.key)
        return parent

    def substitute(
        self,
        corrections: dict[Key, Vector],
        outdated: Collection[Key],
        threshold: float,
    ) -> set[Key]:
        """Bring ``corrections`` up to date from the root down, and return the keys of
        those that have changed.

        ``outdated`` are the variables whose conditionals are new, with all their
        ancestors. A change of at most ``threshold`` in every component is not made, and
        so not passed on. Far from anything new, the walk ends for that reason.
        """
        changed: set[Key] = set()
        due = [root for root in self._roots if root in outdated]
        while due:
            key = due.pop()
            solution = self._nodes[key].solve(corrections)
            if float(np.max(np.abs(solution - corrections[key]))) > threshold:
                corrections[key] = solution
                changed.add(key)
            due.extend(
                child
                for child in self._children[key]
                if child in outdated
                or not changed.isdisjoint(self._nodes[child].separator)
            )
        return changed

    def error(
        self, corrections: Mapping[Key, Vector], outdated: Collection[Key]
    ) -> float:
        """``½ Σ ‖r + J δ‖²`` over all factors, for corrections that solve all
        conditionals but the ``outdated`` ones."""
        leftover = sum(node.leftover for node in self._nodes.values())
        unsolved = sum(
            self._nodes[key].squared_residual(corrections) for key in outdated
        )
        return 0.5 * (leftover + unsolved)

    def marginal_covariance(self, *keys: Key) -> Matrix:
        """With ``H = RᵀR``, the block of ``H⁻¹`` is ``YᵀY`` for ``Rᵀ Y = E``, where
        ``E`` picks the columns of ``keys``. ``Y`` is zero except at their ancestors, so
        the cost depends on how deep they are and not on how large the tree is."""
        widths = [self._nodes[key].r.shape[0] for key in keys]
        total = sum(widths)
        involved = self.with_ancestors(keys)
        targets = {
            key: np.zeros((self._nodes[key].r.shape[0], total)) for key in involved
        }
        start = 0
        for key, width in zip(keys, widths, strict=True):
            targets[key][:, start : start + width] += np.eye(width)
            start += width
        covariance = np.zeros((total, total))
        for key in self._upwards(involved):
            node = self._nodes[key]
            y = np.linalg.solve(node.r.T, targets[key])
            for other, block in zip(node.separator, node.s, strict=True):
                targets[other] -= block.T @ y
            covariance += y.T @ y
        return Covariance.symmetrize(Matrix(covariance))

    def _upwards(self, keys: Collection[Key]) -> Iterable[Key]:
        """``keys``, which hold all their ancestors, each before its parent."""
        below = {key: len(self._children[key].intersection(keys)) for key in keys}
        ready = [key for key, count in below.items() if count == 0]
        while ready:
            key = ready.pop()
            yield key
            parent = self._parents.get(key)
            if parent is not None:
                below[parent] -= 1
                if below[parent] == 0:
                    ready.append(parent)
