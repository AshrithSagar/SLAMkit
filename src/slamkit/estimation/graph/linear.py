"""
Linear system
=============
The Gauss-Newton normal equations of a factor graph, ``H δ = -g`` with
``H = Jᵀ J`` and ``g = Jᵀ r`` over the stacked whitened factors.

How ``H`` is stored and factorised is a strategy: a ``LinearSolver`` builds a
``LinearSystem``. Assembly
from the factors is written once; a subclass only stores the blocks, solves and
inverts. ``NormalEquations`` here is dense, which keeps the code obvious and is
fine for a few hundred variables. ``slamkit.estimation.graph.sparse`` holds the
sparse one, for pose graphs with thousands (it needs the ``sparse`` extra), and
``slamkit.estimation.graph.schur`` one that eliminates the landmarks first, for maps
with many of them.
"""
# src/slamkit/estimation/graph/linear.py

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Space
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.values import Key, Values
from slamkit.probability.covariance import Covariance

__all__ = [
    "DenseSolver",
    "HessianBlock",
    "LinearSolver",
    "LinearSystem",
    "Marginals",
    "NormalEquations",
    "Ordering",
]


class Ordering:
    """Assigns each variable a contiguous block of columns."""

    def __init__(self, sizes: Mapping[Key, int]) -> None:
        self._blocks: dict[Key, slice[int, int]] = {}
        offset = 0
        for key, size in sizes.items():
            self._blocks[key] = slice(offset, offset + size)
            offset += size
        self._dim = offset

    @classmethod
    def of[S: Space](cls, values: Values[S]) -> Ordering:
        return cls({key: values[key].DOF for key in values})

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def keys(self) -> Iterable[Key]:
        return self._blocks.keys()

    def __getitem__(self, key: Key) -> slice[int, int]:
        return self._blocks[key]

    def indices(self, *keys: Key) -> list[int]:
        """Flat column indices of ``keys``' blocks, in the given order."""
        return [
            i
            for key in keys
            for i in range(self._blocks[key].start, self._blocks[key].stop)
        ]

    def split(self, vector: Vector) -> Mapping[Key, Vector]:
        """Cut a full-length vector into per-key blocks."""
        return {key: Vector(vector[block]) for key, block in self._blocks.items()}

    def join(self, vectors: Mapping[Key, Vector]) -> Vector:
        """Put per-key blocks back into a full-length vector: the inverse of ``split``."""
        joined = np.zeros(self._dim)
        for key, block in self._blocks.items():
            joined[block] = vectors[key]
        return Vector(joined)


@dataclass(frozen=True, slots=True)
class HessianBlock:
    """One factor's ``Jᵢᵀ Jⱼ``, to be added to ``H`` at ``(rows, columns)``."""

    rows: slice[int, int]
    columns: slice[int, int]
    values: Matrix


class Marginals(ABC):
    """The uncertainty of a solved graph: the Laplace approximation of its posterior."""

    @abstractmethod
    def marginal_covariance(self, *keys: Key) -> Matrix:
        """The joint covariance of ``keys``, in the given order."""


class LinearSystem(Marginals):
    """``H δ = -g`` for a graph linearised at ``values``."""

    def __init__[S: Space](
        self, graph: FactorGraph[S], values: Values[S], ordering: Ordering | None = None
    ) -> None:
        self._ordering = ordering if ordering is not None else Ordering.of(values)
        gradient = np.zeros(self._ordering.dim)
        blocks: list[HessianBlock] = []
        for factor in graph:
            linearized = factor.linearize(values)
            slices = [self._ordering[key] for key in linearized.keys]
            for bi, ji in zip(slices, linearized.jacobians, strict=True):
                gradient[bi] += ji.T @ linearized.residual
                for bj, jj in zip(slices, linearized.jacobians, strict=True):
                    blocks.append(HessianBlock(bi, bj, Matrix(ji.T @ jj)))
        self._gradient = Vector(gradient)
        self._store(blocks)

    @property
    def ordering(self) -> Ordering:
        return self._ordering

    @property
    def gradient(self) -> Vector:
        return self._gradient

    def solve(self, damping: Vector | None = None) -> Mapping[Key, Vector]:
        """Solve ``(H + diag(damping)) δ = -g``; without damping it is the
        Gauss-Newton step."""
        added = damping if damping is not None else Vector(np.zeros(self._ordering.dim))
        return self._ordering.split(self._solve(added))

    def covariance(self) -> Matrix:
        """``H⁻¹``: the Laplace approximation of the joint posterior covariance.

        It is dense whatever the storage, so for a large graph ask for the
        ``marginal_covariance`` of the variables you need instead.
        """
        return self.marginal_covariance(*self._ordering.keys)

    @property
    @abstractmethod
    def diagonal(self) -> Vector:
        """The diagonal of ``H``."""

    @abstractmethod
    def multiply(self, vector: Vector) -> Vector:
        """``H v``, for a full-length ``v``."""

    @abstractmethod
    def marginal_covariance(self, *keys: Key) -> Matrix:
        """The block of ``H⁻¹`` belonging to ``keys``, in the given order."""

    @abstractmethod
    def _store(self, blocks: Iterable[HessianBlock]) -> None:
        """Build ``H`` by summing ``blocks``."""

    @abstractmethod
    def _solve(self, damping: Vector) -> Vector:
        """The full-length solution of the damped system."""


class NormalEquations(LinearSystem):
    """The dense ``LinearSystem``."""

    @property
    def hessian(self) -> Matrix:
        return self._hessian

    @property
    def diagonal(self) -> Vector:
        return Vector(np.diag(self._hessian))

    def multiply(self, vector: Vector) -> Vector:
        return Vector(self._hessian @ vector)

    def covariance(self) -> Matrix:
        return Covariance.symmetrize(Matrix(np.linalg.inv(self._hessian)))

    def marginal_covariance(self, *keys: Key) -> Matrix:
        indices = self.ordering.indices(*keys)
        return Matrix(self.covariance()[np.ix_(indices, indices)])

    def _store(self, blocks: Iterable[HessianBlock]) -> None:
        hessian = np.zeros((self.ordering.dim, self.ordering.dim))
        for block in blocks:
            hessian[block.rows, block.columns] += block.values
        self._hessian = Matrix(hessian)

    def _solve(self, damping: Vector) -> Vector:
        system = self._hessian + np.diag(damping)
        return Vector(np.linalg.solve(system, -self.gradient))


class LinearSolver(ABC):
    """Chooses the ``LinearSystem`` that optimisers and marginals work with."""

    @abstractmethod
    def linearize[S: Space](
        self, graph: FactorGraph[S], values: Values[S], ordering: Ordering | None = None
    ) -> LinearSystem:
        """The normal equations of ``graph`` at ``values``. The variables are laid out
        by ``ordering``, or in the order of ``values`` without one."""


class DenseSolver(LinearSolver):
    """Builds ``NormalEquations``."""

    def linearize[S: Space](
        self, graph: FactorGraph[S], values: Values[S], ordering: Ordering | None = None
    ) -> NormalEquations:
        return NormalEquations(graph, values, ordering)
