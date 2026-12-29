"""
Linear system
=============
The Gauss-Newton normal equations of a factor graph, ``H δ = -g`` with
``H = Jᵀ J`` and ``g = Jᵀ r`` over the stacked whitened factors.

Dense, which keeps the code obvious and is fine for the problem sizes the
examples use. A sparse (or Schur-complement, or incremental) solver would
replace this class without touching the factors or the optimisers' logic.
"""
# src/slamkit/estimation/graph/linear.py

from collections.abc import Iterable, Mapping

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Space
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.values import Key, Values

__all__ = [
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


class NormalEquations:
    """``H δ = -g`` for a graph linearised at ``values``."""

    def __init__[S: Space](
        self, graph: FactorGraph[S], values: Values[S], ordering: Ordering | None = None
    ) -> None:
        self._ordering = ordering if ordering is not None else Ordering.of(values)
        n = self._ordering.dim
        hessian = np.zeros((n, n))
        gradient = np.zeros(n)
        for factor in graph:
            linearized = factor.linearize(values)
            blocks = [self._ordering[key] for key in linearized.keys]
            for bi, ji in zip(blocks, linearized.jacobians, strict=True):
                gradient[bi] += ji.T @ linearized.residual
                for bj, jj in zip(blocks, linearized.jacobians, strict=True):
                    hessian[bi, bj] += ji.T @ jj
        self._hessian = Matrix(hessian)
        self._gradient = Vector(gradient)

    @property
    def ordering(self) -> Ordering:
        return self._ordering

    @property
    def hessian(self) -> Matrix:
        return self._hessian

    @property
    def gradient(self) -> Vector:
        return self._gradient

    def solve(self, damping: float = 0.0) -> Mapping[Key, Vector]:
        """Solve ``(H + λ·diag(H)) δ = -g``; ``λ = 0`` is the Gauss-Newton step."""
        system = self._hessian + damping * np.diag(np.diag(self._hessian))
        return self._ordering.split(Vector(np.linalg.solve(system, -self._gradient)))

    def covariance(self) -> Matrix:
        """``H⁻¹``: the Laplace approximation of the joint posterior covariance."""
        return Matrix(np.linalg.inv(self._hessian))
