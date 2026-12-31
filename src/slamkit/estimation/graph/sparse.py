"""
Sparse linear system
====================
The normal equations with ``H`` stored sparsely and factorised by SuperLU.

A factor only couples the variables it names, so in a pose graph almost all of
``H`` is zero. Storing and factorising it densely costs ``O(n²)`` memory and
``O(n³)`` time, which rules out thousands of poses.

This module needs SciPy (``slamkit[sparse]``), which is why the package does not
import it for you.
"""
# src/slamkit/estimation/graph/sparse.py

from collections.abc import Iterable

import numpy as np
from scipy.sparse import coo_array, csc_array, diags_array
from scipy.sparse.linalg import SuperLU, splu

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Space
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.linear import (
    HessianBlock,
    LinearSolver,
    LinearSystem,
    Ordering,
)
from slamkit.estimation.graph.values import Key, Values
from slamkit.probability.covariance import Covariance

__all__ = [
    "SparseNormalEquations",
    "SparseSolver",
]


class SparseNormalEquations(LinearSystem):
    """The sparse ``LinearSystem``.

    Marginals come from solving ``H X = E`` for just the columns asked for, so
    they cost one factorisation however large the graph is.
    """

    _factorization: SuperLU | None

    @property
    def diagonal(self) -> Vector:
        return Vector(self._hessian.diagonal())

    def multiply(self, vector: Vector) -> Vector:
        return Vector(self._hessian @ vector)

    def marginal_covariance(self, *keys: Key) -> Matrix:
        indices = self.ordering.indices(*keys)
        unit = np.zeros((self.ordering.dim, len(indices)))
        unit[indices, np.arange(len(indices))] = 1.0
        if self._factorization is None:
            self._factorization = self._factorize(self._hessian)
        columns = self._factorization.solve(unit)
        return Covariance.symmetrize(Matrix(columns[indices]))

    def _store(self, blocks: Iterable[HessianBlock]) -> None:
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for block in blocks:
            block_rows = range(block.rows.start, block.rows.stop)
            block_columns = range(block.columns.start, block.columns.stop)
            rows.extend(row for row in block_rows for _ in block_columns)
            columns.extend(column for _ in block_rows for column in block_columns)
            values.extend(block.values.ravel().tolist())
        dim = self.ordering.dim
        # Converting to CSC sums the entries that several factors share.
        self._hessian = coo_array((values, (rows, columns)), shape=(dim, dim)).tocsc()
        self._factorization = None

    def _solve(self, damping: Vector) -> Vector:
        damped = self._hessian + diags_array(damping)
        return Vector(self._factorize(damped.tocsc()).solve(-self.gradient))

    @staticmethod
    def _factorize(matrix: csc_array) -> SuperLU:
        """An LU factorisation ordered for a symmetric positive-definite matrix.

        A singular system raises the same error as the dense solver does.
        """
        try:
            return splu(
                matrix,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
        except RuntimeError as error:
            raise np.linalg.LinAlgError(str(error)) from error


class SparseSolver(LinearSolver):
    """Builds ``SparseNormalEquations``. Pass one to an optimiser::

    LevenbergMarquardt(solver=SparseSolver())
    """

    def linearize[S: Space](
        self, graph: FactorGraph[S], values: Values[S], ordering: Ordering | None = None
    ) -> SparseNormalEquations:
        return SparseNormalEquations(graph, values, ordering)
