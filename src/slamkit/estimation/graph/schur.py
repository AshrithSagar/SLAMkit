"""
Schur complement
================
The normal equations solved in two steps: the poses first, then each landmark.

No factor connects two landmarks. With the poses ``p`` before the landmarks ``l``, ::

    [ A   B ] [δp]     [gp]
    [ Bᵀ  C ] [δl] = - [gl]

``C`` is therefore block-diagonal, with one small block per landmark, and its inverse
costs next to nothing. Eliminating the landmarks leaves a system in the poses alone,
with the *Schur complement* ``S = A - B C⁻¹ Bᵀ`` as its matrix::

    S δp = -gp + B C⁻¹ gl,        δl = -C⁻¹ (gl + Bᵀ δp)

This is how bundle adjustment is solved.
"""
# src/slamkit/estimation/graph/schur.py

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Space
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.linear import (
    HessianBlock,
    LinearSolver,
    LinearSystem,
    Ordering,
)
from slamkit.estimation.graph.values import Key, LandmarkKey, Values
from slamkit.probability.covariance import Covariance

__all__ = [
    "SchurComplement",
    "SchurSolver",
]


@dataclass(frozen=True, slots=True)
class _Landmark:
    """The part of ``H`` that one landmark takes part in."""

    rows: slice[int, int]
    """Its place in the full system."""
    information: Matrix
    """Its block of ``C``."""
    poses: list[int]
    """The columns, among those of the poses, of the poses that saw it."""
    coupling: Matrix
    """Its part of ``B``, without the rows that are zero: those of all other poses."""


@dataclass(frozen=True, slots=True)
class _EliminatedLandmark:
    """A landmark expressed by the poses that saw it."""

    landmark: _Landmark
    covariance: Matrix
    """``C⁻¹``: how well it is known if the poses are."""
    gain: Matrix
    """``B C⁻¹``."""

    @classmethod
    def of(cls, landmark: _Landmark, damping: Vector) -> _EliminatedLandmark:
        damped = landmark.information + np.diag(damping[landmark.rows])
        covariance = Matrix(np.linalg.inv(damped))
        return cls(landmark, covariance, Matrix(landmark.coupling @ covariance))


@dataclass(frozen=True, slots=True)
class _Elimination:
    """``H`` with all landmarks eliminated, ready for any right-hand side."""

    poses: list[int]
    """The place of the poses in the full system."""
    reduced: Matrix
    """``S``, the Schur complement."""
    landmarks: Sequence[_EliminatedLandmark]

    def solve(self, target: Matrix) -> Matrix:
        """``H⁻¹ target``."""
        reduced_target = Matrix(target[self.poses])
        for eliminated in self.landmarks:
            landmark = eliminated.landmark
            reduced_target[landmark.poses] -= eliminated.gain @ target[landmark.rows]
        solution = np.zeros_like(target)
        in_poses = np.linalg.solve(self.reduced, reduced_target)
        solution[self.poses] = in_poses
        for eliminated in self.landmarks:
            landmark = eliminated.landmark
            solution[landmark.rows] = (
                eliminated.covariance @ target[landmark.rows]
                - eliminated.gain.T @ in_poses[landmark.poses]
            )
        return Matrix(solution)


class SchurComplement(LinearSystem):
    """The ``LinearSystem`` that eliminates the landmarks first.

    What is left for the poses is stored densely, as it usually fills up: two poses
    that saw the same landmark are coupled once it is gone. The cost of solving grows
    with the number of landmarks, not with its cube.

    A factor between two landmarks raises ``ValueError``.
    """

    _elimination: _Elimination | None

    @property
    def diagonal(self) -> Vector:
        diagonal = np.zeros(self.ordering.dim)
        diagonal[self._poses] = np.diag(self._between_poses)
        for landmark in self._landmarks:
            diagonal[landmark.rows] = np.diag(landmark.information)
        return Vector(diagonal)

    def multiply(self, vector: Vector) -> Vector:
        product = np.zeros(self.ordering.dim)
        in_poses = vector[self._poses]
        out_poses = self._between_poses @ in_poses
        for landmark in self._landmarks:
            own = vector[landmark.rows]
            out_poses[landmark.poses] += landmark.coupling @ own
            product[landmark.rows] = (
                landmark.information @ own
                + landmark.coupling.T @ in_poses[landmark.poses]
            )
        product[self._poses] = out_poses
        return Vector(product)

    def marginal_covariance(self, *keys: Key) -> Matrix:
        indices = self.ordering.indices(*keys)
        unit = np.zeros((self.ordering.dim, len(indices)))
        unit[indices, np.arange(len(indices))] = 1.0
        if self._elimination is None:
            self._elimination = self._eliminate(Vector(np.zeros(self.ordering.dim)))
        columns = self._elimination.solve(Matrix(unit))
        return Covariance.symmetrize(Matrix(columns[indices]))

    def _store(self, blocks: Iterable[HessianBlock]) -> None:
        keys = list(self.ordering.keys)
        poses = [key for key in keys if not isinstance(key, LandmarkKey)]
        landmarks = [key for key in keys if isinstance(key, LandmarkKey)]
        self._poses = self.ordering.indices(*poses)
        # Where a pose starts in the full system, and where among the poses.
        reduced = {full: i for i, full in enumerate(self._poses)}
        between = np.zeros((len(self._poses), len(self._poses)))
        starts = {self.ordering[key].start: key for key in landmarks}
        information = {
            key: np.zeros((len(self.ordering.indices(key)),) * 2) for key in landmarks
        }
        couplings: dict[LandmarkKey, dict[int, Matrix]] = {key: {} for key in landmarks}
        for block in blocks:
            row, column = starts.get(block.rows.start), starts.get(block.columns.start)
            if column is None:
                if row is None:
                    i, j = reduced[block.rows.start], reduced[block.columns.start]
                    height, width = block.values.shape
                    between[i : i + height, j : j + width] += block.values
                # Otherwise it is in ``Bᵀ``, and its transpose is in ``B`` already.
            elif row is None:
                coupling, i = couplings[column], reduced[block.rows.start]
                coupling[i] = (
                    Matrix(coupling[i] + block.values)
                    if i in coupling
                    else block.values
                )
            elif row == column:
                information[row] += block.values
            else:
                raise ValueError(f"a factor connects two landmarks, {row} and {column}")
        self._between_poses = Matrix(between)
        self._landmarks = [
            self._gather(self.ordering[key], Matrix(information[key]), couplings[key])
            for key in landmarks
        ]
        self._elimination = None

    @staticmethod
    def _gather(
        rows: slice[int, int], information: Matrix, couplings: Mapping[int, Matrix]
    ) -> _Landmark:
        return _Landmark(
            rows,
            information,
            [
                i
                for start, values in couplings.items()
                for i in range(start, start + values.shape[0])
            ],
            Matrix(
                np.vstack([np.zeros((0, information.shape[0])), *couplings.values()])
            ),
        )

    def _solve(self, damping: Vector) -> Vector:
        target = Matrix(-self.gradient[:, None])
        return Vector(self._eliminate(damping).solve(target)[:, 0])

    def _eliminate(self, damping: Vector) -> _Elimination:
        reduced = self._between_poses + np.diag(damping[self._poses])
        eliminated = [_EliminatedLandmark.of(lm, damping) for lm in self._landmarks]
        for one in eliminated:
            seen_from = one.landmark.poses
            reduced[np.ix_(seen_from, seen_from)] -= one.gain @ one.landmark.coupling.T
        return _Elimination(self._poses, Matrix(reduced), eliminated)


class SchurSolver(LinearSolver):
    """Builds ``SchurComplement``. For maps with many more landmarks than poses. Pass
    one to an optimiser::

        LevenbergMarquardt(solver=SchurSolver())
    """

    def linearize[S: Space](
        self, graph: FactorGraph[S], values: Values[S], ordering: Ordering | None = None
    ) -> SchurComplement:
        return SchurComplement(graph, values, ordering)
