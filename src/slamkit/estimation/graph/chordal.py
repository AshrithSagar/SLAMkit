"""
Chordal relaxation
==================
A start for pose graphs that solves for the rotations first.

What makes a pose graph hard are its rotations. If they were known, the positions
would follow from linear least squares. The rotations alone would, too, but for the
condition that each is a rotation. So the condition is dropped, and restored at the end
(Martinec & Pajdla 2007; Carlone et al., *Initialization techniques for 3D SLAM*, 2015):

1. ``min Σ κ ‖Rᵢ Rᵢⱼ - Rⱼ‖²`` over arbitrary matrices ``Rᵢ``;
2. replace each by the rotation nearest to it;
3. ``min Σ τ ‖tᵢ + Rᵢ tᵢⱼ - tⱼ‖²`` over the positions.

The distance ``‖A - B‖`` between two rotations is a chord through the space of matrices
where the angle between them is the arc, hence the name.
"""
# src/slamkit/estimation/graph/chordal.py

from collections.abc import Collection, Mapping, Sequence
from typing import final

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.estimation.graph.factors import BetweenFactor, Factor
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.initialization import PoseInitializer, SpanningTree
from slamkit.estimation.graph.linear import DenseSolver, LinearSolver, Ordering
from slamkit.estimation.graph.values import Key, PoseKey, Values
from slamkit.geometry.pose import Pose
from slamkit.probability.gaussian import GaussianNoise

__all__ = [
    "ChordalRelaxation",
]


@final
class _Difference[S: Space](Factor[S]):
    """``r = A yᵢ + b - yⱼ`` in unknown vectors ``y``, one for each pose: its rotation
    matrix or its position. A key names the pose that the vector belongs to.

    One of the two may be ``known`` and is then a constant. The residual is linear, so
    it is evaluated at ``y = 0`` whatever the values, and the first step is the solution.
    """

    def __init__(
        self,
        edge: BetweenFactor[S],
        transfer: Matrix,
        offset: Vector,
        variance: float,
        known: Mapping[PoseKey, Vector],
    ) -> None:
        dim = offset.shape[0]
        parts = {edge.first: transfer, edge.second: Matrix(-np.eye(dim))}
        residual = offset
        for key in parts.keys() & known.keys():
            residual = Vector(residual + parts.pop(key) @ known[key])
        super().__init__(tuple(parts), GaussianNoise(Matrix(variance * np.eye(dim))))
        self._residual = residual
        self._jacobians = tuple(parts.values())

    def evaluate(self, values: Values[S]) -> tuple[Vector, tuple[Matrix, ...]]:
        return self._residual, self._jacobians


@final
class ChordalRelaxation(PoseInitializer):
    """Finds all rotations together, then all positions, each by one linear solve.

    All edges have a say, in proportion to their precision, so errors are spread over
    the loops instead of adding up along a path. It needs no start of its own. A wrong
    loop closure still does harm, because nothing here resists outliers.

    An edge counts with the average precision of its rotation, and of its translation:
    that some directions may be better known than others is left to the optimiser that
    comes after.

    The default solver is dense, as for the optimisers. With more than a few hundred
    poses pass a ``SparseSolver``.
    """

    def __init__(self, solver: LinearSolver | None = None) -> None:
        self._solver = solver if solver is not None else DenseSolver()

    def initialize[S: Space](
        self,
        edges: Sequence[BetweenFactor[S]],
        root: PoseKey,
        pose: Pose[S, WorldFrame, BodyFrame],
    ) -> Values[S]:
        # Also finds out whether the edges connect all poses.
        values = SpanningTree().initialize(edges, root, pose)
        unknown = [key for key in values.poses if key != root]
        if not unknown:
            return values
        rotations = self._rotations(edges, unknown, root, pose)
        positions = self._positions(edges, unknown, root, pose, rotations)
        for key in unknown:
            values.set_pose(key, pose.geometry.pose(rotations[key], positions[key]))
        return values

    def _rotations[S: Space](
        self,
        edges: Sequence[BetweenFactor[S]],
        unknown: Collection[PoseKey],
        root: PoseKey,
        pose: Pose[S, WorldFrame, BodyFrame],
    ) -> Mapping[PoseKey, Matrix]:
        """Each matrix is one unknown vector, row after row: then ``R Rᵢⱼ`` is
        ``(I ⊗ Rᵢⱼᵀ)`` times that of ``R``."""
        n = pose.translation.shape[0]
        known = {root: Vector(pose.rotation.ravel())}
        differences = [
            _Difference(
                edge,
                Matrix(np.kron(np.eye(n), edge.measured.rotation.T), dtype=np.float64),
                Vector(np.zeros(n * n)),
                self._variance(edge, slice(n, None)),
                known,
            )
            for edge in edges
        ]
        solution = self._solve(differences, unknown, n * n)
        found = {
            key: pose.geometry.nearest_rotation(Matrix(solution[key].reshape(n, n)))
            for key in unknown
        }
        return {root: pose.rotation, **found}

    def _positions[S: Space](
        self,
        edges: Sequence[BetweenFactor[S]],
        unknown: Collection[PoseKey],
        root: PoseKey,
        pose: Pose[S, WorldFrame, BodyFrame],
        rotations: Mapping[PoseKey, Matrix],
    ) -> Mapping[Key, Vector]:
        n = pose.translation.shape[0]
        known = {root: pose.translation}
        differences = [
            _Difference(
                edge,
                Matrix(np.eye(n)),
                Vector(rotations[edge.first] @ edge.measured.translation),
                self._variance(edge, slice(0, n)),
                known,
            )
            for edge in edges
        ]
        return self._solve(differences, unknown, n)

    def _solve[S: Space](
        self,
        differences: Sequence[_Difference[S]],
        unknown: Collection[PoseKey],
        dim: int,
    ) -> Mapping[Key, Vector]:
        ordering = Ordering(dict.fromkeys(unknown, dim))
        return self._solver.linearize(
            FactorGraph(differences), Values[S](), ordering
        ).solve()

    @staticmethod
    def _variance[S: Space](
        edge: BetweenFactor[S], block: slice[int, int | None]
    ) -> float:
        """The average over the directions in ``block``."""
        return float(np.mean(np.diag(edge.noise.covariance)[block]))
