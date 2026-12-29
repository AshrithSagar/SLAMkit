"""
Gaussian SLAM state
===================
The joint Gaussian over ``[pose, landmark₁, landmark₂, ...]`` and its layout.

This class owns *bookkeeping only*: where each block lives in the covariance,
how the state grows, and how a tangent-space correction is applied. The
filter equations live in ``GaussianSlam``; how they are linearised lives in a
``Linearizer``.

The pose is kept on its manifold and the covariance in its (right) tangent
space, so this is an error-state filter: corrections are retracted with ``⊕``
rather than added to a parameter vector.
"""
# src/slamkit/estimation/gaussian/state.py

from collections.abc import Collection, Mapping, Sequence

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.motion.model import MotionLinearization
from slamkit.probability.covariance import Covariance
from slamkit.sensing.observation import LandmarkInitialization, MeasurementLinearization

__all__ = [
    "GaussianSlamState",
]


class GaussianSlamState[S: Space]:
    """Mean (a pose and landmark positions) and joint covariance."""

    def __init__(
        self, pose: Pose[S, WorldFrame, BodyFrame], pose_covariance: Matrix
    ) -> None:
        Covariance.validate(pose_covariance, pose.DOF)
        self._pose: Pose[S, WorldFrame, BodyFrame] = pose
        self._landmarks: dict[LandmarkId, Point[S, WorldFrame]] = {}
        self._pose_block = slice(0, pose.DOF)
        self._blocks: dict[LandmarkId, slice[int, int]] = {}
        self._covariance: Matrix = Matrix(pose_covariance, dtype=np.float64)

    # ── Read access ───────────────────────────────────────────────────────────

    @property
    def pose(self) -> Pose[S, WorldFrame, BodyFrame]:
        return self._pose

    @property
    def pose_covariance(self) -> Matrix:
        return Matrix(self._covariance[self._pose_block, self._pose_block])

    @property
    def covariance(self) -> Matrix:
        return self._covariance

    @property
    def dim(self) -> int:
        return self._covariance.shape[0]

    @property
    def landmarks(self) -> Mapping[LandmarkId, Point[S, WorldFrame]]:
        return dict(self._landmarks)

    def landmark_ids(self) -> Collection[LandmarkId]:
        return self._landmarks.keys()

    def landmark(self, landmark_id: LandmarkId) -> Point[S, WorldFrame]:
        return self._landmarks[landmark_id]

    def landmark_covariance(self, landmark_id: LandmarkId) -> Matrix:
        block = self.block(landmark_id)
        return Matrix(self._covariance[block, block])

    def block(self, landmark_id: LandmarkId) -> slice[int, int]:
        return self._blocks[landmark_id]

    def joint_covariance(self, landmark_ids: Sequence[LandmarkId]) -> Matrix:
        """The marginal covariance of ``[pose, landmark₁, …, landmarkₖ]``."""
        blocks = (self._pose_block, *(self._blocks[lid] for lid in landmark_ids))
        indices = [i for block in blocks for i in range(block.start, block.stop)]
        return Matrix(self._covariance[np.ix_(indices, indices)])

    def embed(
        self, linearization: MeasurementLinearization, landmark_id: LandmarkId
    ) -> Matrix:
        """Scatter an observation's pose/landmark Jacobians into a full-width ``H``."""
        jacobian = np.zeros((linearization.innovation.shape[0], self.dim))
        jacobian[:, self._pose_block] = linearization.wrt_pose
        jacobian[:, self.block(landmark_id)] = linearization.wrt_landmark
        return Matrix(jacobian)

    # ── Mutation ──────────────────────────────────────────────────────────────

    def propagate(self, motion: MotionLinearization[S]) -> None:
        """``x ← g(x, u)``; ``P_xx ← F P_xx Fᵀ + Q``, ``P_xm ← F P_xm``. Landmarks are static."""
        f, p = motion.wrt_pose, self._covariance
        p[self._pose_block, :] = f @ p[self._pose_block, :]
        p[:, self._pose_block] = p[:, self._pose_block] @ f.T
        p[self._pose_block, self._pose_block] += motion.noise_covariance
        self._covariance = Covariance.symmetrize(p)
        self._pose = motion.predicted

    def augment(
        self, landmark_id: LandmarkId, initialization: LandmarkInitialization[S]
    ) -> None:
        """Append a landmark, correlated with everything through the current pose."""
        if landmark_id in self._landmarks:
            raise KeyError(f"landmark {landmark_id} is already in the state")
        n = self.dim
        own_block = slice(n, n + initialization.position.DOF)
        jx = initialization.wrt_pose
        cross = jx @ self._covariance[self._pose_block, :]
        own = initialization.covariance(self.pose_covariance)
        grown = np.zeros((own_block.stop, own_block.stop))
        grown[:n, :n] = self._covariance
        grown[n:, :n] = cross
        grown[:n, n:] = cross.T
        grown[n:, n:] = own
        self._covariance = Covariance.symmetrize(Matrix(grown))
        self._landmarks[landmark_id] = initialization.position
        self._blocks[landmark_id] = own_block

    def drop(self, landmark_id: LandmarkId) -> None:
        """Marginalise a landmark out: delete its rows and columns. What it has
        taught the rest of the state stays."""
        block = self._blocks.pop(landmark_id)
        del self._landmarks[landmark_id]
        indices = list(range(block.start, block.stop))
        self._covariance = Matrix(
            np.delete(np.delete(self._covariance, indices, 0), indices, 1)
        )
        for lid, other in self._blocks.items():
            if other.start >= block.stop:
                size = len(indices)
                self._blocks[lid] = slice(other.start - size, other.stop - size)

    def correct(self, delta: Vector, covariance: Matrix) -> None:
        """Retract a tangent-space correction and replace the covariance."""
        if delta.shape != (self.dim,) or covariance.shape != (self.dim, self.dim):
            raise ValueError("correction does not match the state dimension")
        self._pose = self._pose.oplus(Vector(delta[self._pose_block]))
        for landmark_id, landmark in self._landmarks.items():
            self._landmarks[landmark_id] = landmark.oplus(
                Vector(delta[self.block(landmark_id)])
            )
        self._covariance = Covariance.symmetrize(covariance)
