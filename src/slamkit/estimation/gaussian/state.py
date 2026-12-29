"""
Gaussian SLAM state
===================
The joint Gaussian over the pose, the landmarks and a few past poses, and its
layout: the pose comes first, the rest in the order it was added.

This class owns *bookkeeping only*: where each block lives in the covariance,
how the state grows, and how a tangent-space correction is applied. The
filter equations live in ``GaussianSlam``; how they are linearised lives in a
``Linearizer``.

A past pose is a *clone* of the pose (stochastic cloning, Roumeliotis & Burdick
2002): a copy that starts out equal to it, does not move with it, and is
corrected along with everything else. It lets a landmark that several poses
have seen enter the map with its exact correlation to all of them. Clones are
bookkeeping, not map: ``landmarks`` and ``joint_covariance`` leave them out.

The pose is kept on its manifold and the covariance in its (right) tangent
space, so this is an error-state filter: corrections are retracted with ``⊕``
rather than added to a parameter vector.
"""
# src/slamkit/estimation/gaussian/state.py

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.motion.model import MotionLinearization
from slamkit.probability.covariance import Covariance
from slamkit.sensing.observation import MeasurementLinearization

__all__ = [
    "GaussianSlamState",
    "PoseStamp",
]


@dataclass(frozen=True, slots=True, order=True)
class PoseStamp:
    """The moment after ``motions`` motions, and the pose at it."""

    motions: int


class GaussianSlamState[S: Space]:
    """Mean (a pose, landmark positions, clones) and joint covariance."""

    def __init__(
        self, pose: Pose[S, WorldFrame, BodyFrame], pose_covariance: Matrix
    ) -> None:
        Covariance.validate(pose_covariance, pose.DOF)
        self._pose: Pose[S, WorldFrame, BodyFrame] = pose
        self._landmarks: dict[LandmarkId, Point[S, WorldFrame]] = {}
        self._now = PoseStamp(0)
        self._clones: dict[PoseStamp, Pose[S, WorldFrame, BodyFrame]] = {}
        self._pose_block = slice(0, pose.DOF)
        self._blocks: dict[LandmarkId | PoseStamp, slice[int, int]] = {}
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
        """Of everything, clones included."""
        return self._covariance

    @property
    def dim(self) -> int:
        return self._covariance.shape[0]

    @property
    def landmarks(self) -> Mapping[LandmarkId, Point[S, WorldFrame]]:
        return dict(self._landmarks)

    @property
    def now(self) -> PoseStamp:
        """The stamp of the current pose."""
        return self._now

    @property
    def clones(self) -> Mapping[PoseStamp, Pose[S, WorldFrame, BodyFrame]]:
        return dict(self._clones)

    def pose_at(self, stamp: PoseStamp) -> Pose[S, WorldFrame, BodyFrame]:
        """The current pose, or a past one that was cloned, as believed now."""
        return self._pose if stamp == self._now else self._clones[stamp]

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

    def embed_poses(
        self, stamps: Sequence[PoseStamp], jacobians: Sequence[Matrix]
    ) -> Matrix:
        """Scatter Jacobians with respect to the poses at ``stamps`` into a full-width
        one. Stamps may repeat: several sensors see from one pose."""
        embedded = np.zeros((jacobians[0].shape[0], self.dim))
        for stamp, jacobian in zip(stamps, jacobians, strict=True):
            block = self._pose_block if stamp == self._now else self._blocks[stamp]
            embedded[:, block] += jacobian
        return Matrix(embedded)

    # ── Mutation ──────────────────────────────────────────────────────────────

    def propagate(self, motion: MotionLinearization[S]) -> None:
        """``x ← g(x, u)``; ``P_xx ← F P_xx Fᵀ + Q``, ``P_xm ← F P_xm``. Landmarks
        and clones are static."""
        f, p = motion.wrt_pose, self._covariance
        p[self._pose_block, :] = f @ p[self._pose_block, :]
        p[:, self._pose_block] = p[:, self._pose_block] @ f.T
        p[self._pose_block, self._pose_block] += motion.noise_covariance
        self._covariance = Covariance.symmetrize(p)
        self._pose = motion.predicted
        self._now = PoseStamp(self._now.motions + 1)

    def augment(
        self,
        landmark_id: LandmarkId,
        position: Point[S, WorldFrame],
        dependence: Matrix,
        covariance: Matrix,
    ) -> None:
        """Append a landmark that is ``dependence`` times the error of the state so far,
        plus an independent error with the given ``covariance``."""
        if landmark_id in self._landmarks:
            raise KeyError(f"landmark {landmark_id} is already in the state")
        self._grow(landmark_id, dependence, covariance)
        self._landmarks[landmark_id] = position

    def retain_poses(self, stamps: Collection[PoseStamp]) -> None:
        """Keep clones of the poses at ``stamps`` and no others. The current pose is
        cloned if it is among them; a past one can only be kept."""
        for stamp in self._clones.keys() - set(stamps):
            self._shrink(stamp)
            del self._clones[stamp]
        if self._now in stamps and self._now not in self._clones:
            dof = self._pose.DOF
            itself = self.embed_poses([self._now], [Matrix(np.eye(dof))])
            self._grow(self._now, itself, Matrix(np.zeros((dof, dof))))
            self._clones[self._now] = self._pose

    def drop(self, landmark_id: LandmarkId) -> None:
        """Marginalise a landmark out. What it has taught the rest of the state stays."""
        self._shrink(landmark_id)
        del self._landmarks[landmark_id]

    def _grow(
        self, key: LandmarkId | PoseStamp, dependence: Matrix, covariance: Matrix
    ) -> None:
        """Append the rows and columns of a new variable."""
        n = self.dim
        block = slice(n, n + covariance.shape[0])
        involved = np.flatnonzero(dependence.any(axis=0))  # a pose or a few, of all
        jacobian = Matrix(dependence[:, involved])
        cross = jacobian @ self._covariance[involved, :]
        inherited = Covariance.propagate(
            jacobian, Matrix(self._covariance[np.ix_(involved, involved)])
        )
        grown = np.zeros((block.stop, block.stop))
        grown[:n, :n] = self._covariance
        grown[n:, :n] = cross
        grown[:n, n:] = cross.T
        grown[n:, n:] = covariance + inherited
        self._covariance = Covariance.symmetrize(Matrix(grown))
        self._blocks[key] = block

    def _shrink(self, key: LandmarkId | PoseStamp) -> None:
        """Delete the rows and columns of a variable."""
        block = self._blocks.pop(key)
        indices = list(range(block.start, block.stop))
        self._covariance = Matrix(
            np.delete(np.delete(self._covariance, indices, 0), indices, 1)
        )
        for remaining, other in self._blocks.items():
            if other.start >= block.stop:
                size = len(indices)
                self._blocks[remaining] = slice(other.start - size, other.stop - size)

    def correct(self, delta: Vector, covariance: Matrix) -> None:
        """Retract a tangent-space correction and replace the covariance."""
        if delta.shape != (self.dim,) or covariance.shape != (self.dim, self.dim):
            raise ValueError("correction does not match the state dimension")
        self._pose = self._pose.oplus(Vector(delta[self._pose_block]))
        for landmark_id, landmark in self._landmarks.items():
            self._landmarks[landmark_id] = landmark.oplus(
                Vector(delta[self.block(landmark_id)])
            )
        for stamp, clone in self._clones.items():
            self._clones[stamp] = clone.oplus(Vector(delta[self._blocks[stamp]]))
        self._covariance = Covariance.symmetrize(covariance)
