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

A *sighting error* is what the sightings of one landmark by one sensor are off by
at the moment, as far as it lasts (see ``ErrorPersistence``). It fades from motion to
motion and is bookkeeping too.

The pose is kept on its manifold and the covariance in its (right) tangent
space, so this is an error-state filter: corrections are retracted with ``⊕``
rather than added to a parameter vector.
"""
# src/slamkit/estimation/gaussian/state.py

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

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
    "SightingError",
]


@dataclass(frozen=True, slots=True, order=True)
class PoseStamp:
    """The moment after ``motions`` motions, and the pose at it."""

    motions: int


@dataclass(frozen=True, slots=True)
class SightingError:
    """The lasting error in one sensor's sightings of one landmark."""

    landmark_id: LandmarkId
    sensor_name: str


@dataclass(frozen=True, slots=True)
class _Fading:
    """The mean of a lasting error, and the spread it returns to if left alone."""

    mean: Vector
    spread: Matrix


type _Variable = LandmarkId | PoseStamp | SightingError


class GaussianSlamState[S: Space]:
    """Mean (a pose, landmark positions, clones) and joint covariance."""

    _NEGLIGIBLE: ClassVar[float] = 0.01
    """Correlations, and means in standard deviations, below which a sighting error
    counts as forgotten."""

    def __init__(
        self, pose: Pose[S, WorldFrame, BodyFrame], pose_covariance: Matrix
    ) -> None:
        Covariance.validate(pose_covariance, pose.DOF)
        self._pose: Pose[S, WorldFrame, BodyFrame] = pose
        self._landmarks: dict[LandmarkId, Point[S, WorldFrame]] = {}
        self._now = PoseStamp(0)
        self._clones: dict[PoseStamp, Pose[S, WorldFrame, BodyFrame]] = {}
        self._pose_block = slice(0, pose.DOF)
        self._errors: dict[SightingError, _Fading] = {}
        self._blocks: dict[_Variable, slice[int, int]] = {}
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
        """Of everything, clones and sighting errors included."""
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

    @property
    def sighting_errors(self) -> Mapping[SightingError, Vector]:
        return {key: error.mean for key, error in self._errors.items()}

    def error_block(self, key: SightingError) -> slice[int, int]:
        return self._blocks[key]

    def add_error(self, key: SightingError, spread: Matrix) -> None:
        """Append an error that nothing is known of but its ``spread``."""
        dof = spread.shape[0]
        self._grow(key, Matrix(np.zeros((dof, self.dim))), spread)
        self._errors[key] = _Fading(Vector(np.zeros(dof)), spread)

    def fade_errors(self, retention: float) -> None:
        """Let every sighting error shrink to ``retention`` of itself, and as much new
        error come in as keeps its spread. Drop those that nothing is left of: they
        would only make the state larger."""
        for key, error in list(self._errors.items()):
            block = self._blocks[key]
            self._covariance[block, :] *= retention
            self._covariance[:, block] *= retention
            self._covariance[block, block] += (1.0 - retention**2) * error.spread
            self._errors[key] = _Fading(Vector(retention * error.mean), error.spread)
            if self._is_forgotten(block, self._errors[key]):
                self._shrink(key)
                del self._errors[key]

    def _is_forgotten(self, block: slice[int, int], error: _Fading) -> bool:
        """Whether leaving out an error would change next to nothing. It is not enough
        that nothing is known of the error itself: that is so for one that has just
        come in, while the landmark placed by its sighting depends on it entirely."""
        deviations = np.sqrt(np.diag(error.spread))
        if np.any(np.abs(error.mean) > self._NEGLIGIBLE * deviations):
            return False
        others = np.sqrt(np.diag(self._covariance))
        shared = self._covariance[block, :] / np.outer(deviations, others)
        shared[:, block] -= error.spread / np.outer(deviations, deviations)
        return bool(np.all(np.abs(shared) < self._NEGLIGIBLE))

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
        for key in [key for key in self._errors if key.landmark_id == landmark_id]:
            self._shrink(key)
            del self._errors[key]

    def _grow(self, key: _Variable, dependence: Matrix, covariance: Matrix) -> None:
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

    def _shrink(self, key: _Variable) -> None:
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
        for key, error in self._errors.items():
            mean = Vector(error.mean + delta[self._blocks[key]])
            self._errors[key] = _Fading(mean, error.spread)
        self._covariance = Covariance.symmetrize(covariance)
