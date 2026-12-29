"""
Alignment
=========
Where an estimate is laid over the ground truth before it is scored.

SLAM measures everything relative to something else, so a whole map can be turned
or shifted without contradicting a single reading. A heading error made before the
map exists does just that. It is one error, but it shows in every pose after it.
"""
# src/slamkit/evaluation/alignment.py

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, final

import numpy as np

from slamkit.core.arrays import Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.pose import Pose

__all__ = [
    "Alignment",
    "BestFit",
    "SharedStart",
]


class Alignment(ABC):
    """Finds the transform that lays an estimate over the ground truth."""

    @abstractmethod
    def transform[S: Space](
        self,
        estimated: Sequence[Pose[S, WorldFrame, BodyFrame]],
        true: Sequence[Pose[S, WorldFrame, BodyFrame]],
    ) -> Pose[S, WorldFrame, WorldFrame]:
        """What to apply to the estimate. Both trajectories have the same length."""


@final
class SharedStart(Alignment):
    """Leaves the estimate where it is, for estimators that are given the true
    first pose. A heading error made early then counts at every pose after it."""

    def transform[S: Space](
        self,
        estimated: Sequence[Pose[S, WorldFrame, BodyFrame]],
        true: Sequence[Pose[S, WorldFrame, BodyFrame]],
    ) -> Pose[S, WorldFrame, WorldFrame]:
        return true[0].geometry.identity()


@final
class BestFit(Alignment):
    """The rigid transform that brings the positions closest, in least squares.

    It scores the shape of the trajectory and the map, not where they lie. That is
    the usual way to report the absolute trajectory error. It uses the ground truth,
    so the error is never larger than without it.
    """

    MAX_ITERATIONS: ClassVar[int] = 50

    def transform[S: Space](
        self,
        estimated: Sequence[Pose[S, WorldFrame, BodyFrame]],
        true: Sequence[Pose[S, WorldFrame, BodyFrame]],
    ) -> Pose[S, WorldFrame, WorldFrame]:
        points = [pose.position for pose in estimated]
        targets = [pose.translation for pose in true]
        transform = true[0] @ estimated[0].inverse()
        for _ in range(self.MAX_ITERATIONS):
            moved = [transform.transform_with_jacobians(point) for point in points]
            jacobian = np.concatenate([m.wrt_transform for m in moved])
            residual = np.concatenate(
                [
                    m.point.to_vector() - target
                    for m, target in zip(moved, targets, strict=True)
                ]
            )
            # Positions on a line leave a rotation free: take the smallest step.
            step = np.linalg.lstsq(
                jacobian.T @ jacobian, -(jacobian.T @ residual), rcond=1e-12
            )[0]
            transform = transform.oplus(Vector(step))
            if float(np.max(np.abs(step))) < 1e-10:
                break
        return transform
