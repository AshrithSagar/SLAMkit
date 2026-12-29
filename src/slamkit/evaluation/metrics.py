"""
Metrics
=======
Accuracy of a run against ground truth.
"""
# src/slamkit/evaluation/metrics.py

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from slamkit.core.arrays import Matrix
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.evaluation.alignment import Alignment, SharedStart
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.pipeline.dataset import GroundTruth
from slamkit.pipeline.runner import RunResult
from slamkit.probability.covariance import Covariance
from slamkit.probability.gaussian import Innovation

__all__ = [
    "EvaluationReport",
    "Evaluator",
]


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    position_rmse: float
    """Absolute trajectory error (translation RMSE), in metres."""
    heading_rmse: float
    """Orientation RMSE, in radians: heading in the plane, geodesic angle in space."""
    final_position_error: float
    landmark_rmse: float
    """RMSE over matched landmarks (``nan`` if none were matched)."""
    landmarks_matched: int
    landmarks_estimated: int
    """Landmarks the estimator vouches for: all of them, or only the confirmed ones
    if it tells the two apart."""
    landmarks_provisional: int
    landmarks_true: int
    pose_nees: float
    """Normalised estimation error squared of the final pose, ``eᵀ P⁻¹ e``. For a
    consistent estimator it averages to the pose's degrees of freedom over many
    runs; far above that, the estimator is over-confident. ``nan`` if the final
    estimate carries no covariance, or a singular one."""

    def __str__(self) -> str:
        return (
            f"ATE {self.position_rmse:6.3f} m | heading {math.degrees(self.heading_rmse):5.2f}° | "
            f"final {self.final_position_error:6.3f} m | map RMSE {self.landmark_rmse:6.3f} m "
            f"({self.landmarks_matched}/{self.landmarks_true} matched, {self.landmarks_estimated} estimated) | "
            f"NEES {self.pose_nees:6.1f}"
        )


class Evaluator:
    """Compares a ``RunResult`` with ``GroundTruth``.

    Every estimator here is anchored at the true initial pose, so by default the
    estimate is scored where it is. ``alignment`` can lay it over the truth first,
    trajectory and landmarks with the same transform. The NEES is not aligned: the
    covariance is that of the anchored pose.

    Landmarks are matched by id
    when ids are meaningful (known correspondence); otherwise pass
    ``match_radius`` to match each estimate to its nearest unclaimed true
    landmark within that distance. Only confirmed landmarks are scored; without a
    map manager that makes the distinction, that is all of them.
    """

    def __init__(
        self, match_radius: float | None = None, alignment: Alignment | None = None
    ) -> None:
        self._match_radius = match_radius
        self._alignment = alignment if alignment is not None else SharedStart()

    def evaluate[S: Space](
        self, result: RunResult[S], truth: GroundTruth[S]
    ) -> EvaluationReport:
        if len(result.trajectory) != len(truth.trajectory):
            raise ValueError(
                f"trajectory lengths differ: {len(result.trajectory)} vs "
                f"{len(truth.trajectory)}"
            )
        transform = self._alignment.transform(result.trajectory, truth.trajectory)
        position_errors, heading_errors = self._trajectory_errors(
            [transform @ pose for pose in result.trajectory], truth.trajectory
        )
        final = result.final.confirmed()
        landmarks = {
            landmark_id: transform.transform(point)
            for landmark_id, point in final.landmarks.items()
        }
        pairs = self._match_landmarks(landmarks, truth.landmarks)
        landmark_errors = [estimated.distance_to(true) for estimated, true in pairs]
        return EvaluationReport(
            position_rmse=self._rms(position_errors),
            heading_rmse=self._rms(heading_errors),
            final_position_error=position_errors[-1],
            landmark_rmse=self._rms(landmark_errors),
            landmarks_matched=len(pairs),
            landmarks_estimated=len(final.landmarks),
            landmarks_provisional=len(result.final.provisional),
            landmarks_true=len(truth.landmarks),
            pose_nees=self.pose_nees(
                final.pose, final.pose_covariance, truth.trajectory[-1]
            ),
        )

    @staticmethod
    def pose_nees[S: Space](
        estimated: Pose[S, WorldFrame, BodyFrame],
        covariance: Matrix | None,
        true: Pose[S, WorldFrame, BodyFrame],
    ) -> float:
        """The squared pose error in units of ``covariance``, or ``nan`` without a
        covariance to measure by. See ``EvaluationReport.pose_nees``."""
        if covariance is None or np.linalg.matrix_rank(covariance) < true.DOF:
            return math.nan
        # Some estimators form it as a product, which round-off leaves asymmetric.
        return Innovation(
            true.ominus(estimated), Covariance.symmetrize(covariance)
        ).mahalanobis_squared()

    @staticmethod
    def _trajectory_errors[S: Space](
        estimated: Sequence[Pose[S, WorldFrame, BodyFrame]],
        true: Sequence[Pose[S, WorldFrame, BodyFrame]],
    ) -> tuple[list[float], list[float]]:
        pairs = list(zip(estimated, true, strict=True))
        positions = [e.position.distance_to(t.position) for e, t in pairs]
        return positions, [e.angle_to(t) for e, t in pairs]

    def _match_landmarks[S: Space](
        self,
        estimated: Mapping[LandmarkId, Point[S, WorldFrame]],
        true: Mapping[LandmarkId, Point[S, WorldFrame]],
    ) -> list[tuple[Point[S, WorldFrame], Point[S, WorldFrame]]]:
        if self._match_radius is None:
            return [
                (point, true[lid]) for lid, point in estimated.items() if lid in true
            ]
        unclaimed = dict(true)
        pairs: list[tuple[Point[S, WorldFrame], Point[S, WorldFrame]]] = []
        for point in estimated.values():
            if not unclaimed:
                break
            lid, nearest = min(
                unclaimed.items(), key=lambda item: point.distance_to(item[1])
            )
            if point.distance_to(nearest) <= self._match_radius:
                pairs.append((point, nearest))
                del unclaimed[lid]
        return pairs

    @staticmethod
    def _rms(values: Sequence[float]) -> float:
        return float(np.sqrt(np.mean(np.square(values)))) if values else math.nan
