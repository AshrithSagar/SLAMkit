"""
Landmark beliefs
================
Gaussians over single landmarks, and maps made of them.
"""
# src/slamkit/estimation/belief.py

from collections.abc import Mapping
from dataclasses import dataclass

from slamkit.core.arrays import Matrix
from slamkit.core.frames import WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point

__all__ = [
    "LandmarkBelief",
    "PriorMap",
]


@dataclass(frozen=True, slots=True)
class LandmarkBelief[S: Space]:
    """A Gaussian over one landmark's position, independent of everything else (in
    a particle: independent given the particle's trajectory)."""

    mean: Point[S, WorldFrame]
    covariance: Matrix


@dataclass(frozen=True, slots=True)
class PriorMap[S: Space]:
    """Landmarks that are known before the robot moves: surveyed markers, or the
    result of an earlier run. Any estimator can start from one.

    Their errors are taken to be independent. Covariances must be positive
    definite, so give a landmark known exactly a very small one.
    """

    landmarks: Mapping[LandmarkId, LandmarkBelief[S]]

    @staticmethod
    def surveyed[T: Space](
        landmarks: Mapping[LandmarkId, Point[T, WorldFrame]], covariance: Matrix
    ) -> PriorMap[T]:
        """Every landmark known equally well."""
        return PriorMap(
            {
                landmark_id: LandmarkBelief(position, covariance)
                for landmark_id, position in landmarks.items()
            }
        )
