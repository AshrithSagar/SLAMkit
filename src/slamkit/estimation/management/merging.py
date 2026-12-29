"""
Merging
=======
"""
# src/slamkit/estimation/management/merging.py

from collections.abc import Sequence

import numpy as np

from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import MapHypothesis
from slamkit.estimation.management.base import MapManager
from slamkit.probability.chi_square import ChiSquare
from slamkit.sensing.observation import Observation

__all__ = [
    "MahalanobisMerging",
]


class MahalanobisMerging(MapManager):
    """Merges landmarks that cannot be told apart, given how well the difference
    between their positions is known.

    Two estimates of one point pass the test with probability ``confidence``. So
    does any pair whose relative position is still vague, which is why landmarks
    that one sensor has seen side by side are never merged, however close.
    """

    def __init__(self, confidence: float = 0.95) -> None:
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must lie in (0, 1)")
        self._confidence = confidence

    def manage[S: Space, A](
        self, hypothesis: MapHypothesis[S, A], observations: Sequence[Observation[S]]
    ) -> None:
        # Every merge moves the others, so look again after each one.
        while (pair := self._closest_pair(hypothesis)) is not None:
            hypothesis.merge(*pair)

    def _closest_pair[S: Space, A](
        self, hypothesis: MapHypothesis[S, A]
    ) -> tuple[LandmarkId, LandmarkId] | None:
        """The most similar mergeable pair, the better established one first."""
        ids = list(hypothesis.landmark_ids())
        if len(ids) < 2:
            return None
        squared = hypothesis.squared_separations(ids)
        gate = ChiSquare.quantile(self._confidence, hypothesis.landmark(ids[0]).DOF)
        rows, columns = np.nonzero(np.triu(squared <= gate))
        for k in np.argsort(squared[rows, columns]):
            first, second = ids[int(rows[k])], ids[int(columns[k])]
            if second in hypothesis.track(first).rivals:
                continue
            if self._standing(hypothesis, second) > self._standing(hypothesis, first):
                return second, first
            return first, second
        return None

    @staticmethod
    def _standing[S: Space, A](
        hypothesis: MapHypothesis[S, A], landmark_id: LandmarkId
    ) -> tuple[bool, int, int]:
        track = hypothesis.track(landmark_id)
        return track.confirmed, track.sightings, -landmark_id
