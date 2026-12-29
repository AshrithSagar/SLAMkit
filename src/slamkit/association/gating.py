"""
Gating
======
What associators that decide by Mahalanobis distance have in common: how close is
close enough to be a landmark, how far is far enough to be a new one.
"""
# src/slamkit/association/gating.py

from slamkit.association.base import AssociationContext, DataAssociator, NewLandmark
from slamkit.core.ids import LandmarkIdAllocator
from slamkit.core.spaces import Space
from slamkit.probability.chi_square import ChiSquare

__all__ = [
    "GatingAssociator",
]


class GatingAssociator(DataAssociator):
    """Two χ² gates, and an allocator for the ids of new landmarks.

    Gates are given as probabilities, because the same squared distance means
    something else for a bearing than for a 3D point. Each is turned into a
    distance for the dimension of the measurement at hand:

    * a reading *of* a landmark falls inside the ``confidence`` gate with that
      probability;
    * a reading outside the ``new_landmark_confidence`` gate of every landmark
      starts a new one. In between it is too ambiguous to use, and is dropped.

    New ids come from ``allocator``; share one allocator wherever ids must stay
    unique. Ids that are already in the map are never handed out again, wherever
    they came from (a prior map, for instance).
    """

    def __init__(
        self,
        confidence: float = 0.99,
        new_landmark_confidence: float = 0.9999,
        allocator: LandmarkIdAllocator | None = None,
    ) -> None:
        if not 0.0 < confidence <= new_landmark_confidence < 1.0:
            raise ValueError("require 0 < confidence <= new_landmark_confidence < 1")
        self._confidence = confidence
        self._new_landmark_confidence = new_landmark_confidence
        self._allocator = allocator if allocator is not None else LandmarkIdAllocator()

    def _gate(self, dim: int) -> float:
        """The largest ``d²`` at which a ``dim``-dimensional reading may match."""
        return ChiSquare.quantile(self._confidence, dim)

    def _new_landmark_gate(self, dim: int) -> float:
        """The ``d²`` beyond which it is of something new."""
        return ChiSquare.quantile(self._new_landmark_confidence, dim)

    def _new_landmark[S: Space](self, context: AssociationContext[S]) -> NewLandmark:
        for landmark_id in context.landmark_ids():
            self._allocator.reserve(landmark_id)
        return NewLandmark(self._allocator.allocate())
