"""
Nearest-neighbour association
=============================
"""
# src/slamkit/association/nearest_neighbor.py

import math
from collections.abc import Sequence
from dataclasses import dataclass

from slamkit.association.base import (
    Association,
    AssociationContext,
    Matched,
    Unassociated,
)
from slamkit.association.gating import GatingAssociator
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.sensing.observation import Observation

__all__ = [
    "NearestNeighbor",
]


@dataclass(frozen=True, slots=True, order=True)
class _Candidate:
    distance: float
    observation_index: int
    landmark_id: LandmarkId


class NearestNeighbor(GatingAssociator):
    """Greedy, mutually-exclusive Mahalanobis nearest-neighbour association.

    Pairs inside the ``confidence`` gate are matched from the closest onwards,
    each landmark used at most once per batch. Observation tags are ignored.
    """

    def associate[S: Space](
        self, observations: Sequence[Observation[S]], context: AssociationContext[S]
    ) -> list[Association]:
        nearest = [math.inf] * len(observations)
        candidates: list[_Candidate] = []
        for index, observation in enumerate(observations):
            for landmark_id in context.landmark_ids():
                innovation = context.innovation(observation, landmark_id)
                distance = innovation.mahalanobis_squared()
                nearest[index] = min(nearest[index], distance)
                if distance <= self._gate(innovation.dim):
                    candidates.append(_Candidate(distance, index, landmark_id))

        assigned: dict[int, LandmarkId] = {}
        used: set[LandmarkId] = set()
        for candidate in sorted(candidates):
            if (
                candidate.observation_index not in assigned
                and candidate.landmark_id not in used
            ):
                assigned[candidate.observation_index] = candidate.landmark_id
                used.add(candidate.landmark_id)

        associations: list[Association] = []
        for index, observation in enumerate(observations):
            dim = observation.noise_covariance.shape[0]
            if index in assigned:
                associations.append(Matched(assigned[index]))
            elif nearest[index] > self._new_landmark_gate(dim):
                associations.append(self._new_landmark(context))
            else:
                associations.append(
                    Unassociated(f"ambiguous (nearest d²={nearest[index]:.2f})")
                )
        return associations
