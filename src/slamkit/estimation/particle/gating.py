"""
Particle gating
===============
How uncertain a particle takes its pose to be while it associates.

Within one particle the trajectory is a fact, and only the last motion can be
uncertain. That is right for as long as some particle is close to the truth. When
a long loop closes, often none is: each has drifted from its own early map by more
than its gates allow, and takes the landmarks it comes back to for new ones. It
then also escapes the low weight that a poor match would have given it.
"""
# src/slamkit/estimation/particle/gating.py

from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence

import numpy as np

from slamkit.association.base import Association, AssociationContext, DataAssociator
from slamkit.core.arrays import Matrix, Vector
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.particle.particle import Particle
from slamkit.sensing.observation import MeasurementLinearization, Observation

__all__ = [
    "OwnUncertainty",
    "ParticleGating",
    "SharedDrift",
]


class ParticleGating(ABC):
    """Prepares the associator for one update of the whole particle set."""

    @abstractmethod
    def associator[S: Space](
        self,
        associator: DataAssociator,
        particles: Sequence[Particle[S]],
        weights: Vector,
    ) -> DataAssociator:
        """What every particle should associate with in this update."""


class OwnUncertainty(ParticleGating):
    """Each particle trusts its own trajectory. The textbook choice, and exact in
    the limit of infinitely many particles."""

    def associator[S: Space](
        self,
        associator: DataAssociator,
        particles: Sequence[Particle[S]],
        weights: Vector,
    ) -> DataAssociator:
        return associator


class SharedDrift(ParticleGating):
    """Adds the spread of the particles to each particle's pose uncertainty.

    The particles are draws from the same distribution as the true trajectory, so
    how far they are apart says how far any of them may be off. Only association
    sees this. Weights and map updates stay as they are, so a particle that is
    far off now has to live with its poor matches.

    A heuristic: wider gates also admit wrong matches, and the spread says too
    little once all particles descend from one ancestor.
    """

    def associator[S: Space](
        self,
        associator: DataAssociator,
        particles: Sequence[Particle[S]],
        weights: Vector,
    ) -> DataAssociator:
        reference = particles[0].pose
        offsets = np.array([particle.pose.ominus(reference) for particle in particles])
        centred = offsets - weights @ offsets
        spread = (centred * weights[:, None]).T @ centred
        return _WideningAssociator(associator, Matrix(spread))


class _WideningAssociator(DataAssociator):
    """Associates as if the pose were more uncertain than the context says."""

    def __init__(self, associator: DataAssociator, extra: Matrix) -> None:
        self._associator = associator
        self._extra = extra

    def associate[S: Space](
        self, observations: Sequence[Observation[S]], context: AssociationContext[S]
    ) -> list[Association]:
        return self._associator.associate(
            observations, _WidenedContext(context, self._extra)
        )


class _WidenedContext[S: Space](AssociationContext[S]):
    def __init__(self, context: AssociationContext[S], extra: Matrix) -> None:
        self._context = context
        self._extra = extra

    def landmark_ids(self) -> Collection[LandmarkId]:
        return self._context.landmark_ids()

    def linearize(
        self, observation: Observation[S], landmark_id: LandmarkId
    ) -> MeasurementLinearization:
        return self._context.linearize(observation, landmark_id)

    def covariance(self, landmark_ids: Sequence[LandmarkId]) -> Matrix:
        joint = self._context.covariance(landmark_ids).copy()
        dof = self._extra.shape[0]
        joint[:dof, :dof] += self._extra
        return Matrix(joint)
