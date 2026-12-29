"""
Pose proposals
==============
The one thing that separates FastSLAM 1.0 from FastSLAM 2.0.

Each particle's new pose is drawn from a *proposal* distribution and then
weighted to correct for the proposal not being the true posterior:

* ``MotionProposal``      (FastSLAM 1.0): sample from the motion model alone,
  then weight by how well the observations fit. Simple, but when the sensor
  is much more accurate than odometry nearly all samples land where the
  observations say the robot is not, and the particle set collapses.
* ``LateMotionProposal``  : the same filter, but observations are associated
  *before* the pose is sampled, so that the gates include the motion noise.
* ``ObservationProposal`` (FastSLAM 2.0): first fold the observations of
  already-mapped landmarks into the motion prior (a small per-particle EKF on
  the pose), then sample. Samples land where the observations agree, so far
  fewer particles are needed.
"""
# src/slamkit/estimation/particle/proposal.py

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from slamkit.association.base import (
    DataAssociator,
    Matched,
    NewLandmark,
    Pairing,
)
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.particle.particle import Particle
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.sensing.observation import Observation

__all__ = [
    "LateMotionProposal",
    "MotionProposal",
    "ObservationProposal",
    "PoseProposal",
]


class PoseProposal(ABC):
    """How a particle's pose is predicted, then conditioned and weighted."""

    @abstractmethod
    def predict[S: Space, C: Control](
        self,
        particle: Particle[S],
        motion_model: MotionModel[S, C],
        control: C,
        rng: np.random.Generator,
    ) -> None: ...

    @abstractmethod
    def update[S: Space](
        self,
        particle: Particle[S],
        observations: Sequence[Observation[S]],
        associator: DataAssociator,
        rng: np.random.Generator,
    ) -> None:
        """Leave the particle with a known pose, an updated map and its weight."""


class MotionProposal(PoseProposal):
    """FastSLAM 1.0: sample from the motion model, weight by the observations."""

    def predict[S: Space, C: Control](
        self,
        particle: Particle[S],
        motion_model: MotionModel[S, C],
        control: C,
        rng: np.random.Generator,
    ) -> None:
        particle.move_to(motion_model.sample(particle.pose, control, rng))

    def update[S: Space](
        self,
        particle: Particle[S],
        observations: Sequence[Observation[S]],
        associator: DataAssociator,
        rng: np.random.Generator,
    ) -> None:
        particle.assimilate(observations, associator)


class _LateProposal(PoseProposal):
    """Associate against the pose *prior*, and only then sample the pose.

    How far a reading may lie from a landmark depends on how uncertain the pose
    is. A sampled pose looks certain, so associating at it leaves the motion
    noise out of the gates, and readings of mapped landmarks fall outside.
    """

    def predict[S: Space, C: Control](
        self,
        particle: Particle[S],
        motion_model: MotionModel[S, C],
        control: C,
        rng: np.random.Generator,
    ) -> None:
        particle.predict_pose(motion_model.linearize(particle.pose, control))

    def update[S: Space](
        self,
        particle: Particle[S],
        observations: Sequence[Observation[S]],
        associator: DataAssociator,
        rng: np.random.Generator,
    ) -> None:
        associations = associator.associate(observations, particle)
        mapped = set(particle.landmark_ids())
        matches = [
            Pairing(observation, association.landmark_id)
            for observation, association in zip(observations, associations, strict=True)
            if isinstance(association, Matched) and association.landmark_id in mapped
        ]
        self._sample(particle, matches, rng)
        for observation, association in zip(observations, associations, strict=True):
            match association:
                case Matched(landmark_id) if landmark_id in particle.landmark_ids():
                    self._refine(particle, observation, landmark_id)
                case Matched(landmark_id) | NewLandmark(landmark_id):
                    particle.introduce(observation, landmark_id)
                case _:
                    pass
        particle.record(observations, associations)

    @abstractmethod
    def _sample[S: Space](
        self,
        particle: Particle[S],
        matches: Sequence[Pairing[S]],
        rng: np.random.Generator,
    ) -> None:
        """Turn the pose prior into a known pose."""

    @abstractmethod
    def _refine[S: Space](
        self,
        particle: Particle[S],
        observation: Observation[S],
        landmark_id: LandmarkId,
    ) -> None:
        """Fold a reading of a mapped landmark into the map, at the known pose."""


class LateMotionProposal(_LateProposal):
    """FastSLAM 1.0 for unknown correspondence: the samples and weights of
    ``MotionProposal``, but gates that allow for the motion noise."""

    def _sample[S: Space](
        self,
        particle: Particle[S],
        matches: Sequence[Pairing[S]],
        rng: np.random.Generator,
    ) -> None:
        particle.sample_pose(rng)

    def _refine[S: Space](
        self,
        particle: Particle[S],
        observation: Observation[S],
        landmark_id: LandmarkId,
    ) -> None:
        particle.update_landmark(observation, landmark_id)


class ObservationProposal(_LateProposal):
    """FastSLAM 2.0: sample from the motion prior *conditioned on* the
    observations of mapped landmarks."""

    def _sample[S: Space](
        self,
        particle: Particle[S],
        matches: Sequence[Pairing[S]],
        rng: np.random.Generator,
    ) -> None:
        for match in matches:
            particle.condition_pose(match.observation, match.landmark_id)
        particle.sample_pose(rng)

    def _refine[S: Space](
        self,
        particle: Particle[S],
        observation: Observation[S],
        landmark_id: LandmarkId,
    ) -> None:
        particle.correct_landmark(observation, landmark_id)
