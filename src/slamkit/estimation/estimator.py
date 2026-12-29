"""
Estimators
==========
The SLAM estimator interface, and the map-hypothesis abstraction shared by
every backend.

What *differs* between EKF-SLAM, FastSLAM and GraphSLAM is only how the belief
over ``(trajectory, map)`` is represented and updated. Motion models, sensors,
observations and data association are shared, unchanged, by all of them; an
estimator is configured by composing those parts.
"""
# src/slamkit/estimation/estimator.py

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from slamkit.association.base import (
    Association,
    AssociationContext,
    DataAssociator,
    Matched,
    NewLandmark,
    Unassociated,
)
from slamkit.core.arrays import Matrix
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.belief import LandmarkBelief, PriorMap
from slamkit.estimation.tracks import LandmarkTrack, LandmarkTracks
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.initialization.base import (
    LandmarkInitializer,
    LandmarkPlacement,
    Sighting,
)
from slamkit.initialization.fallback import FallbackInitializer
from slamkit.motion.controls import Control
from slamkit.sensing.observation import Observation

__all__ = [
    "MapHypothesis",
    "SlamEstimate",
    "SlamEstimator",
    "SmoothingSlamEstimator",
]


@dataclass(frozen=True, slots=True)
class SlamEstimate[S: Space]:
    """A point estimate of the current pose and the map."""

    pose: Pose[S, WorldFrame, BodyFrame]
    landmarks: Mapping[LandmarkId, Point[S, WorldFrame]] = field(
        default_factory=dict[LandmarkId, Point[S, WorldFrame]]
    )
    pose_covariance: Matrix | None = None
    provisional: frozenset[LandmarkId] = frozenset()
    """Those of ``landmarks`` that still have to prove themselves. Always empty
    unless the estimator's ``MapManager`` tells the two apart."""

    def confirmed(self) -> SlamEstimate[S]:
        """The same estimate with only its confirmed landmarks."""
        return replace(
            self,
            landmarks={
                lid: point
                for lid, point in self.landmarks.items()
                if lid not in self.provisional
            },
            provisional=frozenset(),
        )


class SlamEstimator[S: Space, C: Control](ABC):
    """Online SLAM: alternately predict with a control and update with observations."""

    @abstractmethod
    def predict(self, control: C) -> None:
        """Propagate the belief through the motion model."""

    @abstractmethod
    def update(self, observations: Sequence[Observation[S]]) -> None:
        """Condition the belief on a batch of simultaneous observations."""

    @abstractmethod
    def estimate(self) -> SlamEstimate[S]: ...

    def step(
        self, control: C, observations: Sequence[Observation[S]]
    ) -> SlamEstimate[S]:
        self.predict(control)
        self.update(observations)
        return self.estimate()


class SmoothingSlamEstimator[S: Space, C: Control](SlamEstimator[S, C]):
    """An estimator that keeps (and re-estimates) the whole trajectory, not just
    the latest pose -- full SLAM rather than online SLAM."""

    @abstractmethod
    def trajectory(self) -> Sequence[Pose[S, WorldFrame, BodyFrame]]:
        """Current estimate of every pose so far, starting with the initial one."""


class MapHypothesis[S: Space, A](AssociationContext[S]):
    """One self-consistent hypothesis about the map, into which associated
    observations are folded.

    An EKF holds one such hypothesis; a factor graph holds one; a particle
    filter holds one *per particle*. Each implements only how a matched or a
    new landmark changes it, and how two landmarks become one or one is
    dropped -- the association round-trip, the buffering of sightings of
    landmarks that cannot be initialised yet, and the sighting history that map
    managers judge landmarks by are shared.

    ``A`` is the *anchor* each sighting is stamped with (see ``anchor``).
    """

    def __init__(
        self,
        initializer: LandmarkInitializer | None = None,
        max_sightings: int = 20,
        provisional: bool = False,
    ) -> None:
        """With ``provisional``, new landmarks stay unconfirmed until ``confirm``."""
        self._initializer = (
            initializer if initializer is not None else FallbackInitializer.standard()
        )
        self._max_sightings = max_sightings
        self._pending: dict[LandmarkId, list[Sighting[S, A]]] = {}
        self._tracks = LandmarkTracks(provisional)

    @property
    @abstractmethod
    def current_pose(self) -> Pose[S, WorldFrame, BodyFrame]:
        """The pose estimate observations are currently made from."""

    @property
    @abstractmethod
    def anchor(self) -> A:
        """What this hypothesis needs to remember about *now*, to use a sighting
        made now once its landmark is finally initialised."""

    @property
    def pending_landmarks(self) -> Collection[LandmarkId]:
        """Landmarks seen but not yet initialised (e.g. awaiting parallax)."""
        return self._pending.keys()

    @abstractmethod
    def update_landmark(
        self, observation: Observation[S], landmark_id: LandmarkId
    ) -> None:
        """Fold in ``observation`` as a re-observation of a mapped landmark."""

    @abstractmethod
    def add_landmark(
        self,
        landmark_id: LandmarkId,
        placement: LandmarkPlacement[S],
        sightings: Sequence[Sighting[S, A]],
    ) -> None:
        """Extend the map with a landmark placed by these sightings (oldest first;
        the last was made from the current pose)."""

    def introduce(self, observation: Observation[S], landmark_id: LandmarkId) -> bool:
        """Record a sighting of an unmapped landmark, and add it to the map as
        soon as the initialiser can place it. Returns whether it was added."""
        sightings = self._pending.setdefault(landmark_id, [])
        sightings.append(Sighting(self.current_pose, observation, self.anchor))
        del sightings[: -self._max_sightings]
        recalled = [self._recall(sighting) for sighting in sightings]
        placement = self._initializer.initialize(recalled)
        if placement is None:
            return False
        del self._pending[landmark_id]
        self.add_landmark(landmark_id, placement, recalled)
        self._tracks.start(landmark_id)
        return True

    def assimilate(
        self, observations: Sequence[Observation[S]], associator: DataAssociator
    ) -> list[Association]:
        """Associate a batch against this hypothesis, then apply it in order."""
        associations = associator.associate(observations, self)
        for observation, association in zip(observations, associations, strict=True):
            match association:
                case Matched(landmark_id) if landmark_id in self.landmark_ids():
                    self.update_landmark(observation, landmark_id)
                case Matched(landmark_id) | NewLandmark(landmark_id):
                    # Matched, yet not mapped: this batch introduced it, and one
                    # reading was not enough to place it.
                    self.introduce(observation, landmark_id)
                case Unassociated():
                    pass
        self.record(observations, associations)
        return associations

    def record(
        self,
        observations: Sequence[Observation[S]],
        associations: Sequence[Association],
    ) -> None:
        """Note in the landmarks' tracks what an applied batch was of."""
        scans: dict[str, set[LandmarkId]] = {}
        mapped = set(self.landmark_ids())
        for observation, association in zip(observations, associations, strict=True):
            match association:
                case Matched(landmark_id) | NewLandmark(landmark_id):
                    if landmark_id in mapped:
                        scans.setdefault(observation.sensor_name, set()).add(
                            landmark_id
                        )
                case Unassociated():
                    pass
        self._tracks.advance(scans.values())

    def adopt(self, prior: PriorMap[S]) -> None:
        """Start with landmarks that are already known; they count as confirmed."""
        for landmark_id, belief in prior.landmarks.items():
            self.add_known_landmark(landmark_id, belief)
            self._tracks.start_known(landmark_id)

    @abstractmethod
    def add_known_landmark(
        self, landmark_id: LandmarkId, belief: LandmarkBelief[S]
    ) -> None:
        """Extend the map with a landmark that no sighting has led to."""

    # ── Map management ────────────────────────────────────────────────────────

    @abstractmethod
    def landmark(self, landmark_id: LandmarkId) -> Point[S, WorldFrame]:
        """Where a mapped landmark is believed to be."""

    @property
    def provisional_landmarks(self) -> frozenset[LandmarkId]:
        """The mapped landmarks that are not confirmed."""
        return self._tracks.provisional

    @property
    def updates(self) -> int:
        """How many batches have been folded in; the clock of ``track``."""
        return self._tracks.now

    def track(self, landmark_id: LandmarkId) -> LandmarkTrack:
        """The sighting history of a mapped landmark."""
        return self._tracks[landmark_id]

    def confirm(self, landmark_id: LandmarkId) -> None:
        """Stop treating a landmark as provisional."""
        self._tracks.confirm(landmark_id)

    def miss(self, landmark_id: LandmarkId) -> None:
        """Note that a landmark was not seen when it should have been."""
        self._tracks.miss(landmark_id)

    def squared_separations(self, landmark_ids: Sequence[LandmarkId]) -> Matrix:
        """How many standard deviations apart each pair is, squared: entry ``(i, j)``
        is ``dᵀ S⁻¹ d`` for ``d = lᵢ - lⱼ`` and ``S`` its covariance, correlation
        between the two included. A landmark is infinitely far from itself.

        For two sightings of one point it is χ²-distributed, with as many degrees
        of freedom as a point has. All pairs at once, because one pair at a time
        is too slow for a particle filter.
        """
        n = len(landmark_ids)
        squared = np.full((n, n), np.inf)
        if n < 2:
            return Matrix(squared)
        positions = np.array([self.landmark(lid).to_vector() for lid in landmark_ids])
        dof = positions.shape[1]
        joint = self.covariance(landmark_ids)[-n * dof :, -n * dof :]
        blocks = joint.reshape(n, dof, n, dof).transpose(0, 2, 1, 3)
        i, j = np.triu_indices(n, k=1)
        difference = positions[i] - positions[j]
        covariance = blocks[i, i] + blocks[j, j] - blocks[i, j] - blocks[j, i]
        squared[i, j] = squared[j, i] = np.einsum(
            "ka,kab,kb->k", difference, np.linalg.inv(covariance), difference
        )
        return Matrix(squared)

    def merge(self, kept: LandmarkId, absorbed: LandmarkId) -> None:
        """Declare two landmarks to be the same one, known as ``kept`` from now on."""
        if kept == absorbed:
            raise ValueError("a landmark cannot be merged with itself")
        self._unite(kept, absorbed)
        self._tracks.merge(kept, absorbed)

    def remove(self, landmark_id: LandmarkId) -> None:
        """Take a landmark out of the map."""
        self._drop(landmark_id)
        self._tracks.forget(landmark_id)

    @abstractmethod
    def _unite(self, kept: LandmarkId, absorbed: LandmarkId) -> None:
        """Condition the belief on both being at the same place, then drop ``absorbed``."""

    @abstractmethod
    def _drop(self, landmark_id: LandmarkId) -> None:
        """Remove a landmark from the belief, leaving the rest as it is."""

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _recall(self, sighting: Sighting[S, A]) -> Sighting[S, A]:
        """A pending sighting as seen from now. An estimator that goes on correcting
        its past poses puts the corrected one in."""
        return sighting

    def _pending_anchors(self) -> set[A]:
        """Every moment at which a landmark still pending was seen."""
        return {s.anchor for sightings in self._pending.values() for s in sightings}

    def _forget_sightings(self, anchors: Collection[A]) -> None:
        """Give up the pending sightings made at these moments."""
        kept = {
            lid: [s for s in sightings if s.anchor not in anchors]
            for lid, sightings in self._pending.items()
        }
        self._pending = {lid: sightings for lid, sightings in kept.items() if sightings}

    def _inherit(self, other: MapHypothesis[S, A]) -> None:
        """Copy ``other``'s pending sightings and tracks (for hypotheses that fork)."""
        self._pending = {lid: list(s) for lid, s in other._pending.items()}
        self._tracks = other._tracks.copy()
