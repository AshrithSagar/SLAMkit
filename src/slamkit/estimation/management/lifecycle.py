"""
Life cycle
==========
A new landmark is provisional: a claim made by one reading. It is confirmed once
it has been seen often enough, and pruned if the evidence speaks against it.
"""
# src/slamkit/estimation/management/lifecycle.py

from collections.abc import Sequence

from slamkit.core.arrays import Vector
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import MapHypothesis
from slamkit.estimation.management.base import MapManager
from slamkit.probability.unscented import UnscentedTransform
from slamkit.sensing.observation import Observation

__all__ = [
    "Confirmation",
    "SparsePruning",
    "UnseenPruning",
]


class Confirmation(MapManager):
    """Confirms a landmark once it has been seen in ``min_sightings`` updates.

    ``SlamEstimate.confirmed()`` is then the map without the provisional rest.
    """

    def __init__(self, min_sightings: int = 3) -> None:
        if min_sightings < 1:
            raise ValueError("min_sightings must be at least 1")
        self._min_sightings = min_sightings

    @property
    def starts_provisional(self) -> bool:
        return True

    def manage[S: Space, A](
        self, hypothesis: MapHypothesis[S, A], observations: Sequence[Observation[S]]
    ) -> None:
        for landmark_id in hypothesis.provisional_landmarks:
            if hypothesis.track(landmark_id).sightings >= self._min_sightings:
                hypothesis.confirm(landmark_id)


class SparsePruning(MapManager):
    """Removes provisional landmarks that are still provisional ``within`` updates
    after they were added. Needs no idea of what the sensors can see, but also
    drops true landmarks that the robot only glimpsed."""

    def __init__(self, within: int = 10) -> None:
        if within < 1:
            raise ValueError("within must be at least 1")
        self._within = within

    @property
    def starts_provisional(self) -> bool:
        return True

    def manage[S: Space, A](
        self, hypothesis: MapHypothesis[S, A], observations: Sequence[Observation[S]]
    ) -> None:
        for landmark_id in hypothesis.provisional_landmarks:
            age = hypothesis.updates - hypothesis.track(landmark_id).added
            if age >= self._within:
                hypothesis.remove(landmark_id)


class UnseenPruning(MapManager):
    """Removes landmarks that keep being missed where they should be seen.

    A provisional landmark goes after ``patience`` misses in a row. A confirmed one
    goes after ``confirmed_patience``, or never if that is ``None``. A confirmed
    landmark that is missed again and again has usually been replaced: the map has
    drifted away from it, and a duplicate now gets its readings.

    A miss counts only if a sensor that delivered something in this update had the
    landmark in view, and not just at the estimate but at every sigma point of the
    joint uncertainty of pose and landmark. So a landmark near the edge of the
    field of view is not held to anything. A sensor that saw nothing at all is
    indistinguishable from one that did not run, and proves nothing.
    """

    def __init__(
        self,
        patience: int = 3,
        confirmed_patience: int | None = None,
        transform: UnscentedTransform | None = None,
    ) -> None:
        if patience < 1 or (confirmed_patience is not None and confirmed_patience < 1):
            raise ValueError("patience must be at least 1")
        self._patience = patience
        self._confirmed_patience = confirmed_patience
        self._transform = transform if transform is not None else UnscentedTransform()

    @property
    def starts_provisional(self) -> bool:
        return True

    def manage[S: Space, A](
        self, hypothesis: MapHypothesis[S, A], observations: Sequence[Observation[S]]
    ) -> None:
        witnesses = {o.sensor_name: o for o in observations}.values()
        for landmark_id in list(hypothesis.landmark_ids()):
            track = hypothesis.track(landmark_id)
            patience = self._confirmed_patience if track.confirmed else self._patience
            if patience is None or track.last_seen == hypothesis.updates:
                continue
            if any(self._expected(hypothesis, landmark_id, w) for w in witnesses):
                hypothesis.miss(landmark_id)
                if hypothesis.track(landmark_id).misses >= patience:
                    hypothesis.remove(landmark_id)

    def _expected[S: Space, A](
        self,
        hypothesis: MapHypothesis[S, A],
        landmark_id: LandmarkId,
        witness: Observation[S],
    ) -> bool:
        """Whether the sensor behind ``witness`` surely had the landmark in view."""
        pose, landmark = hypothesis.current_pose, hypothesis.landmark(landmark_id)
        if not witness.covers(pose, landmark):
            return False
        points = self._transform.sigma_points(hypothesis.covariance([landmark_id]))
        return all(
            witness.covers(
                pose.oplus(Vector(offset[: pose.DOF])),
                landmark.oplus(Vector(offset[pose.DOF :])),
            )
            for offset in points.offsets
        )
