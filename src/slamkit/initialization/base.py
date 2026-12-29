"""
Landmark initialisation
=======================
Turning sightings of a not-yet-mapped landmark into a position estimate.

When to insert a new landmark, and where, is its own concern -- separate from
sensing (what a reading means), association (which landmark it is of) and
estimation (how the belief absorbs it):

* a range-bearing reading fixes the landmark immediately (*undelayed*);
* a bearing-only reading only fixes a ray, so the landmark must wait for
  enough parallax across several viewpoints, then be triangulated (*delayed*).

A ``LandmarkInitializer`` sees every sighting of one pending landmark so far
and either produces a ``LandmarkPlacement`` or asks to wait (``None``).
The estimator-side buffering of sightings lives once, in ``MapHypothesis``.

A placement takes the poses as given and says how the landmark depends on each
of them. How uncertain the poses are, and how their errors are related, is the
estimator's business: only it knows.
"""
# src/slamkit/initialization/base.py

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.sensing.observation import Observation

__all__ = [
    "LandmarkInitializer",
    "LandmarkPlacement",
    "PoseConstraint",
    "Sighting",
]


@dataclass(frozen=True, slots=True)
class Sighting[S: Space, A]:
    """An observation of a pending landmark, with the pose it was made from and an
    ``anchor``: whatever the recording estimator needs to refer back to that
    moment later (a factor graph's pose key, a Kalman filter's pose stamp;
    ``None`` for a particle, whose past poses are facts)."""

    pose: Pose[S, WorldFrame, BodyFrame]
    observation: Observation[S]
    anchor: A


@dataclass(frozen=True, slots=True)
class PoseConstraint:
    """What the sightings of a landmark say about the poses they were made from,
    wherever the landmark is: several rays only meet in one point if the poses fit
    together. To first order, for pose errors ``δxᵢ``::

        innovation = Σᵢ wrt_poses[i] δxᵢ + noise
    """

    innovation: Vector
    wrt_poses: tuple[Matrix, ...]
    """One Jacobian per sighting, in the order of the sightings."""
    noise_covariance: Matrix


@dataclass(frozen=True, slots=True)
class LandmarkPlacement[S: Space]:
    """Where the sightings put a landmark, and how that depends on their poses::

        position ⊕ (Σᵢ wrt_poses[i] δxᵢ + noise)

    is the true landmark if the true poses are ``xᵢ ⊕ δxᵢ``.
    """

    position: Point[S, WorldFrame]
    wrt_poses: tuple[Matrix, ...]
    """``∂l/∂xᵢ``: one Jacobian per sighting, in the order of the sightings."""
    measurement_covariance: Matrix
    """The covariance ``l`` would have if all the poses were known exactly."""
    constraint: PoseConstraint | None = None
    """What the sightings say beyond that, if there are more of them than it takes
    to place the landmark. Its noise is independent of the landmark's. An
    estimator that ignores it stays consistent, but gives information away."""


class LandmarkInitializer(ABC):
    """Decides when, and where, a new landmark enters the map."""

    @abstractmethod
    def initialize[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> LandmarkPlacement[S] | None:
        """A position for the landmark seen in ``sightings`` (oldest first; the
        last is the newest and the current pose), or ``None`` to keep waiting."""
