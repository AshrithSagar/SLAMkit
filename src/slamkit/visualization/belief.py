"""
Beliefs
=======
Snapshots of what an estimator believes, and how each kind of belief becomes a
scene.

An estimator changes in place, so a picture of an earlier moment needs a copy. A
``BeliefSource`` knows one kind of estimator and takes that copy. The ``Belief``
it returns is immutable and says which elements show it. A new backend adds a
source, and a belief if none of these fits. Nothing else has to know about it.
"""
# src/slamkit/visualization/belief.py

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import SlamEstimator
from slamkit.estimation.gaussian.gaussian_slam import GaussianSlam
from slamkit.estimation.graph.graph_slam import GraphSlam
from slamkit.estimation.graph.values import LandmarkKey, PoseKey
from slamkit.estimation.particle.fastslam import FastSlam
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.motion.controls import Control
from slamkit.probability.chi_square import ChiSquare
from slamkit.visualization.elements import (
    Cloud,
    Link,
    Links,
    Markers,
    Region,
    Robot,
    SceneElement,
)
from slamkit.visualization.role import Role

__all__ = [
    "Belief",
    "BeliefSource",
    "EstimateSource",
    "GaussianSource",
    "GraphBelief",
    "GraphSource",
    "ParticleBelief",
    "ParticleSource",
]


@dataclass(frozen=True, slots=True)
class Belief[S: Space]:
    """A pose and landmarks, each with its own covariance where that is known.

    This much any backend can tell. Subclasses add what is particular to theirs
    in ``structure``.
    """

    pose: Pose[S, WorldFrame, BodyFrame]
    landmarks: Mapping[LandmarkId, Point[S, WorldFrame]]
    pose_covariance: Matrix | None = None
    """In the right tangent space of ``pose``."""
    landmark_covariances: Mapping[LandmarkId, Matrix] = field(
        default_factory=dict[LandmarkId, Matrix]
    )

    def elements(self, confidence: float = 0.95) -> tuple[SceneElement[S], ...]:
        """The belief as a picture, from back to front."""
        return (
            *self.map_elements(confidence),
            *self.structure(),
            *self.pose_elements(confidence),
        )

    def structure(self) -> tuple[SceneElement[S], ...]:
        """What this kind of belief has beyond a pose and landmarks."""
        return ()

    def map_elements(self, confidence: float = 0.95) -> tuple[SceneElement[S], ...]:
        regions = [
            Region(Role.LANDMARK, self.landmarks[lid], covariance, confidence)
            for lid, covariance in self.landmark_covariances.items()
        ]
        return (*regions, self.map_markers())

    def map_markers(self) -> Markers[S]:
        """The landmarks alone, without their uncertainty."""
        names = tuple(
            f"landmark {lid}{self._spread_text(lid)}" for lid in self.landmarks
        )
        return Markers(Role.LANDMARK, tuple(self.landmarks.values()), names)

    def pose_elements(self, confidence: float = 0.95) -> tuple[SceneElement[S], ...]:
        robot = Robot(Role.ESTIMATE, self.pose)
        if self.pose_covariance is None:
            return (robot,)
        region = Region.of_position(
            Role.ESTIMATE, self.pose, self.pose_covariance, confidence
        )
        return (region, robot)

    # ── Uncertainty as a number ───────────────────────────────────────────────

    @property
    def position_deviation(self) -> float:
        """Standard deviation of the position, over all directions together, in
        metres. ``nan`` if the backend does not know."""
        if self.pose_covariance is None:
            return math.nan
        n = self.pose.position.DOF
        return math.sqrt(float(np.trace(self.pose_covariance[:n, :n])))

    @property
    def map_deviation(self) -> float:
        """The same for a landmark, as the root mean square over the map."""
        if not self.landmark_covariances:
            return math.nan
        variances = [float(np.trace(c)) for c in self.landmark_covariances.values()]
        return math.sqrt(sum(variances) / len(variances))

    def _spread_text(self, landmark_id: LandmarkId) -> str:
        covariance = self.landmark_covariances.get(landmark_id)
        if covariance is None:
            return ""
        return f", σ {math.sqrt(float(np.trace(covariance))):.2f} m"


@dataclass(frozen=True, slots=True)
class ParticleBelief[S: Space](Belief[S]):
    """Many weighted hypotheses, each with its own map.

    The inherited pose and map are those of the heaviest particle.
    """

    hypotheses: tuple[Pose[S, WorldFrame, BodyFrame], ...] = ()
    weights: Vector = field(default_factory=lambda: Vector(np.zeros(0)))
    hypothetical_landmarks: tuple[Point[S, WorldFrame], ...] = ()
    """Every landmark of every particle."""
    landmark_weights: Vector = field(default_factory=lambda: Vector(np.zeros(0)))
    """For each of those, the weight of the particle it belongs to."""

    def structure(self) -> tuple[SceneElement[S], ...]:
        """Where the particles place the robot and the landmarks: the wider a cloud,
        the less they agree."""
        positions = tuple(pose.position for pose in self.hypotheses)
        return (
            Cloud(Role.LANDMARK, self.hypothetical_landmarks, self.landmark_weights),
            Cloud(Role.HYPOTHESIS, positions, self.weights),
        )

    def map_elements(self, confidence: float = 0.95) -> tuple[SceneElement[S], ...]:
        """No regions: the cloud is the uncertainty, and it need not be an ellipse."""
        return (self.map_markers(),)

    def pose_elements(self, confidence: float = 0.95) -> tuple[SceneElement[S], ...]:
        return (Robot(Role.ESTIMATE, self.pose),)

    @property
    def effective_size(self) -> float:
        """How many equally weighted particles would be worth as much."""
        return float(np.sum(self.weights) ** 2 / np.sum(np.square(self.weights)))


@dataclass(frozen=True, slots=True)
class GraphBelief[S: Space](Belief[S]):
    """A whole trajectory and a map, held together by constraints."""

    trajectory: tuple[Pose[S, WorldFrame, BodyFrame], ...] = ()
    motion_constraints: tuple[Link[S], ...] = ()
    landmark_constraints: tuple[Link[S], ...] = ()
    strained_constraints: tuple[Link[S], ...] = ()
    """Those of either kind whose residual is too large to be noise."""
    error: float = 0.0
    """``½ Σ ‖r‖²`` over all constraints: how much the graph is strained."""

    def structure(self) -> tuple[SceneElement[S], ...]:
        return (
            Links(Role.LANDMARK_CONSTRAINT, self.landmark_constraints),
            Links(Role.STRAINED_CONSTRAINT, self.strained_constraints),
            Links(Role.MOTION_CONSTRAINT, self.motion_constraints),
        )


class BeliefSource[S: Space, C: Control](ABC):
    """An estimator, and how to take a snapshot of what it believes."""

    @property
    @abstractmethod
    def estimator(self) -> SlamEstimator[S, C]: ...

    @abstractmethod
    def snapshot(self) -> Belief[S]:
        """The belief as of now, independent of what the estimator does next."""


class EstimateSource[S: Space, C: Control](BeliefSource[S, C]):
    """Only what every ``SlamEstimator`` tells. Works for any backend."""

    def __init__(self, estimator: SlamEstimator[S, C]) -> None:
        self._estimator = estimator

    @property
    def estimator(self) -> SlamEstimator[S, C]:
        return self._estimator

    def snapshot(self) -> Belief[S]:
        estimate = self._estimator.estimate()
        return Belief(estimate.pose, dict(estimate.landmarks), estimate.pose_covariance)


class GaussianSource[S: Space, C: Control](BeliefSource[S, C]):
    """EKF- and UKF-SLAM: the marginals of the joint Gaussian."""

    def __init__(self, estimator: GaussianSlam[S, C]) -> None:
        self._estimator = estimator

    @property
    def estimator(self) -> GaussianSlam[S, C]:
        return self._estimator

    def snapshot(self) -> Belief[S]:
        state = self._estimator.state
        return Belief(
            state.pose,
            state.landmarks,
            Matrix(state.pose_covariance.copy()),
            {
                lid: Matrix(state.landmark_covariance(lid).copy())
                for lid in state.landmark_ids()
            },
        )


class ParticleSource[S: Space, C: Control](BeliefSource[S, C]):
    """FastSLAM: every particle's pose, weight and landmarks."""

    def __init__(self, estimator: FastSlam[S, C]) -> None:
        self._estimator = estimator

    @property
    def estimator(self) -> FastSlam[S, C]:
        return self._estimator

    def snapshot(self) -> ParticleBelief[S]:
        particles, weights = self._estimator.particles, self._estimator.weights()
        estimate = self._estimator.estimate()
        owned = [
            (belief.mean, float(weight))
            for particle, weight in zip(particles, weights, strict=True)
            for belief in particle.landmarks.values()
        ]
        return ParticleBelief(
            pose=estimate.pose,
            landmarks=dict(estimate.landmarks),
            pose_covariance=estimate.pose_covariance,
            landmark_covariances={
                lid: self._landmark_covariance(lid, mean)
                for lid, mean in estimate.landmarks.items()
            },
            hypotheses=tuple(particle.pose for particle in particles),
            weights=weights,
            hypothetical_landmarks=tuple(mean for mean, _ in owned),
            landmark_weights=Vector([weight for _, weight in owned]),
        )

    def _landmark_covariance(
        self, landmark_id: LandmarkId, center: Point[S, WorldFrame]
    ) -> Matrix:
        """The spread of one landmark around ``center`` over all particles that map it.

        A particle's own covariance takes its trajectory for granted, so on its own
        it is far too small. How much the particles disagree has to be added.
        """
        n = center.DOF
        total, spread = 0.0, np.zeros((n, n))
        weights = self._estimator.weights()
        for particle, weight in zip(self._estimator.particles, weights, strict=True):
            belief = particle.landmarks.get(landmark_id)
            if belief is None:
                continue
            offset = belief.mean.ominus(center)
            total += float(weight)
            spread += weight * (belief.covariance + np.outer(offset, offset))
        return Matrix(spread / total)


class GraphSource[S: Space, C: Control](BeliefSource[S, C]):
    """GraphSLAM: every pose, every landmark, and the factors between them.

    Covariances take inverting the whole system, so they have to be asked for. A
    snapshot has them only if the graph has been solved since it last changed, just
    as ``GraphSlam.estimate`` does.
    """

    _PLAUSIBLE: ClassVar[float] = 0.9973
    """How much of a normal distribution lies within three standard deviations."""

    def __init__(self, estimator: GraphSlam[S, C], covariances: bool = False) -> None:
        self._estimator = estimator
        self._covariances = covariances

    @property
    def estimator(self) -> GraphSlam[S, C]:
        return self._estimator

    def snapshot(self) -> GraphBelief[S]:
        graph, values = self._estimator.graph, self._estimator.values
        motion: list[Link[S]] = []
        sightings: list[Link[S]] = []
        strained: list[Link[S]] = []
        for factor in graph:
            match factor.keys:
                case (PoseKey() as first, PoseKey() as second):
                    kind = motion
                    link = Link(values[first].position, values[second].position)
                case (PoseKey() as pose, LandmarkKey() as landmark):
                    kind = sightings
                    link = Link(values[pose].position, values[landmark])
                case _:  # priors and the like connect nothing
                    continue
            limit = ChiSquare.quantile(self._PLAUSIBLE, factor.noise.dim)
            (strained if 2.0 * factor.error(values) > limit else kind).append(link)
        landmarks = {key.landmark_id: point for key, point in values.landmarks.items()}
        pose_covariance, landmark_covariances = self._marginals(tuple(landmarks))
        return GraphBelief(
            pose=self._estimator.current_pose,
            landmarks=landmarks,
            pose_covariance=pose_covariance,
            landmark_covariances=landmark_covariances,
            trajectory=tuple(self._estimator.trajectory()),
            motion_constraints=tuple(motion),
            landmark_constraints=tuple(sightings),
            strained_constraints=tuple(strained),
            error=graph.error(values),
        )

    def _marginals(
        self, landmark_ids: Sequence[LandmarkId]
    ) -> tuple[Matrix | None, Mapping[LandmarkId, Matrix]]:
        if not (self._covariances and self._estimator.is_optimal):
            return None, {}
        joint = self._estimator.covariance(landmark_ids)
        start = self._estimator.current_pose.DOF
        size = self._estimator.current_pose.position.DOF
        blocks = {
            lid: slice(start + i * size, start + (i + 1) * size)
            for i, lid in enumerate(landmark_ids)
        }
        return Matrix(joint[:start, :start]), {
            lid: Matrix(joint[block, block]) for lid, block in blocks.items()
        }
