"""
FastSLAM
========
A particle filter over trajectories, an EKF per landmark per particle.
Handles multi-modal pose beliefs and per-particle data association (each
particle associates against its own map), at ``O(M·n)`` per update.

FastSLAM 1.0 and 2.0 are the same estimator with a different ``PoseProposal``.
"""
# src/slamkit/estimation/particle/fastslam.py

from collections.abc import Sequence

import numpy as np

from slamkit.association.base import DataAssociator
from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.estimation.belief import PriorMap
from slamkit.estimation.estimator import SlamEstimate, SlamEstimator
from slamkit.estimation.management.base import KeepEverything, MapManager
from slamkit.estimation.particle.gating import OwnUncertainty, ParticleGating
from slamkit.estimation.particle.particle import Particle
from slamkit.estimation.particle.proposal import MotionProposal, PoseProposal
from slamkit.estimation.particle.resampling import Resampler, SystematicResampler
from slamkit.geometry.pose import Pose
from slamkit.initialization.base import LandmarkInitializer
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.sensing.observation import Observation

__all__ = [
    "FastSlam",
]


class FastSlam[S: Space, C: Control](SlamEstimator[S, C]):
    """FastSLAM, composed from a motion model, a data associator, a pose
    proposal, a resampler, a landmark initializer and a map manager.

    The default ``MotionProposal`` gives FastSLAM 1.0; pass
    ``ObservationProposal()`` for FastSLAM 2.0. Without known correspondence,
    prefer ``LateMotionProposal`` over the default, and ``SharedDrift`` gating if
    particles are few. Resampling happens only when
    the effective sample size drops below ``resample_threshold · num_particles``,
    which limits particle depletion.
    """

    def __init__(
        self,
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        rng: np.random.Generator,
        num_particles: int = 100,
        resampler: Resampler | None = None,
        resample_threshold: float = 0.5,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
        proposal: PoseProposal | None = None,
        initializer: LandmarkInitializer | None = None,
        map_manager: MapManager | None = None,
        prior_map: PriorMap[S] | None = None,
        gating: ParticleGating | None = None,
    ) -> None:
        if num_particles < 1:
            raise ValueError("num_particles must be at least 1")
        if not 0.0 <= resample_threshold <= 1.0:
            raise ValueError("resample_threshold must lie in [0, 1]")
        self._motion_model = motion_model
        self._associator = associator
        self._rng = rng
        self._resampler = resampler if resampler is not None else SystematicResampler()
        self._resample_threshold = resample_threshold
        self._gating = gating if gating is not None else OwnUncertainty()
        self._proposal = proposal if proposal is not None else MotionProposal()
        pose: Pose[S, WorldFrame, BodyFrame] = (
            initial_pose
            if initial_pose is not None
            else motion_model.geometry.identity()
        )
        self._map_manager = map_manager if map_manager is not None else KeepEverything()
        self._particles = [
            Particle(
                pose,
                initializer=initializer,
                provisional=self._map_manager.starts_provisional,
            )
            for _ in range(num_particles)
        ]
        if prior_map is not None:
            for particle in self._particles:
                particle.adopt(prior_map)

    @property
    def particles(self) -> Sequence[Particle[S]]:
        return tuple(self._particles)

    def weights(self) -> Vector:
        """Normalised particle weights."""
        return Vector(np.exp(self._normalized_log_weights()))

    def effective_sample_size(self) -> float:
        return float(1.0 / np.sum(np.square(self.weights())))

    # ── SlamEstimator ─────────────────────────────────────────────────────────

    def predict(self, control: C) -> None:
        for particle in self._particles:
            self._proposal.predict(particle, self._motion_model, control, self._rng)

    def update(self, observations: Sequence[Observation[S]]) -> None:
        associator = self._gating.associator(
            self._associator, self._particles, self.weights()
        )
        for particle in self._particles:
            self._proposal.update(particle, observations, associator, self._rng)
            self._map_manager.manage(particle, observations)
        if not observations:
            return
        self._normalize()
        if self.effective_sample_size() < self._resample_threshold * len(
            self._particles
        ):
            self._resample()

    def estimate(self) -> SlamEstimate[S]:
        """The highest-weight particle's pose and map, with the pose covariance of
        the whole (weighted) particle cloud around it."""
        weights = self.weights()
        best = self._particles[int(np.argmax(weights))]
        spread = np.array([p.pose.ominus(best.pose) for p in self._particles])
        covariance = (spread * weights[:, None]).T @ spread
        return SlamEstimate(
            pose=best.pose,
            landmarks={lid: belief.mean for lid, belief in best.landmarks.items()},
            pose_covariance=Matrix(covariance),
            provisional=best.provisional_landmarks,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _normalized_log_weights(self) -> Vector:
        """``log wᵢ - log Σ w``, via log-sum-exp so tiny weights never underflow to ``log 0``."""
        log_weights = np.array([p.log_weight for p in self._particles])
        peak = float(log_weights.max())
        return Vector(log_weights - (peak + np.log(np.sum(np.exp(log_weights - peak)))))

    def _normalize(self) -> None:
        log_weights = self._normalized_log_weights()
        for particle, log_weight in zip(self._particles, log_weights, strict=True):
            particle.reweight(float(log_weight))

    def _resample(self) -> None:
        indices = self._resampler.indices(self.weights(), self._rng)
        uniform = -float(np.log(len(self._particles)))
        self._particles = [self._particles[i].copy() for i in indices]
        for particle in self._particles:
            particle.reweight(uniform)
