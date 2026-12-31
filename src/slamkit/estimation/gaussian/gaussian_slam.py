"""
Gaussian SLAM
=============
One joint Gaussian over the pose and every landmark, updated by an
(error-state) Kalman filter. Exact up to linearisation, ``O(n²)`` per update
in the number of landmarks.

The filter equations are written once here; *how* the motion and measurement
models are linearised is a pluggable ``Linearizer``. ``EkfSlam``,
``IteratedEkfSlam`` and ``UkfSlam`` are this class with the analytic, the iterated
and the unscented linearizer.
"""
# src/slamkit/estimation/gaussian/gaussian_slam.py

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import numpy as np

from slamkit.association.base import DataAssociator
from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.belief import LandmarkBelief, PriorMap
from slamkit.estimation.estimator import MapHypothesis, SlamEstimate, SlamEstimator
from slamkit.estimation.gaussian.errors import ErrorPersistence, IndependentErrors
from slamkit.estimation.gaussian.linearizer import (
    AnalyticLinearizer,
    IteratedLinearizer,
    Linearizer,
    UnscentedLinearizer,
)
from slamkit.estimation.gaussian.state import (
    GaussianSlamState,
    PoseStamp,
    SightingError,
)
from slamkit.estimation.management.base import KeepEverything, MapManager
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.initialization.base import (
    LandmarkInitializer,
    LandmarkPlacement,
    Sighting,
)
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.probability.covariance import Covariance
from slamkit.probability.robust import RobustLoss, SquaredLoss
from slamkit.probability.unscented import UnscentedTransform
from slamkit.sensing.observation import MeasurementLinearization, Observation

__all__ = [
    "EkfSlam",
    "GaussianSlam",
    "IteratedEkfSlam",
    "UkfSlam",
]


@dataclass(frozen=True, slots=True)
class _ErrorAtPlacement:
    """How a new landmark depends on the lasting error of the sighting it is from."""

    key: SightingError
    spread: Matrix
    wrt_error: Matrix


class GaussianSlam[S: Space, C: Control](
    SlamEstimator[S, C], MapHypothesis[S, PoseStamp]
):
    """Kalman-filter SLAM, composed from a motion model, a data associator, a
    linearizer, a landmark initializer and a map manager.

    A landmark that has been seen but not placed yet needs the poses it was seen
    from. They stay in the state until it is placed, so that it enters the map
    correlated with everything that its position depends on. At most
    ``max_past_poses`` are kept, because each one makes every update slower.
    Beyond that the oldest goes, and with it the pending sightings from there.

    ``errors`` says whether the errors of a sensor last from one sighting to the next.
    If they do, the filter estimates them too. The state then holds one more small
    vector for every landmark that was seen lately. That applies to landmarks that a
    single sighting can place; the sightings that triangulate one count as independent.

    ``loss`` weakens a sighting that disagrees with the belief. A filter judges it
    once, by the belief at that moment. So if the belief is wrong and too sure of
    itself, it is the correct sightings that are weakened.
    """

    def __init__(
        self,
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        linearizer: Linearizer,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
        initial_covariance: Matrix | None = None,
        initializer: LandmarkInitializer | None = None,
        map_manager: MapManager | None = None,
        prior_map: PriorMap[S] | None = None,
        max_past_poses: int = 20,
        loss: RobustLoss | None = None,
        errors: ErrorPersistence | None = None,
    ) -> None:
        if max_past_poses < 1:
            raise ValueError("max_past_poses must be at least 1")
        self._max_past_poses = max_past_poses
        self._map_manager = map_manager if map_manager is not None else KeepEverything()
        super().__init__(initializer, provisional=self._map_manager.starts_provisional)
        self._motion_model = motion_model
        self._associator = associator
        self._linearizer = linearizer
        self._loss = loss if loss is not None else SquaredLoss()
        self._errors = errors if errors is not None else IndependentErrors()
        pose: Pose[S, WorldFrame, BodyFrame] = (
            initial_pose
            if initial_pose is not None
            else motion_model.geometry.identity()
        )
        self._state = GaussianSlamState(
            pose,
            initial_covariance
            if initial_covariance is not None
            else Matrix(np.eye(pose.DOF) * 1e-9),
        )
        if prior_map is not None:
            self.adopt(prior_map)

    @property
    def state(self) -> GaussianSlamState[S]:
        return self._state

    # ── SlamEstimator ─────────────────────────────────────────────────────────

    def predict(self, control: C) -> None:
        state = self._state
        self._state.propagate(
            self._linearizer.linearize_motion(
                self._motion_model, state.pose, state.pose_covariance, control
            )
        )
        state.fade_errors(self._errors.retention)

    def update(self, observations: Sequence[Observation[S]]) -> None:
        self.assimilate(observations, self._associator)
        self._keep_needed_poses()
        self._map_manager.manage(self, observations)

    def estimate(self) -> SlamEstimate[S]:
        return SlamEstimate(
            self._state.pose,
            self._state.landmarks,
            self._state.pose_covariance,
            self.provisional_landmarks,
        )

    # ── MapHypothesis ─────────────────────────────────────────────────────────

    @property
    def anchor(self) -> PoseStamp:
        return self._state.now

    @property
    def current_pose(self) -> Pose[S, WorldFrame, BodyFrame]:
        return self._state.pose

    def landmark_ids(self) -> Collection[LandmarkId]:
        return self._state.landmark_ids()

    def linearize(
        self, observation: Observation[S], landmark_id: LandmarkId
    ) -> MeasurementLinearization:
        return self._linearizer.linearize_measurement(
            observation,
            self._state.pose,
            self._state.landmark(landmark_id),
            self._state.joint_covariance([landmark_id]),
        )

    def covariance(self, landmark_ids: Sequence[LandmarkId]) -> Matrix:
        return self._state.joint_covariance(landmark_ids)

    def update_landmark(
        self, observation: Observation[S], landmark_id: LandmarkId
    ) -> None:
        linearization = self.linearize(observation, landmark_id)
        innovation, noise = linearization.innovation, linearization.noise_covariance
        lasting = self._lasting(observation)
        if lasting is None:
            h = self._state.embed(linearization, landmark_id)
        else:
            key = SightingError(landmark_id, observation.sensor_name)
            if key not in self._state.sighting_errors:
                self._state.add_error(key, lasting)
            h = self._state.embed(linearization, landmark_id)
            h[:, self._state.error_block(key)] = np.eye(linearization.dim)
            innovation = Vector(innovation - self._state.sighting_errors[key])
            noise = Matrix(noise - lasting)
        self._condition(innovation, h, noise, self._loss)

    def add_landmark(
        self,
        landmark_id: LandmarkId,
        placement: LandmarkPlacement[S],
        sightings: Sequence[Sighting[S, PoseStamp]],
    ) -> None:
        """Augment the state by the landmark, as correlated with the poses that saw it
        as its position depends on them, then learn what the sightings say about
        these poses. Together that is all there is in the sightings."""
        stamps = [sighting.anchor for sighting in sightings]
        covariance = placement.measurement_covariance
        error = self._error_at_placement(landmark_id, placement, sightings)
        if error is not None:
            self._state.add_error(error.key, error.spread)
        dependence = self._state.embed_poses(stamps, placement.wrt_poses)
        if error is not None:
            dependence[:, self._state.error_block(error.key)] = error.wrt_error
            covariance = Matrix(
                covariance - Covariance.propagate(error.wrt_error, error.spread)
            )
        self._state.augment(landmark_id, placement.position, dependence, covariance)
        constraint = placement.constraint
        if constraint is not None:
            self._condition(
                constraint.innovation,
                self._state.embed_poses(stamps, constraint.wrt_poses),
                constraint.noise_covariance,
            )

    def add_known_landmark(
        self, landmark_id: LandmarkId, belief: LandmarkBelief[S]
    ) -> None:
        independent = Matrix(np.zeros((belief.mean.DOF, self._state.dim)))
        self._state.augment(landmark_id, belief.mean, independent, belief.covariance)

    def landmark(self, landmark_id: LandmarkId) -> Point[S, WorldFrame]:
        return self._state.landmark(landmark_id)

    def _unite(self, kept: LandmarkId, absorbed: LandmarkId) -> None:
        """A Kalman update with the noise-free measurement ``kept - absorbed = 0``.
        It corrects the pose and every other landmark too: merging closes a loop."""
        difference = self.landmark(kept).ominus(self.landmark(absorbed))
        dof = difference.shape[0]
        h = np.zeros((dof, self._state.dim))
        h[:, self._state.block(kept)] = np.eye(dof)
        h[:, self._state.block(absorbed)] = -np.eye(dof)
        self._condition(Vector(-difference), Matrix(h), Matrix(np.zeros((dof, dof))))
        self._state.drop(absorbed)

    def _drop(self, landmark_id: LandmarkId) -> None:
        self._state.drop(landmark_id)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _lasting(self, observation: Observation[S]) -> Matrix | None:
        """The covariance of the part of its noise that lasts, if any does."""
        share = self._errors.share
        return Matrix(share * observation.noise_covariance) if share else None

    def _error_at_placement(
        self,
        landmark_id: LandmarkId,
        placement: LandmarkPlacement[S],
        sightings: Sequence[Sighting[S, PoseStamp]],
    ) -> _ErrorAtPlacement | None:
        """If one sighting has placed the landmark, its lasting error is in the
        position too, and the next sighting will be off by the same."""
        if len(sightings) != 1:
            return None
        (sighting,) = sightings
        lasting = self._lasting(sighting.observation)
        if lasting is None:
            return None
        # ``z = h(l) + e``, so a reading that is ``e`` too large puts ``l`` off by
        # ``(∂h/∂l)⁻¹ e``.
        seen = sighting.observation.linearize(sighting.pose, placement.position)
        return _ErrorAtPlacement(
            SightingError(landmark_id, sighting.observation.sensor_name),
            lasting,
            Matrix(-np.linalg.inv(seen.wrt_landmark)),
        )

    def _recall(self, sighting: Sighting[S, PoseStamp]) -> Sighting[S, PoseStamp]:
        return replace(sighting, pose=self._state.pose_at(sighting.anchor))

    def _keep_needed_poses(self) -> None:
        """Keep the newest poses that pending sightings were made from, up to the
        limit, and drop everything else."""
        needed = sorted(self._pending_anchors())
        self._forget_sightings(needed[: -self._max_past_poses])
        self._state.retain_poses(needed[-self._max_past_poses :])

    def _condition(
        self, innovation: Vector, h: Matrix, r: Matrix, loss: RobustLoss | None = None
    ) -> None:
        """The Kalman update, with the Joseph-form covariance for numerical robustness.

        A weight ``w`` below one enlarges ``S`` to ``S / w``, as if the measurement had
        that much more noise. The correction then shrinks by exactly ``w``.
        """
        state = self._state
        p = state.covariance
        s = Matrix(Covariance.propagate(h, p) + r)
        if loss is not None:
            distance = float(innovation @ np.linalg.solve(s, innovation))
            excess = Matrix((1.0 / loss.weight(distance) - 1.0) * s)
            r, s = Matrix(r + excess), Matrix(s + excess)
        gain = np.linalg.solve(s, h @ p).T
        i_kh = np.eye(state.dim) - gain @ h
        corrected = i_kh @ p @ i_kh.T + gain @ r @ gain.T
        state.correct(Vector(gain @ innovation), Matrix(corrected))


class EkfSlam[S: Space, C: Control](GaussianSlam[S, C]):
    """EKF-SLAM: Gaussian SLAM linearised by analytic Jacobians at the mean."""

    def __init__(
        self,
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
        initial_covariance: Matrix | None = None,
        initializer: LandmarkInitializer | None = None,
        map_manager: MapManager | None = None,
        prior_map: PriorMap[S] | None = None,
        max_past_poses: int = 20,
        loss: RobustLoss | None = None,
        errors: ErrorPersistence | None = None,
    ) -> None:
        super().__init__(
            motion_model,
            associator,
            AnalyticLinearizer(),
            initial_pose,
            initial_covariance,
            initializer,
            map_manager,
            prior_map,
            max_past_poses,
            loss,
            errors,
        )


class IteratedEkfSlam[S: Space, C: Control](GaussianSlam[S, C]):
    """Iterated EKF-SLAM: like the EKF, but each reading is linearised where the
    estimate ends up, not where it was. ``max_iterations`` limits how often a reading
    is linearised again."""

    def __init__(
        self,
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
        initial_covariance: Matrix | None = None,
        initializer: LandmarkInitializer | None = None,
        max_iterations: int = 10,
        map_manager: MapManager | None = None,
        prior_map: PriorMap[S] | None = None,
        max_past_poses: int = 20,
        loss: RobustLoss | None = None,
        errors: ErrorPersistence | None = None,
    ) -> None:
        super().__init__(
            motion_model,
            associator,
            IteratedLinearizer(max_iterations),
            initial_pose,
            initial_covariance,
            initializer,
            map_manager,
            prior_map,
            max_past_poses,
            loss,
            errors,
        )


class UkfSlam[S: Space, C: Control](GaussianSlam[S, C]):
    """UKF-SLAM: Gaussian SLAM linearised by unscented statistical regression.

    Needs no Jacobians, and accounts for model curvature over the current
    uncertainty -- most visible when headings are uncertain.
    """

    def __init__(
        self,
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
        initial_covariance: Matrix | None = None,
        initializer: LandmarkInitializer | None = None,
        transform: UnscentedTransform | None = None,
        map_manager: MapManager | None = None,
        prior_map: PriorMap[S] | None = None,
        max_past_poses: int = 20,
        loss: RobustLoss | None = None,
        errors: ErrorPersistence | None = None,
    ) -> None:
        super().__init__(
            motion_model,
            associator,
            UnscentedLinearizer(transform),
            initial_pose,
            initial_covariance,
            initializer,
            map_manager,
            prior_map,
            max_past_poses,
            loss,
            errors,
        )
