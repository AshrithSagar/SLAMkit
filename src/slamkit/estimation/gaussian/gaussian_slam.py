"""
Gaussian SLAM
=============
One joint Gaussian over the pose and every landmark, updated by an
(error-state) Kalman filter. Exact up to linearisation, ``O(n²)`` per update
in the number of landmarks.

The filter equations are written once here; *how* the motion and measurement
models are linearised is a pluggable ``Linearizer``. ``EkfSlam`` and
``UkfSlam`` are this class with the analytic and the unscented linearizer.
"""
# src/slamkit/estimation/gaussian/gaussian_slam.py

from collections.abc import Collection, Sequence

import numpy as np

from slamkit.association.base import DataAssociator
from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.belief import LandmarkBelief, PriorMap
from slamkit.estimation.estimator import MapHypothesis, SlamEstimate, SlamEstimator
from slamkit.estimation.gaussian.linearizer import (
    AnalyticLinearizer,
    Linearizer,
    UnscentedLinearizer,
)
from slamkit.estimation.gaussian.state import GaussianSlamState
from slamkit.estimation.management.base import KeepEverything, MapManager
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.initialization.base import LandmarkInitializer, Sighting
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.probability.covariance import Covariance
from slamkit.probability.unscented import UnscentedTransform
from slamkit.sensing.observation import (
    LandmarkInitialization,
    MeasurementLinearization,
    Observation,
)

__all__ = [
    "EkfSlam",
    "GaussianSlam",
    "UkfSlam",
]


class GaussianSlam[S: Space, C: Control](SlamEstimator[S, C], MapHypothesis[S, None]):
    """Kalman-filter SLAM, composed from a motion model, a data associator, a
    linearizer, a landmark initializer and a map manager."""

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
    ) -> None:
        self._map_manager = map_manager if map_manager is not None else KeepEverything()
        super().__init__(initializer, provisional=self._map_manager.starts_provisional)
        self._motion_model = motion_model
        self._associator = associator
        self._linearizer = linearizer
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

    def update(self, observations: Sequence[Observation[S]]) -> None:
        self.assimilate(observations, self._associator)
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
    def anchor(self) -> None:
        return None

    @property
    def current_pose_covariance(self) -> Matrix:
        return self._state.pose_covariance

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
        self._condition(
            linearization.innovation,
            self._state.embed(linearization, landmark_id),
            linearization.noise_covariance,
        )

    def add_landmark(
        self,
        landmark_id: LandmarkId,
        initialization: LandmarkInitialization[S],
        sightings: Sequence[Sighting[S, None]],
    ) -> None:
        self._state.augment(landmark_id, initialization)

    def add_known_landmark(
        self, landmark_id: LandmarkId, belief: LandmarkBelief[S]
    ) -> None:
        uncoupled = Matrix(np.zeros((belief.mean.DOF, self.current_pose.DOF)))
        self._state.augment(
            landmark_id,
            LandmarkInitialization(belief.mean, uncoupled, belief.covariance),
        )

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

    def _condition(self, innovation: Vector, h: Matrix, r: Matrix) -> None:
        """The Kalman update, with the Joseph-form covariance for numerical robustness."""
        state = self._state
        p = state.covariance
        s = Covariance.propagate(h, p) + r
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
        )
