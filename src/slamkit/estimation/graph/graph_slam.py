"""
GraphSLAM
=========
Full SLAM as nonlinear least squares over the whole trajectory and map.

Filtering marginalises past poses away as it goes, freezing their
linearisation errors in; smoothing keeps every pose and re-linearises
everything on each optimisation, which is why it is the most accurate of the
three backends (at the highest cost).
"""
# src/slamkit/estimation/graph/graph_slam.py

from collections.abc import Collection, Sequence

import numpy as np

from slamkit.association.base import DataAssociator
from slamkit.core.arrays import Matrix
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import (
    MapHypothesis,
    SlamEstimate,
    SmoothingSlamEstimator,
)
from slamkit.estimation.graph.factors import (
    BetweenFactor,
    Factor,
    LandmarkObservationFactor,
    PosePriorFactor,
)
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.linear import NormalEquations
from slamkit.estimation.graph.optimizers import (
    LevenbergMarquardt,
    OptimizationResult,
    Optimizer,
)
from slamkit.estimation.graph.values import Key, LandmarkKey, PoseKey, Values
from slamkit.geometry.pose import Pose
from slamkit.initialization.base import LandmarkInitializer, Sighting
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.probability.gaussian import GaussianNoise
from slamkit.sensing.observation import (
    LandmarkInitialization,
    MeasurementLinearization,
    Observation,
)

__all__ = [
    "GraphSlam",
]


class GraphSlam[S: Space, C: Control](
    SmoothingSlamEstimator[S, C], MapHypothesis[S, PoseKey]
):
    """Incremental-batch GraphSLAM, composed from a motion model, a data
    associator and a nonlinear optimiser.

    ``predict`` adds a pose and a between-factor; ``update`` adds landmark
    factors; every ``optimize_every`` updates the whole graph is re-solved
    (``0`` disables automatic optimisation -- call ``optimize()`` yourself).

    With ``report_covariance`` an estimate made right after an optimisation
    carries the pose covariance. It is off by default because it costs a
    marginalisation; other estimates never carry it, because the graph then
    holds measurements that its values do not reflect yet.

    For the same reason association goes wrong between optimisations: the
    marginals say that the pose is known well, but the pose has not moved to where
    the measurements put it. An ``interim_optimizer`` runs on every update that is
    not followed by a full optimisation. A single iteration is enough to keep up:
    ``LevenbergMarquardt(max_iterations=1)``.
    """

    def __init__(
        self,
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        optimizer: Optimizer | None = None,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
        prior_covariance: Matrix | None = None,
        optimize_every: int = 1,
        initializer: LandmarkInitializer | None = None,
        report_covariance: bool = False,
        interim_optimizer: Optimizer | None = None,
    ) -> None:
        if optimize_every < 0:
            raise ValueError("optimize_every must be non-negative")
        super().__init__(initializer)
        self._motion_model = motion_model
        self._associator = associator
        self._optimizer = optimizer if optimizer is not None else LevenbergMarquardt()
        self._optimize_every = optimize_every
        self._interim_optimizer = interim_optimizer
        self._report_covariance = report_covariance
        self._updates = 0
        self._optimal = False
        self._graph = FactorGraph[S]()
        self._values = Values[S]()
        self._current = PoseKey(0)
        self._marginals: NormalEquations | None = None

        pose: Pose[S, WorldFrame, BodyFrame] = (
            initial_pose
            if initial_pose is not None
            else motion_model.geometry.identity()
        )
        prior = (
            prior_covariance
            if prior_covariance is not None
            else Matrix(np.eye(pose.DOF) * 1e-6)
        )
        self._values.set_pose(self._current, pose)
        self._add_factor(PosePriorFactor(self._current, pose, GaussianNoise(prior)))

    @property
    def graph(self) -> FactorGraph[S]:
        return self._graph

    @property
    def values(self) -> Values[S]:
        return self._values

    def optimize(self) -> OptimizationResult[S]:
        result = self._solve(self._optimizer)
        self._optimal = True
        return result

    # ── SlamEstimator ─────────────────────────────────────────────────────────

    def predict(self, control: C) -> None:
        previous, self._current = self._current, PoseKey(self._current.index + 1)
        increment = self._motion_model.increment(control)
        self._values.set_pose(self._current, self._values[previous] @ increment)
        noise = GaussianNoise(self._motion_model.increment_covariance(control))
        self._add_factor(BetweenFactor(previous, self._current, increment, noise))

    def update(self, observations: Sequence[Observation[S]]) -> None:
        self.assimilate(observations, self._associator)
        self._updates += 1
        if self._optimize_every and self._updates % self._optimize_every == 0:
            self.optimize()
        elif self._interim_optimizer is not None:
            self._solve(self._interim_optimizer)

    def estimate(self) -> SlamEstimate[S]:
        return SlamEstimate(
            pose=self._values[self._current],
            landmarks={
                key.landmark_id: point for key, point in self._values.landmarks.items()
            },
            pose_covariance=(
                self._joint_covariance(self._current)
                if self._report_covariance and self._optimal
                else None
            ),
        )

    def trajectory(self) -> Sequence[Pose[S, WorldFrame, BodyFrame]]:
        return [self._values[PoseKey(i)] for i in range(self._current.index + 1)]

    # ── MapHypothesis ─────────────────────────────────────────────────────────

    @property
    def anchor(self) -> PoseKey:
        return self._current

    @property
    def current_pose_covariance(self) -> Matrix:
        # Only an initial value is derived from sightings here; the factors added
        # for every sighting carry the exact pose coupling. Skip the marginal.
        dof = self.current_pose.DOF
        return Matrix(np.zeros((dof, dof)))

    @property
    def current_pose(self) -> Pose[S, WorldFrame, BodyFrame]:
        return self._values[self._current]

    def landmark_ids(self) -> Collection[LandmarkId]:
        return [key.landmark_id for key in self._values.landmarks]

    def linearize(
        self, observation: Observation[S], landmark_id: LandmarkId
    ) -> MeasurementLinearization:
        return observation.linearize(
            self._values[self._current], self._values[LandmarkKey(landmark_id)]
        )

    def covariance(self, landmark_ids: Sequence[LandmarkId]) -> Matrix:
        return self._joint_covariance(
            self._current, *(LandmarkKey(lid) for lid in landmark_ids)
        )

    def update_landmark(
        self, observation: Observation[S], landmark_id: LandmarkId
    ) -> None:
        self._add_factor(
            LandmarkObservationFactor(
                self._current, LandmarkKey(landmark_id), observation
            )
        )

    def add_landmark(
        self,
        landmark_id: LandmarkId,
        initialization: LandmarkInitialization[S],
        sightings: Sequence[Sighting[S, PoseKey]],
    ) -> None:
        """Insert the landmark, constrained by *every* sighting from the pose it
        was made at -- essential when one sighting alone (a bearing) cannot fix it."""
        key = LandmarkKey(landmark_id)
        self._values.set_landmark(key, initialization.position)
        for sighting in sightings:
            self._add_factor(
                LandmarkObservationFactor(sighting.anchor, key, sighting.observation)
            )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _solve(self, optimizer: Optimizer) -> OptimizationResult[S]:
        result = optimizer.optimize(self._graph, self._values)
        self._values = result.values
        self._marginals = None
        return result

    def _add_factor(self, factor: Factor[S]) -> None:
        self._graph.add(factor)
        self._marginals = None
        self._optimal = False

    def _joint_covariance(self, *keys: Key) -> Matrix:
        """Marginal covariance of ``keys`` from ``H⁻¹`` at the current values (cached
        until the graph or the values change)."""
        if self._marginals is None:
            self._marginals = NormalEquations(self._graph, self._values)
        indices = self._marginals.ordering.indices(*keys)
        return Matrix(self._marginals.covariance()[np.ix_(indices, indices)])
