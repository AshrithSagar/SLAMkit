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
from dataclasses import replace

import numpy as np

from slamkit.association.base import DataAssociator
from slamkit.core.arrays import Matrix
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.estimation.belief import LandmarkBelief, PriorMap
from slamkit.estimation.estimator import (
    MapHypothesis,
    SlamEstimate,
    SmoothingSlamEstimator,
)
from slamkit.estimation.graph.factors import (
    BetweenFactor,
    Factor,
    LandmarkObservationFactor,
    LandmarkPriorFactor,
    PosePriorFactor,
)
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.linear import Marginals
from slamkit.estimation.graph.optimizers import LevenbergMarquardt
from slamkit.estimation.graph.smoothing import (
    OptimizationResult,
    Smoother,
    SmoothingStrategy,
)
from slamkit.estimation.graph.values import Key, LandmarkKey, PoseKey, Values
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
from slamkit.probability.gaussian import GaussianNoise
from slamkit.probability.robust import RobustLoss
from slamkit.sensing.observation import MeasurementLinearization, Observation

__all__ = [
    "GraphSlam",
]


class GraphSlam[S: Space, C: Control](
    SmoothingSlamEstimator[S, C], MapHypothesis[S, PoseKey]
):
    """Incremental-batch GraphSLAM, composed from a motion model, a data
    associator, a way to solve the graph and a map manager.

    ``optimizer`` is an ``Optimizer``, which solves the whole graph each time, or
    ``Isam2``, which updates its last solution.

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

    ``loss`` limits how much a sighting may pull when it disagrees with the rest. The
    motion is always judged by the square.

    Whenever two landmarks are merged, and after a map manager has removed some, the
    graph is re-solved. If you disabled automatic optimisation you have to do that
    too, after every single merge: a manager that merges several at once would
    judge the second pair by positions that the first merge has made obsolete.
    """

    def __init__(
        self,
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        optimizer: SmoothingStrategy | None = None,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
        prior_covariance: Matrix | None = None,
        optimize_every: int = 1,
        initializer: LandmarkInitializer | None = None,
        report_covariance: bool = False,
        interim_optimizer: SmoothingStrategy | None = None,
        map_manager: MapManager | None = None,
        prior_map: PriorMap[S] | None = None,
        loss: RobustLoss | None = None,
    ) -> None:
        if optimize_every < 0:
            raise ValueError("optimize_every must be non-negative")
        self._map_manager = map_manager if map_manager is not None else KeepEverything()
        super().__init__(initializer, provisional=self._map_manager.starts_provisional)
        self._motion_model = motion_model
        self._associator = associator
        self._smoother: Smoother[S] = (
            optimizer if optimizer is not None else LevenbergMarquardt()
        ).smoother()
        self._optimize_every = optimize_every
        self._interim_smoother: Smoother[S] | None = (
            interim_optimizer.smoother() if interim_optimizer is not None else None
        )
        self._report_covariance = report_covariance
        self._loss = loss
        self._updates = 0
        self._optimal = False
        self._revision = 0
        self._graph = FactorGraph[S]()
        self._values = Values[S]()
        self._current = PoseKey(0)
        self._marginals: Marginals | None = None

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
        if prior_map is not None:
            self.adopt(prior_map)

    @property
    def graph(self) -> FactorGraph[S]:
        return self._graph

    @property
    def values(self) -> Values[S]:
        return self._values

    @property
    def is_optimal(self) -> bool:
        """Whether the values are a solution of the graph as it is now. If not, they
        lag behind the measurements that the marginals already count, and a
        covariance around them would promise far too much."""
        return self._optimal

    def optimize(self) -> OptimizationResult[S]:
        result = self._solve(self._smoother)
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
        elif self._interim_smoother is not None:
            self._solve(self._interim_smoother)
        revision = self._revision
        self._map_manager.manage(self, observations)
        changed = self._revision != revision
        if self._optimize_every and changed and not self.is_optimal:
            self.optimize()

    def estimate(self) -> SlamEstimate[S]:
        return SlamEstimate(
            pose=self._values[self._current],
            landmarks={
                key.landmark_id: point for key, point in self._values.landmarks.items()
            },
            pose_covariance=(
                self._joint_covariance(self._current)
                if self._report_covariance and self.is_optimal
                else None
            ),
            provisional=self.provisional_landmarks,
        )

    def trajectory(self) -> Sequence[Pose[S, WorldFrame, BodyFrame]]:
        return [self._values[PoseKey(i)] for i in range(self._current.index + 1)]

    # ── MapHypothesis ─────────────────────────────────────────────────────────

    @property
    def anchor(self) -> PoseKey:
        return self._current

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
                self._current, LandmarkKey(landmark_id), observation, self._loss
            )
        )

    def add_landmark(
        self,
        landmark_id: LandmarkId,
        placement: LandmarkPlacement[S],
        sightings: Sequence[Sighting[S, PoseKey]],
    ) -> None:
        """Insert the landmark, constrained by *every* sighting from the pose it
        was made at -- essential when one sighting alone (a bearing) cannot fix it.
        Of the placement only the position is needed, as an initial value."""
        key = LandmarkKey(landmark_id)
        self._values.set_landmark(key, placement.position)
        for sighting in sightings:
            self._add_factor(
                LandmarkObservationFactor(
                    sighting.anchor, key, sighting.observation, self._loss
                )
            )

    def add_known_landmark(
        self, landmark_id: LandmarkId, belief: LandmarkBelief[S]
    ) -> None:
        key = LandmarkKey(landmark_id)
        self._values.set_landmark(key, belief.mean)
        self._add_factor(
            LandmarkPriorFactor(key, belief.mean, GaussianNoise(belief.covariance))
        )

    def landmark(self, landmark_id: LandmarkId) -> Point[S, WorldFrame]:
        return self._values[LandmarkKey(landmark_id)]

    def _unite(self, kept: LandmarkId, absorbed: LandmarkId) -> None:
        """Every reading of ``absorbed`` becomes one of ``kept``. Exact, because the
        graph still has them all. Where the landmark, the rest of the map and the
        trajectory then have to be takes a solution, and it is due at once: the
        marginals already count the merge."""
        old = LandmarkKey(absorbed)
        self._graph.rekey(old, LandmarkKey(kept))
        self._values.drop_landmark(old)
        self._invalidate()
        if self._optimize_every:
            self.optimize()

    def _drop(self, landmark_id: LandmarkId) -> None:
        """Forgets the readings too: unlike a filter, a graph can take back what a
        landmark that never existed has done to the trajectory."""
        key = LandmarkKey(landmark_id)
        self._graph.drop(key)
        self._values.drop_landmark(key)
        self._invalidate()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _recall(self, sighting: Sighting[S, PoseKey]) -> Sighting[S, PoseKey]:
        return replace(sighting, pose=self._values[sighting.anchor])

    def _solve(self, smoother: Smoother[S]) -> OptimizationResult[S]:
        result = smoother.solve(self._graph, self._values)
        # The result is the caller's to keep, but these values change with the graph.
        self._values = result.values.copy()
        self._marginals = None
        return result

    def _add_factor(self, factor: Factor[S]) -> None:
        self._graph.add(factor)
        self._invalidate()

    def _invalidate(self) -> None:
        """The graph has changed: what was computed from it no longer holds."""
        self._revision += 1
        self._marginals = None
        self._optimal = False

    def _joint_covariance(self, *keys: Key) -> Matrix:
        """Marginal covariance of ``keys`` from ``H⁻¹`` at the current values (cached
        until the graph or the values change)."""
        if self._marginals is None:
            self._marginals = self._smoother.marginals(self._graph, self._values)
        return self._marginals.marginal_covariance(*keys)
