"""Merging, removing and judging landmarks, on every backend, in 2D and 3D."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from slamkit.association import (
    DataAssociator,
    KnownCorrespondence,
    Matched,
    NearestNeighbor,
)
from slamkit.core import (
    BodyFrame,
    LandmarkId,
    Matrix,
    Planar,
    Space,
    Vector,
    WorldFrame,
)
from slamkit.estimation import (
    Confirmation,
    EkfSlam,
    FastSlam,
    GraphSlam,
    MahalanobisMerging,
    ManagerSequence,
    MapHypothesis,
    MapManager,
    PriorMap,
    SlamEstimator,
    SparsePruning,
    UkfSlam,
    UnseenPruning,
)
from slamkit.estimation.graph import (
    LandmarkKey,
    LandmarkPriorFactor,
    LevenbergMarquardt,
)
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.estimation.particle import (
    LateMotionProposal,
    MotionProposal,
    ObservationProposal,
    OwnUncertainty,
    Particle,
    PoseProposal,
    SharedDrift,
)
from slamkit.estimation.tracks import LandmarkTracks
from slamkit.geometry import SE2, SE3, Point, Point2, Point3, Pose
from slamkit.motion import (
    Control,
    MotionModel,
    Odometry,
    Odometry3,
    OdometryMotionModel,
    OdometryMotionModel3,
)
from slamkit.probability import ChiSquare
from slamkit.sensing import (
    BearingModel,
    CartesianModel,
    Observation,
    PointObservation,
    PointSensor,
    RangeBearingElevationModel,
    RangeBearingModel,
    RelativePosition,
    SensingRange,
    Sensor,
)
from slamkit.simulation import LandmarkWorld

A, B, C, D = LandmarkId(0), LandmarkId(1), LandmarkId(2), LandmarkId(3)
"""``A`` and ``B`` (and ``D``) are one landmark under several ids; ``C`` is another."""


@dataclass(frozen=True)
class World[S: Space, U: Control]:
    """A robot that takes a few noisy readings of two landmarks along a curve."""

    motion_model: MotionModel[S, U]
    control: U
    landmark: Point[S, WorldFrame]
    other: Point[S, WorldFrame]
    sensor: Sensor[S]

    def batches(self, relabel: bool = False) -> Sequence[Sequence[Observation[S]]]:
        """The first landmark is ``A`` in the first half and ``B`` in the second,
        unless ``relabel`` gives it its right name throughout."""
        rng = np.random.default_rng(0)
        pose: Pose[S, WorldFrame, BodyFrame] = self.motion_model.geometry.identity()
        batches: list[Sequence[Observation[S]]] = []
        for i in range(6):
            pose = self.motion_model.sample(pose, self.control, rng)
            tag = A if i < 3 or relabel else B
            seen = [
                self.sensor.observe(pose, self.landmark, tag, rng),
                self.sensor.observe(pose, self.other, C, rng),
            ]
            batches.append([o for o in seen if o is not None])
        return batches

    def drive(self, slam: SlamEstimator[S, U], relabel: bool = False) -> None:
        for observations in self.batches(relabel):
            slam.step(self.control, observations)


def surveyed[S: Space](
    world: World[S, Any], std: float, *landmark_ids: LandmarkId
) -> PriorMap[S]:
    where = {A: world.landmark, C: world.other}
    variance = Matrix(std**2 * np.eye(world.landmark.DOF))
    return PriorMap.surveyed({lid: where[lid] for lid in landmark_ids}, variance)


PLANE = World(
    OdometryMotionModel(),
    Odometry(1.0, 0.0, 0.2),
    Point2[WorldFrame](4.0, 5.0),
    Point2[WorldFrame](7.0, -2.0),
    PointSensor("lidar", RangeBearingModel(0.1, 0.02)),
)
SPACE = World(
    OdometryMotionModel3(),
    Odometry3(SE3[BodyFrame, BodyFrame].exp(Vector([1.0, 0.0, 0.1, 0.05, 0.0, 0.2]))),
    Point3[WorldFrame](4.0, 5.0, 2.0),
    Point3[WorldFrame](7.0, -2.0, -1.0),
    PointSensor("lidar", RangeBearingElevationModel(0.1, 0.02, 0.02)),
)
in_both_spaces = pytest.mark.parametrize(
    "world", [PLANE, SPACE], ids=["planar", "spatial"]
)

on_every_backend = pytest.mark.parametrize(
    "backend", ["ekf", "ukf", "fastslam", "graph"]
)


def build[S: Space, U: Control](
    backend: str,
    motion_model: MotionModel[S, U],
    associator: DataAssociator,
    map_manager: MapManager | None = None,
    prior_map: PriorMap[S] | None = None,
) -> SlamEstimator[S, U]:
    match backend:
        case "ekf":
            return EkfSlam(
                motion_model, associator, map_manager=map_manager, prior_map=prior_map
            )
        case "ukf":
            return UkfSlam(
                motion_model, associator, map_manager=map_manager, prior_map=prior_map
            )
        case "fastslam":
            return FastSlam(
                motion_model,
                associator,
                np.random.default_rng(0),
                num_particles=3,
                proposal=ObservationProposal(),
                map_manager=map_manager,
                prior_map=prior_map,
            )
        case _:
            return GraphSlam(
                motion_model, associator, map_manager=map_manager, prior_map=prior_map
            )


def hypotheses(slam: SlamEstimator[Any, Any]) -> Sequence[MapHypothesis[Any, Any]]:
    if isinstance(slam, FastSlam):
        return slam.particles
    assert isinstance(slam, MapHypothesis)
    return [slam]


class TestMerge:
    @in_both_spaces
    def test_gaussian_conditions_on_the_difference_being_zero(
        self, world: World[Any, Any]
    ) -> None:
        """Against the textbook formula for conditioning a joint Gaussian, applied
        after a change of variables that makes ``B - A`` a variable of its own."""
        slam = EkfSlam(world.motion_model, KnownCorrespondence())
        world.drive(slam)
        state = slam.state
        dof = world.landmark.DOF
        a, b = state.block(A), state.block(B)
        change = np.eye(state.dim)
        change[b, a] = -np.eye(dof)
        joint = change @ state.covariance @ change.T
        offset = state.landmark(B).ominus(state.landmark(A))
        rest = [i for i in range(state.dim) if not b.start <= i < b.stop]
        gain = joint[np.ix_(rest, range(b.start, b.stop))] @ np.linalg.inv(joint[b, b])
        expected = (
            joint[np.ix_(rest, rest)]
            - gain @ joint[np.ix_(range(*b.indices(state.dim)), rest)]
        )
        shift = -gain @ offset
        pose = state.pose.oplus(Vector(shift[: state.pose.DOF]))
        landmark = state.landmark(A).oplus(Vector(shift[a]))

        slam.merge(A, B)

        assert set(slam.landmark_ids()) == {A, C}
        assert np.allclose(state.covariance, expected, atol=1e-12)
        assert np.allclose(state.pose.ominus(pose), 0.0, atol=1e-12)
        assert np.allclose(state.landmark(A).ominus(landmark), 0.0, atol=1e-12)
        assert state.block(C).stop == state.dim

    @in_both_spaces
    def test_graph_ends_up_as_if_association_had_been_right(
        self, world: World[Any, Any]
    ) -> None:
        split = GraphSlam(world.motion_model, KnownCorrespondence(), optimize_every=0)
        right = GraphSlam(world.motion_model, KnownCorrespondence(), optimize_every=0)
        world.drive(split)
        world.drive(right, relabel=True)
        split.optimize()
        right.optimize()
        factors = len(split.graph)

        split.merge(A, B)
        merged = split.optimize()

        assert len(split.graph) == factors
        assert LandmarkKey(B) not in split.values
        assert merged.final_error <= merged.initial_error
        assert merged.final_error == pytest.approx(right.graph.error(right.values))
        assert split.landmark(A).distance_to(right.landmark(A)) < 1e-4
        assert split.current_pose.position.distance_to(right.current_pose.position) < (
            1e-4
        )

    @in_both_spaces
    def test_particle_multiplies_the_two_gaussians(
        self, world: World[Any, Any]
    ) -> None:
        slam = FastSlam(
            world.motion_model,
            KnownCorrespondence(),
            np.random.default_rng(0),
            num_particles=1,
        )
        world.drive(slam)
        particle = slam.particles[0]
        a, b, other = (particle.landmarks[lid] for lid in (A, B, C))
        ia, ib = np.linalg.inv(a.covariance), np.linalg.inv(b.covariance)
        covariance = np.linalg.inv(ia + ib)
        mean = covariance @ (ia @ a.mean.to_vector() + ib @ b.mean.to_vector())

        particle.merge(A, B)

        assert set(particle.landmark_ids()) == {A, C}
        assert np.allclose(particle.landmarks[A].covariance, covariance)
        assert np.allclose(particle.landmarks[A].mean.to_vector(), mean)
        assert particle.landmarks[C] is other

    @staticmethod
    def follow[S: Space](
        world: World[S, Any], sensor: Sensor[S], relabel: bool
    ) -> Particle[S]:
        """A particle that knows the true trajectory, after all readings."""
        rng = np.random.default_rng(0)
        particle = Particle(world.motion_model.geometry.identity())
        for i in range(6):
            particle.move_to(world.motion_model.predict(particle.pose, world.control))
            tag = A if i < 3 or relabel else B
            reading = sensor.observe(particle.pose, world.landmark, tag, rng)
            assert reading is not None
            particle.assimilate([reading], KnownCorrespondence())
        return particle

    def test_particle_weighs_as_if_association_had_been_right(self) -> None:
        """Exactly so for a linear sensor."""
        sensor = PointSensor("stereo", CartesianModel(0.1, 0.2))
        split = self.follow(PLANE, sensor, relabel=False)
        right = self.follow(PLANE, sensor, relabel=True)
        assert split.log_weight != pytest.approx(right.log_weight, abs=0.1)
        split.merge(A, B)
        assert split.log_weight == pytest.approx(right.log_weight, abs=1e-9)

    @pytest.mark.parametrize(("kept", "absorbed"), [(A, B), (B, A)])
    @pytest.mark.parametrize(
        ("world", "sensor"),
        [
            (PLANE, PointSensor("lidar", RangeBearingModel(0.001, 0.0002))),
            (
                SPACE,
                PointSensor("lidar", RangeBearingElevationModel(0.001, 0.0002, 0.0002)),
            ),
        ],
        ids=["planar", "spatial"],
    )
    def test_particles_that_merged_and_that_matched_at_once_compare(
        self,
        world: World[Any, Any],
        sensor: Sensor[Any],
        kept: LandmarkId,
        absorbed: LandmarkId,
    ) -> None:
        """The densities are over angles in one and over positions in the other, which
        differ by a factor of the range (in space: about its square). The sensor is
        precise because the two agree up to linearisation."""
        split = self.follow(world, sensor, relabel=False)
        right = self.follow(world, sensor, relabel=True)
        split.merge(kept, absorbed)
        assert split.log_weight == pytest.approx(right.log_weight, abs=0.01)

    def test_particle_weight_does_not_depend_on_the_order_of_merges(self) -> None:
        sensor = PointSensor("stereo", CartesianModel(0.1, 0.2))
        weights: list[float] = []
        for merges in ([], [(A, B), (A, D)], [(D, B), (A, D)], [(B, D), (B, A)]):
            names = [A, A, B, B, D, D] if merges else [A] * 6
            particle = Particle(SE2[WorldFrame, BodyFrame]())
            rng = np.random.default_rng(0)
            for name in names:
                reading = sensor.observe(particle.pose, PLANE.landmark, name, rng)
                assert reading is not None
                particle.assimilate([reading], KnownCorrespondence())
            for kept, absorbed in merges:
                particle.merge(kept, absorbed)
            weights.append(particle.log_weight)
        assert weights == pytest.approx([weights[0]] * 4)

    def test_particles_that_merge_keep_their_order(self) -> None:
        """Weights of a whole filter, against the filter that was never wrong."""

        def drive(relabel: bool) -> FastSlam[Planar, Odometry]:
            slam = FastSlam(
                PLANE.motion_model,
                KnownCorrespondence(),
                np.random.default_rng(0),
                num_particles=5,
                resample_threshold=0.0,
            )
            PLANE.drive(slam, relabel)
            return slam

        split, right = drive(relabel=False), drive(relabel=True)
        for particle in split.particles:
            particle.merge(A, B)
        assert np.allclose(split.weights(), right.weights(), atol=0.005)

    def test_particle_that_triangulated_weighs_the_same(self) -> None:
        """Several sightings place such a landmark, and each of them counts."""
        eye = PointSensor("eye", BearingModel(0.01))
        weights: list[float] = []
        for second in (A, B):
            rng = np.random.default_rng(1)
            particle = Particle(SE2[WorldFrame, BodyFrame]())
            for i in range(24):
                particle.move_to(SE2[WorldFrame, BodyFrame](0.5 * i, 0.0, 0.0))
                name = A if i < 12 else second
                reading = eye.observe(particle.pose, PLANE.landmark, name, rng)
                assert reading is not None
                particle.assimilate([reading], KnownCorrespondence())
            if second == B:
                particle.merge(A, B)
            weights.append(particle.log_weight)
        assert weights[1] == pytest.approx(weights[0], abs=0.15)

    def test_removing_leaves_the_particle_weight(self) -> None:
        particle = self.follow(PLANE, PLANE.sensor, relabel=False)
        before = particle.log_weight
        particle.remove(A)
        assert particle.log_weight == before

    def test_rejects_merging_a_landmark_with_itself(self) -> None:
        slam = EkfSlam(PLANE.motion_model, KnownCorrespondence())
        PLANE.drive(slam)
        with pytest.raises(ValueError):
            slam.merge(A, A)


@in_both_spaces
@on_every_backend
class TestEveryBackend:
    def test_squared_separation(self, backend: str, world: World[Any, Any]) -> None:
        slam = build(backend, world.motion_model, KnownCorrespondence())
        world.drive(slam)
        for hypothesis in hypotheses(slam):
            squared = hypothesis.squared_separations([A, B, C])
            dof = world.landmark.DOF
            joint = hypothesis.covariance([A, C])[-2 * dof :, -2 * dof :]
            contrast = np.hstack((np.eye(dof), -np.eye(dof)))
            d = hypothesis.landmark(A).ominus(hypothesis.landmark(C))
            expected = float(d @ np.linalg.inv(contrast @ joint @ contrast.T) @ d)
            assert squared[0, 2] == pytest.approx(expected)
            assert np.array_equal(squared, squared.T)
            assert np.all(np.isinf(np.diag(squared)))

    def test_remove_leaves_the_rest(self, backend: str, world: World[Any, Any]) -> None:
        slam = build(backend, world.motion_model, KnownCorrespondence())
        world.drive(slam)
        for hypothesis in hypotheses(slam):
            pose, other = hypothesis.current_pose, hypothesis.landmark(C)
            hypothesis.remove(A)
            assert set(hypothesis.landmark_ids()) == {B, C}
            assert hypothesis.current_pose is pose
            assert hypothesis.landmark(C) is other
        world.drive(slam)  # the belief is still in working order

    def test_prior_map(self, backend: str, world: World[Any, Any]) -> None:
        """Known landmarks are in the map from the start, are matched and not
        created again, and tie the trajectory to the world."""
        prior = surveyed(world, 0.01, A, C)
        slam = build(backend, world.motion_model, NearestNeighbor(), prior_map=prior)
        assert set(slam.estimate().landmarks) == {A, C}
        world.drive(slam)
        estimate = slam.estimate()
        assert set(estimate.landmarks) == {A, C}
        assert estimate.provisional == frozenset()
        assert estimate.landmarks[A].distance_to(world.landmark) < 0.05
        for hypothesis in hypotheses(slam):
            assert hypothesis.track(A).sightings == 6

    def test_merging_manager_finds_the_duplicate(
        self, backend: str, world: World[Any, Any]
    ) -> None:
        slam = build(
            backend,
            world.motion_model,
            KnownCorrespondence(),
            map_manager=MahalanobisMerging(confidence=0.999),
        )
        world.drive(slam)
        gate = ChiSquare.quantile(0.999, world.landmark.DOF)
        for hypothesis in hypotheses(slam):
            if isinstance(hypothesis, Particle) and len(hypothesis.landmarks) == 3:
                # Given a trajectory that is off, the two really are apart.
                assert hypothesis.squared_separations([A, B])[0, 1] > gate
            else:
                assert set(hypothesis.landmark_ids()) in ({A, C}, {B, C})


def test_forgetting_a_landmark_in_the_graph_takes_its_readings_along() -> None:
    slam = GraphSlam(PLANE.motion_model, KnownCorrespondence())
    PLANE.drive(slam)
    before = len(slam.graph)
    slam.remove(A)
    assert len(slam.graph) == before - 3
    assert slam.optimize().converged


def test_a_solution_does_not_follow_the_graph() -> None:
    slam = GraphSlam(PLANE.motion_model, KnownCorrespondence())
    PLANE.drive(slam)
    result = slam.optimize()
    keys = set(result.values)
    slam.predict(PLANE.control)
    slam.remove(A)
    assert set(result.values) == keys


def test_graph_prior_factor_can_be_rekeyed() -> None:
    prior = surveyed(PLANE, 0.1, A)
    slam = GraphSlam(PLANE.motion_model, KnownCorrespondence(), prior_map=prior)
    PLANE.drive(slam)
    slam.merge(C, A)
    about = [f for f in slam.graph if isinstance(f, LandmarkPriorFactor)]
    assert [f.landmark for f in about] == [LandmarkKey(C)]


class TestMergingInAGraph:
    """Two laps' ends overlap, and there every landmark gets a second name."""

    MOTION = OdometryMotionModel(
        translation_noise=0.08, rotation_noise=0.04, drift_per_meter=0.012
    )
    STEPS = 40
    LANDMARKS = 10

    def drive(self, seed: int, optimize_every: int) -> GraphSlam[Planar, Odometry]:
        """One lap, solved at the end but not tidied up."""
        rng = np.random.default_rng(seed)
        lidar = PointSensor(
            "lidar",
            RangeBearingModel(0.1, 0.02),
            sensing_range=SensingRange(max_range=6.0),
        )
        control = Odometry(0.8, 0.0, 2.0 * math.pi / self.STEPS)
        radius = 0.8 * self.STEPS / (2.0 * math.pi)
        world = LandmarkWorld.ring(
            self.LANDMARKS, radius + 2.0, Point2[WorldFrame](0.0, radius)
        )
        slam = GraphSlam(
            self.MOTION,
            KnownCorrespondence(),
            LevenbergMarquardt(solver=SparseSolver()),
            optimize_every=optimize_every,
        )
        pose: Pose[Planar, WorldFrame, BodyFrame] = SE2[WorldFrame, BodyFrame]()
        for step in range(self.STEPS + 8):
            pose = self.MOTION.sample(pose, control, rng)
            second = self.LANDMARKS if step >= self.STEPS - 3 else 0
            seen = [
                lidar.observe(pose, point, LandmarkId(landmark_id + second), rng)
                for landmark_id, point in world.landmarks.items()
            ]
            slam.step(control, [reading for reading in seen if reading is not None])
        slam.optimize()
        return slam

    @pytest.mark.parametrize("seed", [100, 101, 102])
    def test_one_pass_leaves_nothing_to_merge(self, seed: int) -> None:
        """Every merge moves the rest of the map, and the next test has to see that."""
        slam = self.drive(seed, optimize_every=1000)
        before = len(slam.landmark_ids())
        manager = MahalanobisMerging()
        manager.manage(slam, [])
        after = len(slam.landmark_ids())
        assert after < before
        slam.optimize()
        manager.manage(slam, [])
        assert len(slam.landmark_ids()) == after

    def test_merging_does_not_solve_if_that_is_left_to_the_caller(self) -> None:
        slam = self.drive(100, optimize_every=0)
        pose = slam.current_pose
        slam.merge(LandmarkId(0), LandmarkId(self.LANDMARKS))
        assert slam.current_pose is pose


class TestTracks:
    def test_counts_updates_not_readings(self) -> None:
        tracks = LandmarkTracks()
        tracks.start(A)
        tracks.advance([{A}, {A}])  # two sensors, one update
        tracks.advance([])
        assert (tracks[A].sightings, tracks[A].last_seen, tracks.now) == (1, 1, 2)

    def test_rivals_are_landmarks_seen_by_one_sensor_at_once(self) -> None:
        tracks = LandmarkTracks()
        for landmark_id in (A, B, C):
            tracks.start(landmark_id)
        tracks.advance([{A, B}, {C}])
        assert tracks[A].rivals == {B}
        assert tracks[C].rivals == frozenset()

    def test_merge_joins_histories(self) -> None:
        tracks = LandmarkTracks(provisional=True)
        for landmark_id in (A, B, C):
            tracks.start(landmark_id)
        tracks.advance([{A}])
        tracks.advance([{B, C}])
        tracks.confirm(B)
        tracks.merge(A, B)
        assert tracks[A].sightings == 2
        assert tracks[A].confirmed
        assert tracks[A].rivals == {C}
        assert tracks[C].rivals == {A}
        assert tracks.provisional == {C}

    def test_merge_counts_an_update_that_saw_both_once(self) -> None:
        """Two sensors took one landmark for two, and later for one."""
        tracks = LandmarkTracks()
        tracks.start(A)
        tracks.start(B)
        tracks.advance([{A}, {B}])
        tracks.advance([{A}, {B}])
        tracks.advance([{A}])
        tracks.advance([{B}])
        tracks.merge(A, B)
        assert tracks[A].sightings == tracks.now == 4

    def test_a_sighting_clears_the_misses(self) -> None:
        tracks = LandmarkTracks()
        tracks.start(A)
        tracks.miss(A)
        assert tracks[A].misses == 1
        tracks.advance([{A}])
        assert tracks[A].misses == 0

    def test_copy_is_independent(self) -> None:
        tracks = LandmarkTracks()
        tracks.start(A)
        twin = tracks.copy()
        twin.advance([{A}])
        twin.forget(A)
        assert (tracks.now, tracks[A].sightings) == (0, 0)


EYE = PointSensor(
    "eye",
    CartesianModel(0.1, 0.1),
    sensing_range=SensingRange(max_range=10.0, field_of_view=math.pi),
)
"""Looks ahead; does not see what is behind the robot."""


def see(
    x: float,
    y: float,
    tag: LandmarkId,
    sensor: PointSensor[Planar, RelativePosition] = EYE,
) -> PointObservation[Planar, RelativePosition]:
    return PointObservation(sensor, RelativePosition(float(x), float(y)), tag)


def standing_robot(
    manager: MapManager, *batches: Sequence[Observation[Planar]]
) -> EkfSlam[Planar, Odometry]:
    """An EKF that has not moved, after some updates."""
    slam = EkfSlam(OdometryMotionModel(), KnownCorrespondence(), map_manager=manager)
    for batch in batches:
        slam.update(batch)
    return slam


class TestMerging:
    def test_merges_into_the_better_known_landmark(self) -> None:
        slam = standing_robot(
            MahalanobisMerging(), [see(5, 0, B)], [see(5, 0, B)], [see(5.1, 0, A)]
        )
        assert set(slam.landmark_ids()) == {B}
        assert slam.track(B).sightings == 3

    def test_keeps_landmarks_seen_side_by_side(self) -> None:
        slam = standing_robot(MahalanobisMerging(), [see(5, 0, A), see(5.1, 0, B)])
        assert set(slam.landmark_ids()) == {A, B}

    def test_merges_what_two_sensors_took_for_two_landmarks(self) -> None:
        second = PointSensor("second", CartesianModel(0.1, 0.1))
        slam = standing_robot(
            MahalanobisMerging(), [see(5, 0, A), see(5.1, 0, B, second)]
        )
        assert set(slam.landmark_ids()) == {A}

    def test_keeps_landmarks_that_are_apart(self) -> None:
        slam = standing_robot(MahalanobisMerging(), [see(5, 0, A)], [see(6, 0, B)])
        assert set(slam.landmark_ids()) == {A, B}

    def test_merges_a_whole_cluster(self) -> None:
        slam = standing_robot(
            MahalanobisMerging(), [see(5, 0, A)], [see(5.1, 0, B)], [see(5, 0.1, C)]
        )
        assert len(slam.landmark_ids()) == 1

    @pytest.mark.parametrize("confidence", [0.0, 1.0])
    def test_rejects_a_confidence_that_is_no_probability(
        self, confidence: float
    ) -> None:
        with pytest.raises(ValueError):
            MahalanobisMerging(confidence)


class TestLifeCycle:
    def test_nothing_is_provisional_by_default(self) -> None:
        slam = EkfSlam(OdometryMotionModel(), KnownCorrespondence())
        slam.update([see(5, 0, A)])
        assert slam.estimate().provisional == frozenset()
        assert set(slam.estimate().confirmed().landmarks) == {A}

    def test_two_sensors_in_one_update_do_not_confirm(self) -> None:
        second = PointSensor("second", CartesianModel(0.1, 0.1))
        manager = ManagerSequence(MahalanobisMerging(), Confirmation(2))
        slam = standing_robot(manager, [see(5, 0, A), see(5.1, 0, B, second)])
        assert slam.estimate().provisional == {A}
        slam.update([see(5, 0, A)])
        assert slam.estimate().provisional == frozenset()

    def test_confirmed_after_enough_updates(self) -> None:
        slam = standing_robot(Confirmation(2), [see(5, 0, A), see(5, 3, B)])
        assert slam.estimate().provisional == {A, B}
        assert slam.estimate().confirmed().landmarks == {}
        slam.update([see(5, 0, A)])
        estimate = slam.estimate()
        assert estimate.provisional == {B}
        assert set(estimate.landmarks) == {A, B}
        assert set(estimate.confirmed().landmarks) == {A}

    def test_sparse_pruning_drops_the_unconfirmed(self) -> None:
        manager = ManagerSequence(Confirmation(2), SparsePruning(within=3))
        again = [see(5, 0, A)]
        slam = standing_robot(manager, [see(5, 0, A), see(5, 3, B)], again, again)
        assert set(slam.landmark_ids()) == {A, B}
        slam.update(again)
        assert set(slam.landmark_ids()) == {A}


class TestUnseenPruning:
    FIRST = (see(5, 0, A), see(5, 3, B))
    AGAIN = (see(5, 0, A),)

    def test_drops_what_is_missed_in_plain_view(self) -> None:
        slam = standing_robot(UnseenPruning(2), self.FIRST, self.AGAIN)
        assert slam.track(B).misses == 1
        slam.update(self.AGAIN)
        assert set(slam.landmark_ids()) == {A}

    def test_what_is_out_of_view_is_not_missed(self) -> None:
        slam = standing_robot(UnseenPruning(1), self.FIRST)
        slam.predict(Odometry(0.0, 0.0, math.radians(-80.0)))
        slam.update([see(0.87, 4.92, A)])
        assert set(slam.landmark_ids()) == {A, B}

    def test_the_edge_of_the_view_proves_nothing(self) -> None:
        """At 9.95 m of 10 m the landmark is in view, but only just."""
        slam = standing_robot(
            UnseenPruning(1), [see(5, 0, A), see(9.95, 0, B)], self.AGAIN
        )
        assert set(slam.landmark_ids()) == {A, B}

    def test_a_silent_sensor_proves_nothing(self) -> None:
        slam = standing_robot(UnseenPruning(1), self.FIRST, [], [])
        assert set(slam.landmark_ids()) == {A, B}

    def test_confirmed_landmarks_have_their_own_patience(self) -> None:
        lenient = ManagerSequence(Confirmation(1), UnseenPruning(1))
        strict = ManagerSequence(Confirmation(1), UnseenPruning(1, 2))
        batches = (self.FIRST, self.AGAIN, self.AGAIN)
        assert set(standing_robot(lenient, *batches).landmark_ids()) == {A, B}
        assert set(standing_robot(strict, *batches).landmark_ids()) == {A}


class TestLateMotionProposal:
    """Odometry is off by 30 cm, and the sensor is far more precise than that."""

    def associate(self, proposal: PoseProposal) -> int:
        model = OdometryMotionModel(translation_noise=0.3)
        rng = np.random.default_rng(0)
        associator = NearestNeighbor()
        matched = 0
        for _ in range(50):
            particle = Particle(SE2[WorldFrame, BodyFrame].identity())
            particle.adopt(surveyed(PLANE, 0.01, A))
            proposal.predict(particle, model, Odometry(1.0, 0.0, 0.0), rng)
            true = SE2[WorldFrame, BodyFrame](1.3, 0.0, 0.0)
            reading = PLANE.sensor.observe(true, PLANE.landmark, None, rng)
            assert reading is not None
            proposal.update(particle, [reading], associator, rng)
            matched += set(particle.landmark_ids()) == {A}
            assert not np.any(particle.pose_covariance)
        return matched

    def test_gates_allow_for_the_motion_noise(self) -> None:
        assert self.associate(LateMotionProposal()) == 50
        assert self.associate(MotionProposal()) < 45


def test_shared_drift_widens_the_gates_by_the_spread_of_the_particles() -> None:
    """Two equally likely poses, 2 m apart along x: a variance of 1 m² each way."""
    particles = [Particle(SE2[WorldFrame, BodyFrame](x, 0.0, 0.0)) for x in (-1.0, 1.0)]
    for particle in particles:
        particle.adopt(surveyed(PLANE, 0.1, A))
    # Seen from the first particle, the landmark is 1.5 m further along x than it is.
    reading = see(6.5, 5.0, A)
    weights = Vector([0.5, 0.5])
    strict = OwnUncertainty().associator(NearestNeighbor(), particles, weights)
    lenient = SharedDrift().associator(NearestNeighbor(), particles, weights)
    assert strict.associate([reading], particles[0]) != [Matched(A)]
    assert lenient.associate([reading], particles[0]) == [Matched(A)]
    assert not np.any(particles[0].pose_covariance)
