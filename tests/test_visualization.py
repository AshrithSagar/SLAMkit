"""Recording beliefs, and describing them as scenes and figures. All of it is plain
data: nothing here needs a plotting library."""

# pyright: reportUnnecessaryTypeIgnoreComment=true

import math
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
from recorded_runs import LANDMARKS, MOTION, STEPS, drive

from slamkit.association import KnownCorrespondence
from slamkit.core import BodyFrame, Matrix, Planar, Vector, WorldFrame
from slamkit.estimation import EkfSlam, FastSlam, GraphSlam
from slamkit.geometry import SE2, SE3, SO3, Point2, Point3
from slamkit.motion import Odometry
from slamkit.pipeline import Dataset
from slamkit.visualization import (
    BeliefRecorder,
    Bounds,
    Cloud,
    Ellipsoid,
    EstimateSource,
    GaussianSource,
    GraphSource,
    Links,
    Markers,
    OrbitView,
    ParticleSource,
    Path,
    Recording,
    Region,
    Robot,
    Role,
    Scene,
    Theme,
    TopView,
    View,
)


@pytest.fixture(scope="module")
def plane() -> Dataset[Planar, Odometry]:
    return drive()


@pytest.fixture(scope="module")
def ekf(plane: Dataset[Planar, Odometry]) -> Recording[Planar]:
    source = GaussianSource(EkfSlam(MOTION, KnownCorrespondence()))
    return BeliefRecorder[Planar, Odometry].record(source, plane)


def test_plotting_libraries_are_not_imported() -> None:
    code = (
        "import sys, slamkit, slamkit.visualization, slamkit.visualization.figures, "
        "slamkit.visualization.rendering\n"
        "print({'matplotlib', 'plotly', 'PIL'} & set(sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "set()"


class TestEllipsoid:
    @pytest.mark.parametrize("dim", [2, 3])
    @pytest.mark.parametrize("confidence", [0.5, 0.95])
    def test_holds_the_stated_probability(self, dim: int, confidence: float) -> None:
        rng = np.random.default_rng(0)
        root = rng.normal(size=(dim, dim))
        covariance = Matrix(root @ root.T)
        region = Ellipsoid.of(Vector(np.zeros(dim)), covariance, confidence)
        samples = rng.multivariate_normal(np.zeros(dim), covariance, size=20_000)
        squared = np.sum(samples * np.linalg.solve(covariance, samples.T).T, axis=1)
        inside = float(np.mean(squared <= region.scale**2))
        assert inside == pytest.approx(confidence, abs=0.015)

    @pytest.mark.parametrize("dim", [2, 3])
    def test_rings_lie_on_the_surface(self, dim: int) -> None:
        covariance = Matrix(np.diag([4.0, 1.0, 0.25][:dim]))
        region = Ellipsoid.of(Vector(np.ones(dim)), covariance, 0.95)
        rings = region.rings()
        assert len(rings) == dim * (dim - 1) // 2
        for ring in rings:
            offsets = ring - region.center
            squared = np.sum(offsets * np.linalg.solve(covariance, offsets.T).T, axis=1)
            np.testing.assert_allclose(squared, region.scale**2)

    def test_the_projection_is_the_outline(self) -> None:
        """No surface point falls outside it, and some reach it."""
        rng = np.random.default_rng(1)
        root = rng.normal(size=(3, 3))
        region = Ellipsoid.of(Vector([1.0, 2.0, 3.0]), Matrix(root @ root.T), 0.9)
        basis = OrbitView().basis
        directions = rng.normal(size=(20_000, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        surface = directions @ region.semi_axes().T + region.center
        shadow = region.project(basis)
        offsets = surface @ basis.T - shadow.center
        squared = np.sum(
            offsets * np.linalg.solve(shadow.covariance, offsets.T).T, axis=1
        )
        assert float(squared.max()) == pytest.approx(shadow.scale**2, rel=1e-3)
        assert float(squared.max()) <= shadow.scale**2 * (1.0 + 1e-9)


class TestElements:
    def test_a_pose_region_is_turned_into_the_world(self) -> None:
        """Uncertain straight ahead, facing +y: uncertain along y."""
        pose = SE2[WorldFrame, BodyFrame](1.0, 2.0, math.pi / 2.0)
        covariance = Matrix(np.diag([4.0, 1.0, 0.1]))
        region = Region[Planar].of_position(Role.ESTIMATE, pose, covariance, 0.95)
        np.testing.assert_allclose(region.covariance, np.diag([1.0, 4.0]), atol=1e-12)

    def test_the_robot_points_forward(self) -> None:
        flat = Robot(Role.ESTIMATE, SE2[WorldFrame, BodyFrame](0.0, 0.0, math.pi / 2))
        (face,) = flat.faces(1.0)
        assert int(np.argmax(face[:, 1])) == 0
        level = SO3[WorldFrame, BodyFrame].exp(Vector([0.0, 0.0, 0.0]))
        solid = Robot(Role.ESTIMATE, SE3[WorldFrame, BodyFrame](0.0, 0.0, 0.0, level))
        dart, fin = solid.faces(1.0)
        assert dart.shape == (4, 3)
        assert float(fin[:, 2].max()) > 0.0

    def test_mismatched_lengths_are_rejected(self) -> None:
        points = (Point2[WorldFrame](0.0, 0.0),)
        with pytest.raises(ValueError, match="one name per point"):
            Markers(Role.LANDMARK, points, ("a", "b"))
        with pytest.raises(ValueError, match="one weight per point"):
            Cloud(Role.HYPOTHESIS, points, Vector([0.5, 0.5]))


class TestViews:
    def test_the_page_is_orthonormal(self) -> None:
        view = OrbitView(0.3, 0.7)
        np.testing.assert_allclose(view.basis @ view.basis.T, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(view.basis @ view.toward_viewer, 0.0, atol=1e-12)

    @pytest.mark.parametrize("azimuth", [-2.5, -1.0, 0.5, 2.0])
    def test_the_floor_is_under_everything(self, azimuth: float) -> None:
        bounds = Bounds(Vector([-7.0, 1.0, 2.0]), Vector([12.0, 9.0, 8.0]))
        floor = OrbitView(azimuth).floor(bounds)
        grid = np.concatenate(floor.lines)
        assert floor.height < 2.0
        assert np.all(grid[:, :2].min(axis=0) <= bounds.low[:2])
        assert np.all(grid[:, :2].max(axis=0) >= bounds.high[:2])
        np.testing.assert_allclose(floor.beneath(bounds.corners())[:, 2], floor.height)

    def test_the_plane_needs_no_floor(self) -> None:
        view: View[Planar] = TopView()
        assert view.floor(Bounds(Vector([0.0, 0.0]), Vector([1.0, 1.0]))) is None

    def test_a_page_is_no_larger_than_its_scene(self) -> None:
        ends = (Point3[WorldFrame](0.0, 0.0, 0.0), Point3[WorldFrame](4.0, 4.0, 4.0))
        scene = Scene((Path(Role.TRUTH, ends),), OrbitView())
        assert scene.outline().shape == (2, 3)
        fixed = Scene(scene.elements, scene.view, bounds=scene.extent)
        assert fixed.outline().shape == (8, 3)

    def test_bounds(self) -> None:
        bounds = Bounds.around([Matrix([[0.0, 1.0]]), Matrix([[4.0, -1.0]])])
        assert bounds.size.tolist() == [4.0, 2.0]
        assert bounds.padded(0.25).low.tolist() == [-1.0, -2.0]
        assert bounds.corners().shape == (4, 2)
        with pytest.raises(ValueError, match="nothing"):
            Bounds.around([])


class TestRecording:
    def test_keeps_every_moment(
        self, plane: Dataset[Planar, Odometry], ekf: Recording[Planar]
    ) -> None:
        assert [moment.step for moment in ekf] == list(range(STEPS + 1))
        assert ekf.at(5).observations == plane.steps[4].observations
        assert ekf.final.belief.pose == ekf.result.final.pose
        assert len(ekf.path_until(5).points) == 6

    def test_beliefs_do_not_change_afterwards(self, ekf: Recording[Planar]) -> None:
        """The estimator mutates its state in place; snapshots must not follow."""
        for moment, estimate in zip(ekf.moments[1:], ekf.result.estimates, strict=True):
            assert moment.belief.pose == estimate.pose
            assert moment.belief.pose_covariance is not None
            assert estimate.pose_covariance is not None
            np.testing.assert_array_equal(
                moment.belief.pose_covariance, estimate.pose_covariance
            )

    def test_thinning_keeps_the_ends(self, plane: Dataset[Planar, Odometry]) -> None:
        source = EstimateSource(EkfSlam(MOTION, KnownCorrespondence()))
        recording = BeliefRecorder[Planar, Odometry].record(source, plane, every=5)
        assert [moment.step for moment in recording] == [0, 5, 10, STEPS]
        assert recording.at(9).step == 5
        with pytest.raises(ValueError, match="at least 1"):
            BeliefRecorder(source, every=0)

    def test_rays_reach_what_was_seen(self, ekf: Recording[Planar]) -> None:
        moment = ekf.final
        rays = moment.rays().links
        assert len(rays) == LANDMARKS
        for ray, observation in zip(rays, moment.observations, strict=True):
            assert observation.tag is not None
            assert ray.end.distance_to(moment.belief.landmarks[observation.tag]) < 1.0


class TestBeliefs:
    def test_gaussian(self, ekf: Recording[Planar]) -> None:
        belief = ekf.final.belief
        elements = belief.elements()
        regions = [e for e in elements if isinstance(e, Region)]
        assert len(regions) == LANDMARKS + 1  # and the robot
        assert {region.confidence for region in regions} == {0.95}
        assert belief.pose_covariance is not None
        variance = float(np.trace(belief.pose_covariance[:2, :2]))
        assert belief.position_deviation == pytest.approx(math.sqrt(variance))

    def test_unknown_uncertainty_is_not_invented(self) -> None:
        source = EstimateSource(GraphSlam(MOTION, KnownCorrespondence()))
        belief = source.snapshot()
        assert math.isnan(belief.position_deviation)
        assert math.isnan(belief.map_deviation)
        assert not [e for e in belief.elements() if isinstance(e, Region)]

    def test_particles(self, plane: Dataset[Planar, Odometry]) -> None:
        slam = FastSlam(MOTION, KnownCorrespondence(), np.random.default_rng(0), 7)
        source = ParticleSource(slam)
        BeliefRecorder[Planar, Odometry].record(source, plane)
        belief = source.snapshot()
        landmarks, poses = (e for e in belief.elements() if isinstance(e, Cloud))
        assert len(poses.points) == 7
        assert len(landmarks.points) == 7 * LANDMARKS
        assert float(belief.weights.sum()) == pytest.approx(1.0)
        assert belief.effective_size == pytest.approx(slam.effective_sample_size())
        # The particles' disagreement comes on top of what each is unsure about.
        for lid, covariance in belief.landmark_covariances.items():
            own = [
                float(w) * p.landmarks[lid].covariance
                for p, w in zip(slam.particles, slam.weights(), strict=True)
            ]
            least = sum(float(np.trace(c)) for c in own)
            assert float(np.trace(covariance)) >= least * (1.0 - 1e-9)

    def test_graph_constraints_relax(self, plane: Dataset[Planar, Odometry]) -> None:
        slam = GraphSlam(MOTION, KnownCorrespondence(), optimize_every=0)
        source = GraphSource(slam, covariances=True)
        BeliefRecorder[Planar, Odometry].record(source, plane, every=STEPS)
        before = source.snapshot()
        slam.optimize()
        after = source.snapshot()
        for belief in (before, after):
            links = [e for e in belief.structure() if isinstance(e, Links)]
            # Every factor is drawn once, except the prior, which connects nothing.
            assert sum(len(e.links) for e in links) == len(slam.graph) - 1
            assert len(belief.trajectory) == STEPS + 1
        assert after.error < before.error
        assert len(after.strained_constraints) < len(before.strained_constraints)

    def test_graph_has_no_covariances_until_it_is_solved(
        self, plane: Dataset[Planar, Odometry]
    ) -> None:
        """Its marginals would be of the solution, drawn around values that are not."""
        slam = GraphSlam(
            MOTION, KnownCorrespondence(), optimize_every=0, report_covariance=True
        )
        source = GraphSource(slam, covariances=True)
        BeliefRecorder[Planar, Odometry].record(source, plane, every=STEPS)
        stale = source.snapshot()
        assert slam.estimate().pose_covariance is None
        assert stale.pose_covariance is None
        assert stale.landmark_covariances == {}
        assert not any(isinstance(e, Region) for e in stale.elements())

        slam.optimize()
        solved = source.snapshot()
        assert solved.pose_covariance is not None
        assert len(solved.landmark_covariances) == LANDMARKS


@pytest.mark.parametrize("theme", [Theme.light(), Theme.dark()], ids=lambda t: t.name)
def test_themes_style_every_role(theme: Theme) -> None:
    assert set(theme.styles) == set(Role)


if TYPE_CHECKING:

    def spaces_do_not_mix() -> None:
        flat = Path(Role.TRUTH, (Point2[WorldFrame](0.0, 0.0),))
        solid = Path(Role.TRUTH, (Point3[WorldFrame](0.0, 0.0, 0.0),))
        Scene((flat,), TopView())
        Scene((solid,), OrbitView())
        Scene[Planar]((solid,), TopView())  # type: ignore[arg-type]
