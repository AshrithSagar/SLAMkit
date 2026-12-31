"""Solving a pose graph for its rotations first."""

import math

import numpy as np
import pytest

from slamkit.core import BodyFrame, Matrix, Planar, Space, Spatial, Vector, WorldFrame
from slamkit.estimation.graph import (
    BetweenFactor,
    ChordalRelaxation,
    FactorGraph,
    GaussNewton,
    LevenbergMarquardt,
    PoseKey,
    PosePriorFactor,
    SpanningTree,
    Values,
)
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.geometry import (
    SE2,
    SE3,
    SO3,
    Geometry,
    PlanarGeometry,
    Pose,
    SpatialGeometry,
)
from slamkit.probability import Covariance, GaussianNoise

ROOT = PoseKey(0)


class Loops[S: Space]:
    """Poses along a closed path, each linked to the next and to one across."""

    def __init__(
        self,
        poses: list[Pose[S, WorldFrame, BodyFrame]],
        covariance: Matrix,
        scale: float,
        seed: int = 0,
    ) -> None:
        """The noise drawn is ``scale`` times what the edges say it is."""
        rng = np.random.default_rng(seed)
        count = len(poses)
        self.poses = poses
        self.edges: list[BetweenFactor[S]] = []
        for i in range(count):
            for j in {(i + 1) % count, (i + count // 2) % count}:
                noise = rng.multivariate_normal(np.zeros(len(covariance)), covariance)
                measured = poses[i].between(poses[j]).oplus(Vector(scale * noise))
                self.edges.append(
                    BetweenFactor(
                        PoseKey(i), PoseKey(j), measured, GaussianNoise(covariance)
                    )
                )

    @property
    def graph(self) -> FactorGraph[S]:
        firm = GaussianNoise(Matrix(1e-6 * np.eye(self.poses[0].DOF)))
        return FactorGraph([PosePriorFactor(ROOT, self.poses[0], firm), *self.edges])

    @staticmethod
    def planar(scale: float, count: int = 20) -> Loops[Planar]:
        turn = 2.0 * math.pi / count
        poses: list[Pose[Planar, WorldFrame, BodyFrame]] = [
            SE2[WorldFrame, BodyFrame](5.0 * math.cos(a), 5.0 * math.sin(a), a + 2.0)
            for a in (turn * i for i in range(count))
        ]
        return Loops(poses, Covariance.diagonal(0.1, 0.05, 0.1), scale)

    @staticmethod
    def spatial(scale: float, count: int = 20) -> Loops[Spatial]:
        rng = np.random.default_rng(1)
        poses: list[Pose[Spatial, WorldFrame, BodyFrame]] = [
            SE3[WorldFrame, BodyFrame].exp(Vector(rng.normal(0.0, 1.5, 6)))
            for _ in range(count)
        ]
        spread = Covariance.diagonal(0.1, 0.05, 0.1, 0.1, 0.05, 0.1)
        return Loops(poses, spread, scale)


def assert_exact_without_noise[S: Space](loops: Loops[S]) -> None:
    values = ChordalRelaxation().initialize(loops.edges, ROOT, loops.poses[0])
    assert len(values) == len(loops.poses)
    for i, pose in enumerate(loops.poses):
        assert np.allclose(values[PoseKey(i)].ominus(pose), 0.0, atol=1e-8)


def assert_better_start[S: Space](loops: Loops[S]) -> None:
    """Nearer to the optimum than the spanning tree, and leading to the same one."""
    graph, pose = loops.graph, loops.poses[0]
    chained = SpanningTree().initialize(loops.edges, ROOT, pose)
    relaxed = ChordalRelaxation().initialize(loops.edges, ROOT, pose)
    optimum = LevenbergMarquardt().optimize(graph, chained)
    assert graph.error(relaxed) < 0.2 * graph.error(chained)
    result = GaussNewton().optimize(graph, relaxed)
    assert result.iterations <= optimum.iterations
    assert result.final_error == pytest.approx(optimum.final_error, rel=1e-6)


class TestChordalRelaxation:
    def test_is_exact_without_noise(self) -> None:
        assert_exact_without_noise(Loops.planar(scale=0.0))
        assert_exact_without_noise(Loops.spatial(scale=0.0))

    def test_is_a_better_start_than_the_spanning_tree(self) -> None:
        assert_better_start(Loops.planar(scale=1.0))
        assert_better_start(Loops.spatial(scale=1.0))

    def test_solves_the_two_least_squares_problems(self) -> None:
        """Against ``lstsq`` on matrices written out by hand."""
        loops = Loops.planar(scale=1.0, count=6)
        values = ChordalRelaxation().initialize(loops.edges, ROOT, loops.poses[0])
        n = len(loops.poses)
        rows: list[Matrix] = []
        for edge in loops.edges:
            # Rᵀ of every pose, stacked, so that the unknown is one tall matrix.
            row = np.zeros((2, 2 * n))
            i, j = 2 * edge.first.index, 2 * edge.second.index
            row[:, i : i + 2] = edge.measured.rotation.T
            row[:, j : j + 2] = -np.eye(2)
            rows.append(Matrix(row))
        system, known = np.vstack(rows), loops.poses[0].rotation.T
        free = np.linalg.lstsq(system[:, 2:], -system[:, :2] @ known)[0]
        for i in range(1, n):
            u, _, vt = np.linalg.svd(free[2 * i - 2 : 2 * i].T)
            assert np.allclose(values[PoseKey(i)].rotation, u @ vt)

    def test_precise_edges_count_for_more(self) -> None:
        """Two edges between the same poses that disagree about the turn."""
        edges = [
            BetweenFactor[Planar](
                ROOT,
                PoseKey(1),
                SE2[BodyFrame, BodyFrame](x, 0.0, turn),
                GaussianNoise.from_standard_deviations(std, std, std),
            )
            for x, turn, std in ((1.0, 0.0, 0.01), (2.0, 0.5, 0.1))
        ]
        values = ChordalRelaxation().initialize(edges, ROOT, SE2())
        pose = SE2.of(values[PoseKey(1)])
        assert pose.x == pytest.approx(1.0 + 1.0 / 101.0)
        # The average of the two matrices, not of the two angles.
        average = math.atan2(math.sin(0.5), 100.0 + math.cos(0.5))
        assert pose.theta == pytest.approx(average)

    def test_solvers_agree(self) -> None:
        loops = Loops.spatial(scale=1.0)
        dense, sparse = (
            initializer.initialize(loops.edges, ROOT, loops.poses[0])
            for initializer in (ChordalRelaxation(), ChordalRelaxation(SparseSolver()))
        )
        for key, pose in dense.poses.items():
            assert np.allclose(sparse[key].ominus(pose), 0.0, atol=1e-8)

    def test_root_need_not_come_first(self) -> None:
        loops = Loops.spatial(scale=0.0)
        values = ChordalRelaxation().initialize(loops.edges, PoseKey(7), loops.poses[7])
        assert np.allclose(values[ROOT].ominus(loops.poses[0]), 0.0, atol=1e-8)

    def test_without_edges_there_is_only_the_root(self) -> None:
        values: Values[Planar] = ChordalRelaxation().initialize([], ROOT, SE2())
        assert list(values) == [ROOT]

    def test_unreachable_poses_are_an_error(self) -> None:
        edges = Loops.planar(scale=0.0).edges
        with pytest.raises(ValueError, match="20 poses are not connected to x99"):
            ChordalRelaxation().initialize(edges, PoseKey(99), SE2())


class TestGeometry:
    @pytest.mark.parametrize("angle", [0.0, 1e-9, 1.0, 3.0, math.pi - 1e-9, math.pi])
    def test_rotation_from_its_matrix(self, angle: float) -> None:
        for axis in (*np.eye(3), np.array([0.6, -0.48, 0.64])):
            rotation = SO3[WorldFrame, BodyFrame].exp(Vector(angle * axis))
            again = SO3[WorldFrame, BodyFrame].from_matrix(rotation.matrix)
            assert np.allclose(again.matrix, rotation.matrix, atol=1e-12)
            assert np.allclose(again.ominus(rotation), 0.0, atol=1e-7)

    def test_pose_from_its_parts(self) -> None:
        planar = SE2[WorldFrame, BodyFrame](1.0, -2.0, 2.5)
        spatial = SE3[WorldFrame, BodyFrame].exp(Vector([1, 2, 3, 0.5, -2.0, 1.0]))
        flat: SE2[WorldFrame, BodyFrame] = PlanarGeometry().pose(
            planar.rotation, planar.translation
        )
        assert np.allclose(flat.ominus(planar), 0.0)
        solid: SE3[WorldFrame, BodyFrame] = SpatialGeometry().pose(
            spatial.rotation, spatial.translation
        )
        assert np.allclose(solid.ominus(spatial), 0.0)

    @pytest.mark.parametrize("n", [2, 3])
    def test_nearest_rotation(self, n: int) -> None:
        """A rotation, and no small turn of it is nearer to the matrix. Half of these
        matrices are nearer to a reflection."""
        rng = np.random.default_rng(n)
        for _ in range(50):
            matrix = Matrix(rng.normal(size=(n, n)))
            nearest = Geometry[Space].nearest_rotation(matrix)
            assert np.allclose(nearest @ nearest.T, np.eye(n))
            assert np.linalg.det(nearest) == pytest.approx(1.0)
            distance = np.linalg.norm(nearest - matrix)
            for _ in range(20):
                generator = rng.normal(size=(n, n))
                skew = 0.01 * (generator - generator.T)
                turned = nearest @ (np.eye(n) + skew + skew @ skew / 2.0)
                assert np.linalg.norm(turned - matrix) > distance - 1e-6
