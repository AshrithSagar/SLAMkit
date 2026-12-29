import math
from pathlib import Path

import numpy as np
import pytest

from slamkit.core import (
    BodyFrame,
    LandmarkId,
    Planar,
    Space,
    Spatial,
    Vector,
    WorldFrame,
)
from slamkit.datasets import (
    G2oFile,
    PlanarG2oFormat,
    PoseGraph,
    SpatialG2oFormat,
)
from slamkit.estimation.graph import (
    BetweenFactor,
    LandmarkKey,
    LevenbergMarquardt,
    PoseKey,
    PosePriorFactor,
)
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.geometry import SE2, SE3

# Everything below is synthetic: hand-made graphs in the g2o format, not data.
HALF = math.sqrt(0.5)


def upper(matrix: np.ndarray) -> str:
    return " ".join(repr(float(v)) for v in matrix[np.triu_indices(len(matrix))])


def information(dof: int) -> np.ndarray:
    """Positive definite with every entry distinct, to catch ordering mistakes."""
    root = np.random.default_rng(1).normal(size=(dof, dof))
    return root @ root.T + dof * np.eye(dof)


def square_2d(directory: Path) -> Path:
    """Four unit sides and a loop closure, started from a drifted estimate."""
    omega = upper(np.diag([100.0, 100.0, 400.0]))
    quarter = math.pi / 2
    lines = [
        "# synthetic",
        "VERTEX_SE2 0 0 0 0",
        f"VERTEX_SE2 1 1.1 0.1 {quarter + 0.1}",
        f"VERTEX_SE2 2 1.2 1.2 {math.pi + 0.2}",
        f"VERTEX_SE2 3 0.1 1.3 {-quarter + 0.2}",
    ]
    lines += [f"EDGE_SE2 {i} {(i + 1) % 4} 1 0 {quarter} {omega}" for i in (0, 1, 2, 3)]
    path = directory / "square.g2o"
    path.write_text("\n".join(lines) + "\n")
    return path


def two_poses_3d(directory: Path, omega: np.ndarray) -> Path:
    path = directory / "pair.g2o"
    path.write_text(
        "VERTEX_SE3:QUAT 0 0 0 0 0 0 0 1\n"
        f"VERTEX_SE3:QUAT 1 1 2 3 0 0 {HALF} {HALF}\n"
        f"EDGE_SE3:QUAT 0 1 1 2 3 0 0 {HALF} {HALF} {upper(omega)}\n"
        "FIX 0\n"
    )
    return path


class TestReading:
    def test_planar_loop_is_closed(self, tmp_path: Path) -> None:
        pose_graph = G2oFile(PlanarG2oFormat()).read(square_2d(tmp_path))
        assert len(pose_graph.values) == 4
        assert len(pose_graph.graph) == 5  # four edges and the anchor
        result = LevenbergMarquardt(solver=SparseSolver()).optimize(
            pose_graph.graph, pose_graph.values
        )
        assert result.converged
        assert result.final_error < 1e-8
        corner = SE2.of(result.values[PoseKey(2)])
        assert (corner.x, corner.y) == pytest.approx((1.0, 1.0), abs=1e-4)

    def test_quaternion_order_is_x_y_z_w(self, tmp_path: Path) -> None:
        path = two_poses_3d(tmp_path, np.eye(6))
        pose_graph = G2oFile(SpatialG2oFormat()).read(path)
        pose = SE3.of(pose_graph.values[PoseKey(1)])
        assert (pose.x, pose.y, pose.z) == (1.0, 2.0, 3.0)
        # A quarter turn about +z takes x to y.
        assert np.allclose(pose.rotation @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        assert pose_graph.graph.error(pose_graph.values) == pytest.approx(0.0)

    def test_detects_the_space(self, tmp_path: Path) -> None:
        planar = G2oFile.detect_format(square_2d(tmp_path))
        spatial = G2oFile.detect_format(two_poses_3d(tmp_path, np.eye(6)))
        assert isinstance(planar, PlanarG2oFormat)
        assert isinstance(spatial, SpatialG2oFormat)

    def test_lowest_vertex_is_fixed_without_fix(self, tmp_path: Path) -> None:
        pose_graph = G2oFile(PlanarG2oFormat()).read(square_2d(tmp_path))
        priors = [f for f in pose_graph.graph if isinstance(f, PosePriorFactor)]
        assert [f.keys for f in priors] == [(PoseKey(0),)]

    @pytest.mark.parametrize(
        ("fixed_std", "moved"), [(1e-3, 0.1 / 3.0), (1e-5, 0.1 * 1e-4)]
    )
    def test_fixed_vertices_yield_to_an_edge_as_precise_as_they_are(
        self, tmp_path: Path, fixed_std: float, moved: float
    ) -> None:
        """Two vertices are fixed 1 m apart, and an edge of 1 mm says 1.1 m. All
        three are springs, and share the 0.1 m between them."""
        path = tmp_path / "pair.g2o"
        path.write_text(
            "VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 1 0 0\nFIX 0 1\n"
            f"EDGE_SE2 0 1 1.1 0 0 {upper(np.diag([1e6, 1e6, 1e6]))}\n"
        )
        pose_graph = G2oFile(PlanarG2oFormat(), fixed_std).read(path)
        result = LevenbergMarquardt().optimize(pose_graph.graph, pose_graph.values)
        first, second = (SE2.of(result.values[PoseKey(i)]) for i in (0, 1))
        assert -first.x == pytest.approx(moved, rel=1e-3)
        assert second.x - 1.0 == pytest.approx(moved, rel=1e-3)


class TestEdgesOnly:
    """Several published graphs have no vertices."""

    def test_poses_come_from_the_edges(self, tmp_path: Path) -> None:
        source = square_2d(tmp_path)
        path = tmp_path / "edges.g2o"
        lines = source.read_text().splitlines()
        path.write_text("\n".join(x for x in lines if x.startswith("EDGE")) + "\n")

        file_format = G2oFile.detect_format(path)
        assert isinstance(file_format, PlanarG2oFormat)
        pose_graph = G2oFile(file_format).read(path)
        assert len(pose_graph.values) == 4
        assert len(pose_graph.graph) == 5  # four edges and the anchor
        # The edges agree with each other, so chaining them already solves it.
        assert pose_graph.graph.error(pose_graph.values) == pytest.approx(0.0)
        corner = SE2.of(pose_graph.values[PoseKey(2)])
        assert (corner.x, corner.y) == pytest.approx((1.0, 1.0))

    def test_in_space(self, tmp_path: Path) -> None:
        source = two_poses_3d(tmp_path, np.eye(6))
        path = tmp_path / "edges.g2o"
        lines = source.read_text().splitlines()
        path.write_text("\n".join(x for x in lines if x.startswith("EDGE")) + "\n")

        file_format = G2oFile.detect_format(path)
        assert isinstance(file_format, SpatialG2oFormat)
        pose = SE3.of(G2oFile(file_format).read(path).values[PoseKey(1)])
        assert (pose.x, pose.y, pose.z) == pytest.approx((1.0, 2.0, 3.0))

    def test_edges_that_do_not_connect_are_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "apart.g2o"
        omega = upper(np.eye(3))
        path.write_text(f"EDGE_SE2 0 1 1 0 0 {omega}\nEDGE_SE2 5 6 1 0 0 {omega}\n")
        with pytest.raises(ValueError, match=r"apart\.g2o: 2 poses .* such as x5"):
            G2oFile(PlanarG2oFormat()).read(path)


class TestErrorConvention:
    """``factor.error`` must agree, to first order, with g2o's own ``½ eᵀ Ω e``."""

    def test_spatial(self, tmp_path: Path) -> None:
        omega = information(6)
        pose_graph = G2oFile(SpatialG2oFormat()).read(two_poses_3d(tmp_path, omega))
        (edge,) = [f for f in pose_graph.graph if isinstance(f, BetweenFactor)]
        values = pose_graph.values
        delta = Vector(1e-4 * np.array([1.0, -2.0, 3.0, -1.0, 2.0, 1.5]))
        moved = values.retract({PoseKey(1): delta})

        # g2o: e = (t, qx, qy, qz) of E = Z⁻¹ Xi⁻¹ Xj.
        error = SE3.of(
            edge.measured.between(moved[PoseKey(0)].between(moved[PoseKey(1)]))
        )
        q = error.orientation
        e = np.array([error.x, error.y, error.z, q.x, q.y, q.z])
        assert edge.error(moved) == pytest.approx(0.5 * e @ omega @ e, rel=1e-3)

    def test_planar(self, tmp_path: Path) -> None:
        omega = information(3)
        path = tmp_path / "pair.g2o"
        path.write_text(
            "VERTEX_SE2 0 1 1 0.5\nVERTEX_SE2 1 0 0 0\n"
            f"EDGE_SE2 0 1 0.3 -0.2 0.4 {upper(omega)}\n"
        )
        pose_graph = G2oFile(PlanarG2oFormat()).read(path)
        (edge,) = [f for f in pose_graph.graph if isinstance(f, BetweenFactor)]
        x0 = pose_graph.values[PoseKey(0)]
        close = x0 @ SE2[BodyFrame, BodyFrame].of(edge.measured)
        values = pose_graph.values.copy()
        nudge = Vector(1e-4 * np.array([1.0, -2.0, 1.5]))
        values.set_pose(PoseKey(1), close.oplus(nudge))

        error = SE2.of(edge.measured.between(x0.between(values[PoseKey(1)])))
        e = np.array([error.x, error.y, error.theta])
        assert edge.error(values) == pytest.approx(0.5 * e @ omega @ e, rel=1e-3)


class TestWriting:
    @staticmethod
    def round_trip[S: Space](
        file: G2oFile[S], source: Path, target: Path
    ) -> tuple[PoseGraph[S], PoseGraph[S]]:
        original = file.read(source)
        file.write(target, original)
        return original, file.read(target)

    @staticmethod
    def assert_same[S: Space](first: PoseGraph[S], second: PoseGraph[S]) -> None:
        assert set(first.values.poses) == set(second.values.poses)
        for key, pose in first.values.poses.items():
            assert np.allclose(second.values[key].ominus(pose), 0.0)
        for a, b in zip(first.graph, second.graph, strict=True):
            assert type(a) is type(b) and a.keys == b.keys
            assert np.allclose(a.noise.covariance, b.noise.covariance)
            assert a.error(first.values) == pytest.approx(b.error(second.values))

    def test_planar_round_trip(self, tmp_path: Path) -> None:
        file = G2oFile[Planar](PlanarG2oFormat())
        first, second = self.round_trip(file, square_2d(tmp_path), tmp_path / "out.g2o")
        self.assert_same(first, second)

    def test_spatial_round_trip(self, tmp_path: Path) -> None:
        file = G2oFile[Spatial](SpatialG2oFormat())
        source = two_poses_3d(tmp_path, information(6))
        first, second = self.round_trip(file, source, tmp_path / "out.g2o")
        self.assert_same(first, second)

    def test_landmarks_do_not_fit(self, tmp_path: Path) -> None:
        file = G2oFile(PlanarG2oFormat())
        pose_graph = file.read(square_2d(tmp_path))
        landmark = SE2[WorldFrame, BodyFrame]().position
        pose_graph.values.set_landmark(LandmarkKey(LandmarkId(0)), landmark)
        with pytest.raises(ValueError, match="landmarks"):
            file.write(tmp_path / "out.g2o", pose_graph)


class TestMalformedFiles:
    @pytest.mark.parametrize(
        ("body", "message"),
        [
            ("VERTEX_XY 1 0 0", "unsupported record"),
            ("VERTEX_SE2 1 0 0", "expected 5 fields"),
            ("VERTEX_SE2 0 0 0 0", "appears twice"),
            ("VERTEX_SE2 one 0 0 0", "integer vertex id"),
            ("EDGE_SE2 0 7 1 0 0 1 0 0 1 0 1", "unknown vertex 7"),
            ("EDGE_SE2 0 0 1 0 0 0 0 0 0 0 0", "positive definite"),
            ("FIX 9", "unknown vertex 9"),
        ],
    )
    def test_error_names_the_line(
        self, tmp_path: Path, body: str, message: str
    ) -> None:
        path = tmp_path / "bad.g2o"
        path.write_text(f"VERTEX_SE2 0 0 0 0\n{body}\n")
        with pytest.raises(ValueError, match=rf"bad\.g2o:2: .*{message}"):
            G2oFile(PlanarG2oFormat()).read(path)

    def test_empty_file(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.g2o"
        path.write_text("")
        with pytest.raises(ValueError, match="no SE2 or SE3 vertex or edge"):
            G2oFile.detect_format(path)
        with pytest.raises(ValueError, match="no VERTEX_SE2 or EDGE_SE2 records"):
            G2oFile(PlanarG2oFormat()).read(path)
