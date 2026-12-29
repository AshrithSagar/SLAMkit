"""
g2o pose graphs
===============
Reads and writes the text format of g2o, in which the pose-graph benchmarks are
published::

    VERTEX_SE2       id  x y θ
    EDGE_SE2         i j  x y θ              Ω (6 numbers)
    VERTEX_SE3:QUAT  id  x y z qx qy qz qw
    EDGE_SE3:QUAT    i j  x y z qx qy qz qw  Ω (21 numbers)
    FIX              id ...

``Ω`` is the upper triangle of the information matrix, row by row, translation
before rotation. Every edge, odometry or loop closure, is a ``BetweenFactor``.

Some published files have edges only. Their poses are worked out from the edges.

Converting the error convention
-------------------------------
With ``E = Z⁻¹ Xᵢ⁻¹ Xⱼ``, g2o's error is the translation of ``E`` followed by
its angle in the plane, or by the vector part ``(qx, qy, qz)`` of its quaternion
in space. Ours is ``r = Log(E) = (ρ, φ)``. For small errors ``t ≈ ρ`` and
``(qx, qy, qz) ≈ φ/2``, so ``e ≈ D r`` with ``D = diag(1, 1, 1, ½, ½, ½)`` in
space and ``D = I`` in the plane. Hence ``Ω_ours = D Ω_g2o D``: rotation
information is divided by four in space, and the translation-rotation blocks by
two.

The two costs agree to first order. At large residuals they differ, so the error
reported here is close to, but not the same as, half of g2o's ``χ²``.
"""
# src/slamkit/datasets/g2o.py

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, final

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, Frame, WorldFrame
from slamkit.core.spaces import Planar, Space, Spatial
from slamkit.datasets.records import Record, RecordFile
from slamkit.estimation.graph.factors import BetweenFactor, PosePriorFactor
from slamkit.estimation.graph.graph import FactorGraph
from slamkit.estimation.graph.initialization import PoseInitializer, SpanningTree
from slamkit.estimation.graph.values import PoseKey, Values
from slamkit.geometry.pose import Pose
from slamkit.geometry.se2 import SE2
from slamkit.geometry.se3 import SE3
from slamkit.geometry.so3 import SO3
from slamkit.probability.covariance import Covariance
from slamkit.probability.gaussian import GaussianNoise

__all__ = [
    "G2oFile",
    "G2oFormat",
    "PlanarG2oFormat",
    "PoseGraph",
    "SpatialG2oFormat",
]


@dataclass(frozen=True, slots=True)
class PoseGraph[S: Space]:
    """A graph and the initial estimate to optimise it from."""

    graph: FactorGraph[S]
    values: Values[S]


class G2oFormat[S: Space](ABC):
    """How one space's poses are written in a g2o file."""

    VERTEX: ClassVar[str]
    EDGE: ClassVar[str]
    PARAMETERS: ClassVar[int]
    """How many numbers a pose takes."""

    @property
    @abstractmethod
    def error_scale(self) -> Vector:
        """The diagonal of ``D``, with g2o's error ``e ≈ D r``."""

    @abstractmethod
    def pose[To: Frame, From: Frame](
        self, parameters: Sequence[float]
    ) -> Pose[S, To, From]: ...

    @abstractmethod
    def parameters[To: Frame, From: Frame](
        self, pose: Pose[S, To, From]
    ) -> tuple[float, ...]: ...


@final
class PlanarG2oFormat(G2oFormat[Planar]):
    """``VERTEX_SE2`` and ``EDGE_SE2``."""

    VERTEX = "VERTEX_SE2"
    EDGE = "EDGE_SE2"
    PARAMETERS = 3

    @property
    def error_scale(self) -> Vector:
        return Vector(np.ones(3))

    def pose[To: Frame, From: Frame](
        self, parameters: Sequence[float]
    ) -> SE2[To, From]:
        x, y, theta = parameters
        return SE2[To, From](x, y, theta)

    def parameters[To: Frame, From: Frame](
        self, pose: Pose[Planar, To, From]
    ) -> tuple[float, ...]:
        planar = SE2.of(pose)
        return planar.x, planar.y, planar.theta


@final
class SpatialG2oFormat(G2oFormat[Spatial]):
    """``VERTEX_SE3:QUAT`` and ``EDGE_SE3:QUAT``, with quaternions ``x y z w``."""

    VERTEX = "VERTEX_SE3:QUAT"
    EDGE = "EDGE_SE3:QUAT"
    PARAMETERS = 7

    @property
    def error_scale(self) -> Vector:
        return Vector([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])

    def pose[To: Frame, From: Frame](
        self, parameters: Sequence[float]
    ) -> SE3[To, From]:
        x, y, z, qx, qy, qz, qw = parameters
        return SE3[To, From](x, y, z, SO3[To, From](qw, qx, qy, qz))

    def parameters[To: Frame, From: Frame](
        self, pose: Pose[Spatial, To, From]
    ) -> tuple[float, ...]:
        spatial = SE3.of(pose)
        q = spatial.orientation
        return spatial.x, spatial.y, spatial.z, q.x, q.y, q.z, q.w


class G2oFile[S: Space]:
    """A g2o pose graph on disk.

    The format has no prior: ``FIX`` says which vertices stay put (the lowest id
    if there is none). Here that is a tight ``PosePriorFactor`` of standard
    deviation ``fixed_std`` (metres and radians) at the vertex's initial value, and
    writing turns priors back into ``FIX``.

    So a fixed vertex is held firmly, not rigidly as in g2o. With one of them that
    makes no difference: nothing else says where the graph is. With several, edges
    that disagree with them can move them, and do so visibly once they are about as
    precise as ``fixed_std``. Choose it well below the precision of the edges.

    A file without any vertices gets its poses from ``initializer``, with the lowest
    id at the origin. If it has some, an edge to a missing one is an error.
    """

    def __init__(
        self,
        format: G2oFormat[S],
        fixed_std: float = 1e-3,
        initializer: PoseInitializer | None = None,
    ) -> None:
        self._format = format
        self._fixed_std = fixed_std
        self._initializer = initializer if initializer is not None else SpanningTree()

    @staticmethod
    def detect_format(path: Path) -> PlanarG2oFormat | SpatialG2oFormat:
        """The format of the space of the file's first vertex or edge.

        The two are different static types, so the caller can ``match`` on the
        result and build a ``G2oFile`` of the right space in each branch.
        """
        for record in RecordFile(path):
            match record.fields[0]:
                case PlanarG2oFormat.VERTEX | PlanarG2oFormat.EDGE:
                    return PlanarG2oFormat()
                case SpatialG2oFormat.VERTEX | SpatialG2oFormat.EDGE:
                    return SpatialG2oFormat()
                case _:
                    pass
        raise ValueError(f"{path}: no SE2 or SE3 vertex or edge")

    # ── Reading ───────────────────────────────────────────────────────────────

    def read(self, path: Path) -> PoseGraph[S]:
        values = Values[S]()
        edges: list[tuple[Record, BetweenFactor[S]]] = []
        fixed: list[tuple[Record, PoseKey]] = []
        for record in RecordFile(path):
            tag = record.fields[0]
            if tag == self._format.VERTEX:
                key = self._key(record, 1)
                if key in values:
                    raise record.error(f"vertex {key.index} appears twice")
                parameters = record.numbers(2, self._format.PARAMETERS)
                values.set_pose(key, self._pose(record, parameters))
            elif tag == self._format.EDGE:
                edges.append((record, self._edge(record)))
            elif tag == "FIX":
                for field in range(1, len(record.fields)):
                    fixed.append((record, self._key(record, field)))
            else:
                raise record.error(f"unsupported record {tag}")
        if not len(values):
            values = self._initial_values(path, [edge for _, edge in edges])

        anchors = [key for _, key in fixed] or [min(values.poses)]
        graph = FactorGraph[S]()
        for record, key in fixed:
            if key not in values:
                raise record.error(f"unknown vertex {key.index}")
        for key in anchors:
            dof = values[key].DOF
            noise = GaussianNoise(Matrix(np.eye(dof) * self._fixed_std**2))
            graph.add(PosePriorFactor(key, values[key], noise))
        for record, edge in edges:
            for key in (edge.first, edge.second):
                if key not in values:
                    raise record.error(f"unknown vertex {key.index}")
            graph.add(edge)
        return PoseGraph(graph, values)

    def _initial_values(
        self, path: Path, edges: Sequence[BetweenFactor[S]]
    ) -> Values[S]:
        if not edges:
            raise ValueError(
                f"{path}: no {self._format.VERTEX} or {self._format.EDGE} records"
            )
        root = min(min(edge.first, edge.second) for edge in edges)
        origin: Pose[S, WorldFrame, BodyFrame] = edges[0].measured.geometry.identity()
        try:
            return self._initializer.initialize(edges, root, origin)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

    def _edge(self, record: Record) -> BetweenFactor[S]:
        scale = self._format.error_scale
        dof = scale.shape[0]
        upper = np.triu_indices(dof)
        size = self._format.PARAMETERS
        numbers = record.numbers(3, size + len(upper[0]))
        information = np.zeros((dof, dof))
        information[upper] = numbers[size:]
        information = information + np.triu(information, 1).T
        information = information * np.outer(scale, scale)
        try:
            np.linalg.cholesky(information)
        except np.linalg.LinAlgError as error:
            raise record.error("information matrix is not positive definite") from error
        covariance = Matrix(np.linalg.inv(information))
        return BetweenFactor(
            self._key(record, 1),
            self._key(record, 2),
            self._pose(record, numbers[:size]),
            GaussianNoise(Covariance.symmetrize(covariance)),
        )

    def _pose[To: Frame, From: Frame](
        self, record: Record, parameters: Sequence[float]
    ) -> Pose[S, To, From]:
        try:
            return self._format.pose(parameters)
        except ValueError as error:
            raise record.error(str(error)) from error

    @staticmethod
    def _key(record: Record, field: int) -> PoseKey:
        try:
            return PoseKey(int(record.fields[field]))
        except (IndexError, ValueError) as error:
            raise record.error("expected an integer vertex id") from error

    # ── Writing ───────────────────────────────────────────────────────────────

    def write(self, path: Path, pose_graph: PoseGraph[S]) -> None:
        """Vertices, then ``FIX`` lines and edges. Only pose graphs fit the format."""
        values = pose_graph.values
        if values.landmarks:
            raise ValueError("only pose graphs can be written: found landmarks")
        lines = [
            self._line(
                self._format.VERTEX,
                (key.index,),
                self._parameters(values.poses[key]),
            )
            for key in sorted(values.poses)
        ]
        for factor in pose_graph.graph:
            if isinstance(factor, PosePriorFactor):
                (key,) = factor.keys
                if not isinstance(key, PoseKey):
                    raise TypeError("a pose prior must be on a pose")
                lines.append(f"FIX {key.index}")
            elif isinstance(factor, BetweenFactor):
                lines.append(self._edge_line(factor))
            else:
                raise TypeError(f"g2o cannot express a {type(factor).__name__}")
        path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    def _edge_line(self, edge: BetweenFactor[S]) -> str:
        scale = self._format.error_scale
        information = np.linalg.inv(edge.noise.covariance) / np.outer(scale, scale)
        upper = information[np.triu_indices(scale.shape[0])]
        return self._line(
            self._format.EDGE,
            (edge.first.index, edge.second.index),
            (*self._parameters(edge.measured), *(float(value) for value in upper)),
        )

    def _parameters[To: Frame, From: Frame](
        self, pose: Pose[S, To, From]
    ) -> tuple[float, ...]:
        return self._format.parameters(pose)

    @staticmethod
    def _line(tag: str, ids: Sequence[int], numbers: Sequence[float]) -> str:
        return " ".join((tag, *map(str, ids), *map(repr, numbers)))
