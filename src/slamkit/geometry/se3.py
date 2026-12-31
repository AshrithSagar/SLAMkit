"""
SE3
===
Rigid transforms of three-dimensional space: the ``Spatial`` case of ``Pose``, with
tangent vectors ``τ = (ρ, φ)`` of a translation and a rotation vector. See
``slamkit.geometry.pose`` for the conventions.
"""
# src/slamkit/geometry/se3.py

import math
from dataclasses import dataclass, field
from typing import ClassVar, Self, final

import numpy as np
import numpy.typing as npt

from slamkit.core.angles import Angle
from slamkit.core.arrays import Mat3, Mat6, Matrix, Vec3, Vec6, Vector
from slamkit.core.frames import Frame
from slamkit.core.spaces import Spatial
from slamkit.geometry.point import Point, Point3
from slamkit.geometry.pose import Geometry, Pose, Situated
from slamkit.geometry.so3 import SO3

__all__ = [
    "SE3",
    "InSpace",
    "SpatialGeometry",
]


class InSpace(Situated[Spatial]):
    """Mixed into whatever lives in three-dimensional space."""

    __slots__ = ()

    @property
    def geometry(self) -> SpatialGeometry:
        return _GEOMETRY


@dataclass(frozen=True, slots=True)
class SE3[To: Frame, From: Frame](InSpace, Pose[Spatial, To, From]):
    """A rigid transform from frame ``From`` into frame ``To``: a position
    ``(x, y, z)`` and an orientation."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    orientation: SO3[To, From] = field(default_factory=lambda: SO3[To, From]())

    DOF: ClassVar[int] = 6

    # ── Construction / conversion ─────────────────────────────────────────────

    @staticmethod
    def of[A: Frame, B: Frame](pose: Pose[Spatial, A, B]) -> SE3[A, B]:
        """``pose`` with its parameters by name. See ``SE2.of``."""
        if isinstance(pose, SE3):
            return pose
        return SE3[A, B].exp(pose.log())

    @classmethod
    def identity(cls) -> Self:
        return cls()

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        """From ``[x, y, z, qw, qx, qy, qz]`` (*not* a tangent vector; see ``exp``)."""
        if vector.shape != (7,):
            raise ValueError(f"SE3 expects a 7-vector, got shape {vector.shape}")
        x, y, z, *quaternion = (float(c) for c in vector)
        return cls(x, y, z, SO3[To, From](*quaternion))

    def to_vector(self) -> Vector:
        q = self.orientation
        return Vector([self.x, self.y, self.z, q.w, q.x, q.y, q.z])

    @property
    def translation(self) -> Vec3:
        return Vec3([self.x, self.y, self.z])

    @property
    def rotation(self) -> Mat3:
        return self.orientation.matrix

    # ── Group operations ──────────────────────────────────────────────────────

    def compose[X: Frame](self, other: Pose[Spatial, From, X]) -> SE3[To, X]:
        t = self.rotation @ other.translation + self.translation
        return SE3[To, X](
            float(t[0]),
            float(t[1]),
            float(t[2]),
            self.orientation @ SE3.of(other).orientation,
        )

    def __matmul__[X: Frame](self, other: Pose[Spatial, From, X]) -> SE3[To, X]:
        return self.compose(other)

    def inverse(self) -> SE3[From, To]:
        t = -(self.rotation.T @ self.translation)
        return SE3[From, To](
            float(t[0]), float(t[1]), float(t[2]), self.orientation.inverse()
        )

    def between[X: Frame](self, other: Pose[Spatial, To, X]) -> SE3[From, X]:
        return self.inverse().compose(other)

    def transform(self, point: Point[Spatial, From]) -> Point3[To]:
        return Point3.of(self.transform_with_jacobians(point).point)

    def inverse_transform(self, point: Point[Spatial, To]) -> Point3[From]:
        return Point3.of(self.inverse_transform_with_jacobians(point).point)

    @staticmethod
    def _rotation_derivative(vector: Vector) -> npt.NDArray[np.float64]:
        return -SO3.hat(vector)

    # ── Lie algebra ───────────────────────────────────────────────────────────

    @classmethod
    def exp(cls, tau: Vector) -> Self:
        phi = Vector(tau[3:])
        t = cls._v_matrix(phi) @ tau[:3]
        return cls(float(t[0]), float(t[1]), float(t[2]), SO3[To, From].exp(phi))

    def log(self) -> Vec6:
        phi = self.orientation.log()
        rho = np.linalg.solve(self._v_matrix(phi), self.translation)
        return Vec6(np.concatenate((rho, phi)))

    def adjoint(self) -> Mat6:
        rotation = self.rotation
        ad = np.zeros((6, 6))
        ad[:3, :3] = ad[3:, 3:] = rotation
        ad[:3, 3:] = SO3.hat(self.translation) @ rotation
        return Mat6(ad)

    @classmethod
    def right_jacobian(cls, tau: Vector) -> Mat6:
        rho, phi = Vector(tau[:3]), Vector(tau[3:])
        jr = np.zeros((6, 6))
        jr[:3, :3] = jr[3:, 3:] = SO3.right_jacobian(phi)
        jr[:3, 3:] = cls._coupling(rho, phi)
        return Mat6(jr)

    @staticmethod
    def _v_matrix(phi: Vector) -> Mat3:
        """The left Jacobian of SO(3), which carries ``ρ`` to the translation."""
        return Mat3(SO3.right_jacobian(phi).T)

    @staticmethod
    def _coupling(rho: Vector, phi: Vector) -> Mat3:
        """How turning bends the translation: the off-diagonal block ``Q(-ρ, -φ)`` of
        the right Jacobian, with ``Q`` as in Solà et al., eq. (180)."""
        theta = math.hypot(*phi)
        c3, c4, c5 = (Angle.stumpff(order, theta) for order in (3, 4, 5))
        r, p = -SO3.hat(rho), -SO3.hat(phi)
        pr, rp = p @ r, r @ p
        prp = pr @ p
        return Mat3(
            0.5 * r
            + c3 * (pr + rp + prp)
            + c4 * (p @ pr + rp @ p - 3.0 * prp)
            + 0.5 * (c4 - 3.0 * c5) * (prp @ p + p @ prp)
        )

    # ── Manifold ──────────────────────────────────────────────────────────────

    def oplus(self, delta: Vector) -> Self:
        moved = self.compose(SE3[From, From].exp(delta))
        return type(self)(moved.x, moved.y, moved.z, moved.orientation)


@final
class SpatialGeometry(Geometry[Spatial]):
    """Three-dimensional space: poses are ``SE3``, points are ``Point3``."""

    def identity[To: Frame, From: Frame](self) -> SE3[To, From]:
        return SE3[To, From]()

    def point[F: Frame](self, coordinates: Vector) -> Point3[F]:
        return Point3[F](
            float(coordinates[0]), float(coordinates[1]), float(coordinates[2])
        )

    def pose[To: Frame, From: Frame](
        self, rotation: Matrix, translation: Vector
    ) -> SE3[To, From]:
        return SE3[To, From](
            float(translation[0]),
            float(translation[1]),
            float(translation[2]),
            SO3[To, From].from_matrix(rotation),
        )


_GEOMETRY = SpatialGeometry()
