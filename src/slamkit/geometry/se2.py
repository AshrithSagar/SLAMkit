"""
SE2
===
Rigid transforms of the plane: the ``Planar`` case of ``Pose``, with tangent
vectors ``τ = (ρx, ρy, φ)``. See ``slamkit.geometry.pose`` for the conventions.
"""
# src/slamkit/geometry/se2.py

import math
from dataclasses import dataclass
from typing import ClassVar, Self, final

import numpy as np
import numpy.typing as npt

from slamkit.core.angles import Angle
from slamkit.core.arrays import Mat2, Mat3, Matrix, Vec2, Vec3, Vector
from slamkit.core.frames import Frame
from slamkit.core.spaces import Planar
from slamkit.geometry.point import Point, Point2
from slamkit.geometry.pose import Geometry, Pose, Situated

__all__ = [
    "SE2",
    "InPlane",
    "PlanarGeometry",
]

_SKEW: Mat2 = Mat2([[0.0, -1.0], [1.0, 0.0]])
"""The generator of 2D rotations: ``d/dθ R(θ) = R(θ) @ _SKEW``."""


class InPlane(Situated[Planar]):
    """Mixed into whatever lives in the plane."""

    __slots__ = ()

    @property
    def geometry(self) -> PlanarGeometry:
        return _GEOMETRY


@dataclass(frozen=True, slots=True)
class SE2[To: Frame, From: Frame](InPlane, Pose[Planar, To, From]):
    """A rigid transform ``(x, y, θ)`` from frame ``From`` into frame ``To``.

    ``θ`` is normalised to ``[-π, π)`` on construction.
    """

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    DOF: ClassVar[int] = 3

    def __post_init__(self) -> None:
        object.__setattr__(self, "theta", Angle.wrap(self.theta))

    # ── Construction / conversion ─────────────────────────────────────────────

    @staticmethod
    def of[A: Frame, B: Frame](pose: Pose[Planar, A, B]) -> SE2[A, B]:
        """``pose`` with its parameters by name.

        Generic code returns a ``Pose[Planar, ...]``. This is how to get at ``x``,
        ``y`` and ``theta`` from there. An ``SE2`` is returned as it is.
        """
        if isinstance(pose, SE2):
            return pose
        return SE2[A, B].exp(pose.log())

    @classmethod
    def identity(cls) -> Self:
        return cls()

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        """From ``[x, y, θ]`` (note: *not* a tangent vector; see ``exp``)."""
        if vector.shape != (3,):
            raise ValueError(f"SE2 expects a 3-vector, got shape {vector.shape}")
        return cls(float(vector[0]), float(vector[1]), float(vector[2]))

    def to_vector(self) -> Vec3:
        return Vec3([self.x, self.y, self.theta])

    @property
    def translation(self) -> Vec2:
        return Vec2([self.x, self.y])

    @property
    def rotation(self) -> Mat2:
        c, s = math.cos(self.theta), math.sin(self.theta)
        return Mat2([[c, -s], [s, c]])

    # ── Group operations ──────────────────────────────────────────────────────

    def compose[X: Frame](self, other: Pose[Planar, From, X]) -> SE2[To, X]:
        t = self.rotation @ other.translation + self.translation
        return SE2[To, X](float(t[0]), float(t[1]), self.theta + SE2.of(other).theta)

    def __matmul__[X: Frame](self, other: Pose[Planar, From, X]) -> SE2[To, X]:
        return self.compose(other)

    def inverse(self) -> SE2[From, To]:
        t = -(self.rotation.T @ self.translation)
        return SE2[From, To](float(t[0]), float(t[1]), -self.theta)

    def between[X: Frame](self, other: Pose[Planar, To, X]) -> SE2[From, X]:
        return self.inverse().compose(other)

    def transform(self, point: Point[Planar, From]) -> Point2[To]:
        return Point2.of(self.transform_with_jacobians(point).point)

    def inverse_transform(self, point: Point[Planar, To]) -> Point2[From]:
        return Point2.of(self.inverse_transform_with_jacobians(point).point)

    @staticmethod
    def _rotation_derivative(vector: Vector) -> npt.NDArray[np.float64]:
        return (_SKEW @ vector)[:, None]

    # ── Lie algebra ───────────────────────────────────────────────────────────

    @classmethod
    def exp(cls, tau: Vector) -> Self:
        rho, phi = tau[:2], float(tau[2])
        t = cls._v_matrix(phi) @ rho
        return cls(float(t[0]), float(t[1]), phi)

    def log(self) -> Vec3:
        rho = np.linalg.solve(self._v_matrix(self.theta), self.translation)
        return Vec3([float(rho[0]), float(rho[1]), self.theta])

    def adjoint(self) -> Mat3:
        ad = np.eye(3)
        ad[:2, :2] = self.rotation
        ad[:2, 2] = [self.y, -self.x]
        return Mat3(ad)

    @classmethod
    def right_jacobian(cls, tau: Vector) -> Mat3:
        r1, r2, phi = float(tau[0]), float(tau[1]), float(tau[2])
        a, b = Angle.sinc(phi), Angle.cosc(phi)
        c, d = Angle.sine_defect_quotient(phi), Angle.versine_quotient(phi)
        jr = np.eye(3)
        jr[0, :] = [a, b, r1 * c - r2 * d]
        jr[1, :] = [-b, a, r1 * d + r2 * c]
        return Mat3(jr)

    @staticmethod
    def _v_matrix(phi: float) -> Mat2:
        a, b = Angle.sinc(phi), Angle.cosc(phi)
        return Mat2([[a, -b], [b, a]])

    # ── Manifold ──────────────────────────────────────────────────────────────

    def oplus(self, delta: Vector) -> Self:
        increment = SE2[From, From].exp(delta)
        t = self.rotation @ increment.translation + self.translation
        return type(self)(float(t[0]), float(t[1]), self.theta + increment.theta)


@final
class PlanarGeometry(Geometry[Planar]):
    """The plane: poses are ``SE2``, points are ``Point2``."""

    def identity[To: Frame, From: Frame](self) -> SE2[To, From]:
        return SE2[To, From]()

    def point[F: Frame](self, coordinates: Vector) -> Point2[F]:
        return Point2[F](float(coordinates[0]), float(coordinates[1]))

    def pose[To: Frame, From: Frame](
        self, rotation: Matrix, translation: Vector
    ) -> SE2[To, From]:
        (cosine, _), (sine, _) = rotation
        return SE2[To, From](
            float(translation[0]), float(translation[1]), math.atan2(sine, cosine)
        )


_GEOMETRY = PlanarGeometry()
