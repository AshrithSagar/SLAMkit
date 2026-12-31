"""
SO3
===
Rotations of three-dimensional space, typed by the frames they map between.

Tangent vectors are rotation vectors ``φ``: a turn by ``‖φ‖`` about the axis
``φ/‖φ‖``. Perturbations are on the right, as for poses.
"""
# src/slamkit/geometry/so3.py

import math
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np

from slamkit.core.angles import Angle
from slamkit.core.arrays import Mat3, Matrix, Vec3, Vector
from slamkit.core.frames import Frame
from slamkit.geometry.manifold import Manifold

__all__ = [
    "SO3",
]


@dataclass(frozen=True, slots=True)
class SO3[To: Frame, From: Frame](Manifold["SO3[To, From]"]):
    """A rotation from frame ``From`` into frame ``To``, as a unit quaternion
    ``w + xi + yj + zk``.

    A quaternion rather than a matrix, for two reasons. Round-off from long chains
    of compositions is removed by dividing by the norm, where a matrix would need
    re-orthogonalising. And the logarithm is well conditioned at every angle,
    whereas recovering the axis from a matrix breaks down near a half turn.

    ``q`` and ``-q`` are the same rotation. The one with ``w ≥ 0`` is kept, so
    equal rotations compare equal and ``log`` takes the short way round.
    """

    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    DOF: ClassVar[int] = 3

    def __post_init__(self) -> None:
        quaternion = (self.w, self.x, self.y, self.z)
        norm = math.hypot(*quaternion)
        if norm == 0.0:
            raise ValueError("the zero quaternion is not a rotation")
        # Tuple order settles the sign of a half turn, for which w = 0, as well.
        scale = -norm if quaternion < (0.0, 0.0, 0.0, 0.0) else norm
        for name, value in zip(("w", "x", "y", "z"), quaternion, strict=True):
            object.__setattr__(self, name, value / scale)

    @property
    def matrix(self) -> Mat3:
        w, x, y, z = self.w, self.x, self.y, self.z
        return Mat3(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )

    @classmethod
    def from_matrix(cls, matrix: Matrix) -> Self:
        """The rotation with this ``matrix``, which has to be orthogonal with
        determinant one. Inverse of ``matrix``."""
        # Each row of 4 q qᵀ is a multiple of q; the longest one loses no precision.
        m = matrix
        trace = float(np.trace(m))
        antisymmetric = [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]
        products = np.zeros((4, 4))
        products[0, 0] = 1.0 + trace
        products[0, 1:] = products[1:, 0] = antisymmetric
        products[1:, 1:] = m + m.T + (1.0 - trace) * np.eye(3)
        w, x, y, z = products[int(np.argmax(np.diag(products)))]
        return cls(float(w), float(x), float(y), float(z))

    # ── Group operations ──────────────────────────────────────────────────────

    def compose[X: Frame](self, other: SO3[From, X]) -> SO3[To, X]:
        """``self ∘ other``: first apply ``other`` (X → From), then ``self`` (From → To)."""
        a, b = self, other
        return SO3[To, X](
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        )

    def __matmul__[X: Frame](self, other: SO3[From, X]) -> SO3[To, X]:
        return self.compose(other)

    def inverse(self) -> SO3[From, To]:
        return SO3[From, To](self.w, -self.x, -self.y, -self.z)

    # ── Lie algebra ───────────────────────────────────────────────────────────

    @staticmethod
    def hat(vector: Vector) -> Mat3:
        """``[v]×``, the matrix with ``[v]× u = v × u``."""
        x, y, z = (float(c) for c in vector)
        return Mat3([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    @classmethod
    def exp(cls, phi: Vector) -> Self:
        x, y, z = (float(c) for c in phi)
        half = 0.5 * math.hypot(x, y, z)
        scale = 0.5 * Angle.sinc(half)
        return cls(math.cos(half), scale * x, scale * y, scale * z)

    def log(self) -> Vec3:
        """The rotation vector, of length at most ``π``; inverse of ``exp``."""
        sine = math.hypot(self.x, self.y, self.z)
        scale = 2.0 * math.atan2(sine, self.w) / sine if sine > 0.0 else 2.0
        return Vec3([scale * self.x, scale * self.y, scale * self.z])

    def adjoint(self) -> Mat3:
        """``Ad_R``, with ``R ∘ Exp(δ) = Exp(Ad_R δ) ∘ R``: the matrix itself."""
        return self.matrix

    @staticmethod
    def right_jacobian(phi: Vector) -> Mat3:
        """``J_r(φ)``, with ``Exp(φ + δ) ≈ Exp(φ) ∘ Exp(J_r(φ) δ)``."""
        theta = math.hypot(*phi)
        k = SO3.hat(phi)
        return Mat3(
            np.eye(3) - Angle.stumpff(2, theta) * k + Angle.stumpff(3, theta) * k @ k
        )

    @staticmethod
    def right_jacobian_inverse(phi: Vector) -> Mat3:
        """``J_r(φ)⁻¹``; exists for every angle below ``2π``."""
        return Mat3(np.linalg.inv(SO3.right_jacobian(phi)))

    # ── Manifold ──────────────────────────────────────────────────────────────

    def oplus(self, delta: Vector) -> Self:
        moved = self.compose(SO3[From, From].exp(delta))
        return type(self)(moved.w, moved.x, moved.y, moved.z)

    def ominus(self, other: SO3[To, From]) -> Vector:
        return Vector(other.inverse().compose(self).log())
