"""
Poses
=====
Rigid transforms, typed by the space they act on and the frames they map between.

``Pose[S, To, From]`` maps coordinates expressed in ``From`` into ``To``. The
robot pose is therefore ``Pose[S, WorldFrame, BodyFrame]`` and a sensor's
extrinsic calibration is ``Pose[S, BodyFrame, SensorFrame]``. Composition and
inversion keep track of the frames statically::

    pose: Pose[S, WorldFrame, BodyFrame]
    extrinsic: Pose[S, BodyFrame, SensorFrame]
    sensor_pose = pose @ extrinsic          # Pose[S, WorldFrame, SensorFrame]
    extrinsic @ pose                        # type error: frames don't chain

Lie-group conventions (following Solà et al., "A micro Lie theory"), the same in
every space:

* tangent vectors are ``τ = (ρ, φ)``: translation first, then rotation;
* perturbations are on the *right*: ``T ⊕ δ = T ∘ Exp(δ)``, so uncertainty is
  expressed in the body (``From``) frame of the transform;
* every Jacobian of a pose is with respect to that right perturbation.
"""
# src/slamkit/geometry/pose.py

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import Frame
from slamkit.core.spaces import Space
from slamkit.geometry.manifold import Manifold
from slamkit.geometry.point import Point

__all__ = [
    "Geometry",
    "Pose",
    "Situated",
    "TransformedPoint",
]


class Geometry[S: Space](ABC):
    """What the space tag ``S`` stands for at run time.

    Type parameters are erased, so code that is generic in ``S`` cannot name the
    class of a pose or a point it has to create from nothing. It asks a
    ``Geometry`` instead, which it gets from whatever ``Situated`` object it was
    given. This is the only place where a space is tied to its classes.
    Sizes need no lookup: every pose and point knows its own ``DOF``.
    """

    @abstractmethod
    def identity[To: Frame, From: Frame](self) -> Pose[S, To, From]:
        """The pose at which both frames coincide."""

    @abstractmethod
    def point[F: Frame](self, coordinates: Vector) -> Point[S, F]:
        """The point with these coordinates."""

    @abstractmethod
    def pose[To: Frame, From: Frame](
        self, rotation: Matrix, translation: Vector
    ) -> Pose[S, To, From]:
        """The pose with this rotation matrix."""

    @staticmethod
    def nearest_rotation(matrix: Matrix) -> Matrix:
        """The rotation ``R`` that minimises ``‖R - M‖`` over all entries. A
        reflection may be nearer, so the least important axis is turned if need be."""
        u, _, vt = np.linalg.svd(matrix)
        signs = np.ones(matrix.shape[0])
        signs[-1] = np.sign(np.linalg.det(u @ vt))
        return Matrix(u * signs @ vt)


class Situated[S: Space](ABC):
    """Anything that lives in one particular space, and so knows its geometry:
    poses, motion models, measurement models.

    Concrete classes get theirs from ``InPlane`` or ``InSpace``.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def geometry(self) -> Geometry[S]: ...


@dataclass(frozen=True, slots=True)
class TransformedPoint[S: Space, F: Frame]:
    """A transformed point together with its first-order sensitivities."""

    point: Point[S, F]
    wrt_transform: Matrix
    """∂ point / ∂ δ, for a right perturbation ``δ`` of the transform."""
    wrt_point: Matrix
    """∂ point / ∂ (input point)."""


class Pose[S: Space, To: Frame, From: Frame](
    Situated[S], Manifold["Pose[S, To, From]"]
):
    """A rigid transform of space ``S`` from frame ``From`` into frame ``To``.

    Everything that follows from the group operations is written here once. A
    concrete pose supplies its parametrisation, the operations on it, and the
    exponential map.
    """

    __slots__ = ()

    # ── What a concrete pose supplies ─────────────────────────────────────────

    @property
    @abstractmethod
    def rotation(self) -> Matrix:
        """The rotation matrix ``R``."""

    @property
    @abstractmethod
    def translation(self) -> Vector:
        """``t``: the origin of ``From``, in ``To`` coordinates."""

    @abstractmethod
    def to_vector(self) -> Vector:
        """The parameters, translation first (note: *not* a tangent vector; see
        ``log``)."""

    @abstractmethod
    def compose[X: Frame](self, other: Pose[S, From, X]) -> Pose[S, To, X]:
        """``self ∘ other``: first apply ``other`` (X → From), then ``self`` (From → To)."""

    @abstractmethod
    def inverse(self) -> Pose[S, From, To]: ...

    @classmethod
    @abstractmethod
    def exp(cls, tau: Vector) -> Self:
        """Exponential map from the tangent vector ``τ = (ρ, φ)``."""

    @abstractmethod
    def log(self) -> Vector:
        """Logarithmic map; inverse of ``exp``."""

    @abstractmethod
    def adjoint(self) -> Matrix:
        """``Ad_T``, with ``T ∘ Exp(δ) = Exp(Ad_T δ) ∘ T``."""

    @classmethod
    @abstractmethod
    def right_jacobian(cls, tau: Vector) -> Matrix:
        """``J_r(τ)``, with ``Exp(τ + δ) ≈ Exp(τ) ∘ Exp(J_r(τ) δ)``."""

    @staticmethod
    @abstractmethod
    def _rotation_derivative(vector: Vector) -> npt.NDArray[np.float64]:
        """``∂(Exp(φ) v)/∂φ`` at ``φ = 0``: how ``v`` moves as it starts to rotate,
        one column per rotational degree of freedom."""

    # ── Group operations ──────────────────────────────────────────────────────

    def __matmul__[X: Frame](self, other: Pose[S, From, X]) -> Pose[S, To, X]:
        return self.compose(other)

    def between[X: Frame](self, other: Pose[S, To, X]) -> Pose[S, From, X]:
        """``self⁻¹ ∘ other``: ``other`` expressed relative to ``self``."""
        return self.inverse().compose(other)

    @classmethod
    def right_jacobian_inverse(cls, tau: Vector) -> Matrix:
        """``J_r(τ)⁻¹``; exists for every rotation angle below ``2π``."""
        return Matrix(np.linalg.inv(cls.right_jacobian(tau)))

    def ominus(self, other: Pose[S, To, From]) -> Vector:
        return Vector(other.between(self).log())

    # ── Comparison ────────────────────────────────────────────────────────────

    @property
    def position(self) -> Point[S, To]:
        """The origin of ``From``, as a point in ``To``."""
        return self.geometry.point(self.translation)

    def angle_to(self, other: Pose[S, To, From]) -> float:
        """The angle, in ``[0, π]``, of the single rotation that takes one
        orientation to the other: the heading difference in the plane, the
        geodesic distance between rotations in space."""
        rotation_part = self.ominus(other)[self.translation.shape[0] :]
        return math.hypot(*rotation_part)

    # ── Group actions on points ───────────────────────────────────────────────

    def transform(self, point: Point[S, From]) -> Point[S, To]:
        return self.transform_with_jacobians(point).point

    def transform_with_jacobians(
        self, point: Point[S, From]
    ) -> TransformedPoint[S, To]:
        """``q = R p + t`` with ``∂q/∂δ = R [I | D(p)]`` and ``∂q/∂p = R``, where
        ``D(p)`` is the derivative of rotating ``p``."""
        p = point.to_vector()
        rotation = self.rotation
        q = rotation @ p + self.translation
        wrt_transform = rotation @ np.column_stack(
            (np.eye(p.shape[0]), self._rotation_derivative(p))
        )
        return TransformedPoint[S, To](
            point=self.geometry.point(Vector(q)),
            wrt_transform=Matrix(wrt_transform),
            wrt_point=rotation,
        )

    def inverse_transform(self, point: Point[S, To]) -> Point[S, From]:
        return self.inverse_transform_with_jacobians(point).point

    def inverse_transform_with_jacobians(
        self, point: Point[S, To]
    ) -> TransformedPoint[S, From]:
        """``p = Rᵀ (q - t)`` with ``∂p/∂δ = [-I | -D(p)]`` and ``∂p/∂q = Rᵀ``."""
        rotation_t = Matrix(self.rotation.T)
        p = Vector(rotation_t @ (point.to_vector() - self.translation))
        wrt_transform = np.column_stack(
            (-np.eye(p.shape[0]), -self._rotation_derivative(p))
        )
        return TransformedPoint[S, From](
            point=self.geometry.point(p),
            wrt_transform=Matrix(wrt_transform),
            wrt_point=rotation_t,
        )
