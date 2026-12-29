"""
Triangulation
=============
Delayed initialisation from several direction-constraining sightings.
"""
# src/slamkit/initialization/triangulation.py

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.ray import Ray
from slamkit.initialization.base import (
    LandmarkInitializer,
    LandmarkPlacement,
    PoseConstraint,
    Sighting,
)
from slamkit.probability.covariance import Covariance
from slamkit.probability.gaussian import GaussianNoise

__all__ = [
    "TriangulatingInitializer",
]


@dataclass(frozen=True, slots=True)
class _Stack:
    """All sightings of one landmark, linearised at one point, whitened (so that the
    noise is ``N(0, I)``) and stacked::

        innovation = Σᵢ wrt_poses[i] δxᵢ + wrt_landmark δl + noise
    """

    innovation: Vector
    wrt_poses: tuple[Matrix, ...]
    """One full-height Jacobian per sighting, zero outside its own rows."""
    wrt_landmark: Matrix

    @classmethod
    def at[S: Space, A](
        cls, point: Point[S, WorldFrame], sightings: Sequence[Sighting[S, A]]
    ) -> Self:
        linearizations = [s.observation.linearize(s.pose, point) for s in sightings]
        noises = [GaussianNoise(lin.noise_covariance) for lin in linearizations]
        ends = list(itertools.accumulate(lin.dim for lin in linearizations))
        wrt_poses: list[Matrix] = []
        for lin, noise, end in zip(linearizations, noises, ends, strict=True):
            padded = np.zeros((ends[-1], lin.wrt_pose.shape[1]))
            padded[end - lin.dim : end] = noise.whiten_jacobian(lin.wrt_pose)
            wrt_poses.append(Matrix(padded))
        pairs = list(zip(linearizations, noises, strict=True))
        return cls(
            Vector(np.concatenate([n.whiten(lin.innovation) for lin, n in pairs])),
            tuple(wrt_poses),
            Matrix(
                np.vstack([n.whiten_jacobian(lin.wrt_landmark) for lin, n in pairs])
            ),
        )

    @property
    def information(self) -> Matrix:
        """What the sightings say about the landmark, for known poses."""
        return Matrix(self.wrt_landmark.T @ self.wrt_landmark)

    def step(self) -> Vector:
        """The Gauss-Newton step of the landmark, for known poses."""
        gradient = self.wrt_landmark.T @ self.innovation
        return Vector(np.linalg.solve(self.information, gradient))

    def constraint(self) -> PoseConstraint | None:
        """The part that does not depend on the landmark: the stack projected on the
        orthogonal complement of ``wrt_landmark``. An orthogonal projection of
        white noise is white, and independent of the noise in the landmark."""
        rows, dof = self.wrt_landmark.shape
        if rows <= dof:
            return None
        complement = np.linalg.qr(self.wrt_landmark, mode="complete").Q[:, dof:].T
        return PoseConstraint(
            Vector(complement @ self.innovation),
            tuple(Matrix(complement @ jacobian) for jacobian in self.wrt_poses),
            Matrix(np.eye(rows - dof)),
        )


class TriangulatingInitializer(LandmarkInitializer):
    """Intersects the sightings' rays, then refines the point by Gauss-Newton on
    the measurements themselves.

    Works for *any* point sensor (each reading at least fixes a ray), which is
    what makes bearing-only SLAM possible. It waits until the rays subtend at
    least ``min_parallax`` -- below that, depth is too poorly determined to be
    worth inserting.

    The poses are taken as given, and the placement says how the landmark moves
    with each of them. That matters: neighbouring poses share most of their error,
    and a filter that took the errors for independent would average the shared
    part away, and later count it as news. More sightings than it takes to place
    the landmark also constrain the poses, which the placement passes on.
    ``covariance_inflation`` optionally widens the landmark's own part.
    """

    def __init__(
        self,
        min_parallax: float = math.radians(20.0),
        min_sightings: int = 2,
        iterations: int = 10,
        covariance_inflation: float = 1.0,
    ) -> None:
        if min_sightings < 2:
            raise ValueError("triangulation needs at least two sightings")
        self._min_parallax = min_parallax
        self._min_sightings = min_sightings
        self._iterations = iterations
        self._covariance_inflation = covariance_inflation

    def initialize[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> LandmarkPlacement[S] | None:
        if len(sightings) < self._min_sightings:
            return None
        rays = [s.observation.ray(s.pose) for s in sightings]
        if self._parallax(rays) < self._min_parallax:
            return None
        guess = Ray.closest_point(rays)
        if guess is None or any(ray.depth_of(guess) <= 0.0 for ray in rays):
            return None
        point = self._refine(guess, sightings)
        stack = _Stack.at(point, sightings)
        covariance = np.linalg.inv(stack.information)
        # At the optimum the landmark follows the poses so as to stay there.
        gain = covariance @ stack.wrt_landmark.T
        return LandmarkPlacement(
            position=point,
            wrt_poses=tuple(Matrix(-gain @ jacobian) for jacobian in stack.wrt_poses),
            measurement_covariance=Covariance.symmetrize(
                Matrix(self._covariance_inflation * covariance)
            ),
            constraint=stack.constraint(),
        )

    @staticmethod
    def _parallax[S: Space](rays: Sequence[Ray[S, WorldFrame]]) -> float:
        return max(
            (a.angle_to(b) for a, b in itertools.combinations(rays, 2)), default=0.0
        )

    def _refine[S: Space, A](
        self, point: Point[S, WorldFrame], sightings: Sequence[Sighting[S, A]]
    ) -> Point[S, WorldFrame]:
        """Gauss-Newton on ``Σ ‖zᵢ ⊖ h(xᵢ, l)‖²_Rᵢ`` over the landmark ``l``."""
        for _ in range(self._iterations):
            step = _Stack.at(point, sightings).step()
            point = point.oplus(step)
            if float(np.linalg.norm(step)) < 1e-9:
                break
        return point
