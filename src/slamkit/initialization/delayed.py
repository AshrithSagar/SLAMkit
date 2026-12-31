"""
Delayed initialisation
======================
What every initialiser does that has to wait for several sightings.

One reading leaves the landmark somewhere on a line or a sphere. How several of them
narrow it down to a point depends on what they are: that is triangulation or
trilateration. Everything after that does not: the point is refined on the readings
themselves, its dependence on the poses is worked out, and what the readings say about the
poses is passed on.
"""
# src/slamkit/initialization/delayed.py

import itertools
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.initialization.base import (
    LandmarkInitializer,
    LandmarkPlacement,
    PoseConstraint,
    Sighting,
)
from slamkit.probability.covariance import Covariance
from slamkit.probability.gaussian import GaussianNoise

__all__ = [
    "DelayedInitializer",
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

    @property
    def cost(self) -> float:
        """``Σ ‖zᵢ ⊖ h(xᵢ, l)‖²_Rᵢ``."""
        return float(self.innovation @ self.innovation)

    @property
    def reduced_cost(self) -> float:
        """The cost per reading that the landmark leaves free: about one if the poses
        are right, and more the further they are off."""
        rows, dof = self.wrt_landmark.shape
        return self.cost / max(1, rows - dof)

    @property
    def determinate(self) -> bool:
        """Whether the sightings fix the landmark in every direction."""
        return bool(np.linalg.cond(self.wrt_landmark) < 1e6)

    def step(self) -> Vector:
        """The Gauss-Newton step of the landmark, for known poses."""
        gradient = self.wrt_landmark.T @ self.innovation
        return Vector(np.linalg.solve(self.information, gradient))

    @property
    def decrement(self) -> float:
        """The squared length of that step, in standard deviations."""
        return float(self.step() @ self.information @ self.step())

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


class DelayedInitializer(LandmarkInitializer):
    """Takes the point where the sightings about meet, and refines it by damped
    Gauss-Newton on the measurements themselves.

    Subclasses say where that point may be, where else the landmark could then be, and
    whether the result can be trusted. The sightings have to tell the point from its
    rivals: it must fit better by ``min_advantage``, in squared standard deviations.
    If the readings fit worse than their noise allows, the poses are off, and then the
    advantage has to be larger in the same proportion. Until all that is so, or if the
    refinement does not settle, the landmark waits.

    The poses are taken as given, and the placement says how the landmark moves
    with each of them. That matters: neighbouring poses share most of their error,
    and a filter that took the errors for independent would average the shared
    part away, and later count it as news. More sightings than it takes to place
    the landmark also constrain the poses, which the placement passes on.
    ``covariance_inflation`` optionally widens the landmark's own part.
    """

    _HALVINGS: ClassVar[int] = 10
    _NEGLIGIBLE: ClassVar[float] = 1e-6
    """A change of a squared distance in standard deviations that does not matter."""

    def __init__(
        self,
        iterations: int = 10,
        covariance_inflation: float = 1.0,
        min_advantage: float = 9.0,
    ) -> None:
        self._iterations = iterations
        self._min_advantage = min_advantage
        self._covariance_inflation = covariance_inflation

    @abstractmethod
    def _candidates[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> Sequence[Point[S, WorldFrame]]:
        """Roughly where the landmark may be; nothing if it is too early to tell."""

    def _rivals[S: Space, A](
        self, point: Point[S, WorldFrame], sightings: Sequence[Sighting[S, A]]
    ) -> Sequence[Point[S, WorldFrame]]:
        """Where else, roughly, the landmark could be if ``point`` fits. Nowhere, unless
        a subclass knows better."""
        return ()

    @abstractmethod
    def _is_reliable[S: Space, A](
        self,
        point: Point[S, WorldFrame],
        covariance: Matrix,
        sightings: Sequence[Sighting[S, A]],
    ) -> bool:
        """Whether a Gaussian around the refined ``point`` means anything.
        ``covariance`` is that for known poses."""

    def initialize[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> LandmarkPlacement[S] | None:
        point = self._best(sightings)
        if point is None:
            return None
        stack = _Stack.at(point, sightings)
        covariance = Matrix(np.linalg.inv(stack.information))
        if not self._is_reliable(point, covariance, sightings):
            return None
        if self._has_rival(point, stack, sightings):
            return None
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

    def _best[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> Point[S, WorldFrame] | None:
        """The candidate that fits best once refined."""
        refined = (
            self._refine(candidate, sightings)
            for candidate in self._candidates(sightings)
        )
        points = [point for point in refined if point is not None]
        if len(points) < 2:
            return points[0] if points else None
        return min(points, key=lambda point: _Stack.at(point, sightings).cost)

    def _has_rival[S: Space, A](
        self,
        point: Point[S, WorldFrame],
        stack: _Stack,
        sightings: Sequence[Sighting[S, A]],
    ) -> bool:
        """Whether the landmark may as well be somewhere else than at ``point``."""
        margin = self._min_advantage * max(1.0, stack.reduced_cost)
        for start in self._rivals(point, sightings):
            rival = self._refine(start, sightings)
            if rival is None:  # it may be there, and nothing speaks against it
                return True
            apart = rival.ominus(point)
            is_another = float(apart @ stack.information @ apart) > 1.0
            if is_another and _Stack.at(rival, sightings).cost - stack.cost < margin:
                return True
        return False

    def _refine[S: Space, A](
        self, point: Point[S, WorldFrame], sightings: Sequence[Sighting[S, A]]
    ) -> Point[S, WorldFrame] | None:
        """Gauss-Newton on ``Σ ‖zᵢ ⊖ h(xᵢ, l)‖²_Rᵢ`` over the landmark ``l``, halving
        any step that would make the fit worse. ``None`` if it does not settle."""
        stack = _Stack.at(point, sightings)
        for _ in range(self._iterations):
            if not stack.determinate:
                return None
            step = stack.step()
            for _ in range(self._HALVINGS):
                candidate = point.oplus(step)
                attempt = _Stack.at(candidate, sightings)
                if attempt.cost <= stack.cost + self._NEGLIGIBLE:
                    break
                step = Vector(0.5 * step)
            else:
                return None
            point, stack = candidate, attempt
            if float(np.linalg.norm(step)) < 1e-9:
                break
        # Good enough if what is left to go is nothing next to the uncertainty.
        settled = stack.determinate and stack.decrement < self._NEGLIGIBLE
        return point if settled else None
