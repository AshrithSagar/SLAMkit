"""
Factors
=======
Probabilistic constraints between graph variables.

A factor is a residual ``r(x)`` with Gaussian noise ``Σ``; the graph minimises
``½ Σ_f ‖r_f(x)‖²_Σf``. Each concrete factor implements only ``evaluate``
(its raw residual and right-perturbation Jacobians); whitening and
linearisation are shared, and so is an optional ``RobustLoss``, which replaces the
square for factors whose measurement may be plainly wrong.

The factor types needed for landmark SLAM reuse the very same building
blocks the filters use:

* ``PosePriorFactor``          : anchors the gauge (the first pose);
* ``BetweenFactor``            : a motion model's increment ``Δ(u)`` and ``Q(u)``;
* ``LandmarkObservationFactor``: an ``Observation``'s own ``linearize``;
* ``LandmarkPriorFactor``      : a landmark known beforehand.
"""
# src/slamkit/estimation/graph/factors.py

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.estimation.graph.values import Key, LandmarkKey, PoseKey, Values
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.probability.gaussian import GaussianNoise
from slamkit.probability.robust import RobustLoss, SquaredLoss
from slamkit.sensing.observation import Observation

__all__ = [
    "BetweenFactor",
    "Factor",
    "LandmarkFactor",
    "LandmarkObservationFactor",
    "LandmarkPriorFactor",
    "LinearizedFactor",
    "PosePriorFactor",
]


@dataclass(frozen=True, slots=True)
class LinearizedFactor:
    """Whitened ``r + Σ_k J_k δ_k`` at the current values."""

    keys: tuple[Key, ...]
    residual: Vector
    jacobians: tuple[Matrix, ...]


class Factor[S: Space](ABC):
    """A residual over ``keys`` with Gaussian ``noise``, judged by ``loss``."""

    def __init__(
        self,
        keys: tuple[Key, ...],
        noise: GaussianNoise,
        loss: RobustLoss | None = None,
    ) -> None:
        self._loss = loss if loss is not None else SquaredLoss()
        self._keys = keys
        self._noise = noise

    @property
    def keys(self) -> tuple[Key, ...]:
        return self._keys

    @property
    def noise(self) -> GaussianNoise:
        return self._noise

    @abstractmethod
    def evaluate(self, values: Values[S]) -> tuple[Vector, tuple[Matrix, ...]]:
        """Unwhitened residual and its Jacobians w.r.t. each key, in ``keys`` order."""

    def linearize(self, values: Values[S]) -> LinearizedFactor:
        residual, jacobians = self.evaluate(values)
        whitened = self._noise.whiten(residual)
        scale = math.sqrt(self._loss.weight(float(whitened @ whitened)))
        return LinearizedFactor(
            keys=self._keys,
            residual=Vector(scale * whitened),
            jacobians=tuple(
                Matrix(scale * self._noise.whiten_jacobian(j)) for j in jacobians
            ),
        )

    def error(self, values: Values[S]) -> float:
        """``½ ρ(‖r‖²_Σ)``; without a robust loss, ``½ ‖r‖²_Σ``."""
        residual, _ = self.evaluate(values)
        whitened = self._noise.whiten(residual)
        return self._loss.cost(float(whitened @ whitened))


class PosePriorFactor[S: Space](Factor[S]):
    """``r = x ⊖ x̄``: a Gaussian prior on one pose."""

    def __init__(
        self, key: PoseKey, prior: Pose[S, WorldFrame, BodyFrame], noise: GaussianNoise
    ) -> None:
        super().__init__((key,), noise)
        self._key = key
        self._prior = prior

    def evaluate(self, values: Values[S]) -> tuple[Vector, tuple[Matrix, ...]]:
        residual = values[self._key].ominus(self._prior)
        return residual, (self._prior.right_jacobian_inverse(residual),)


class BetweenFactor[S: Space](Factor[S]):
    """``r = (xᵢ⁻¹ ∘ xⱼ) ⊖ Δ``: a measured relative pose between two timesteps."""

    def __init__(
        self,
        first: PoseKey,
        second: PoseKey,
        measured: Pose[S, BodyFrame, BodyFrame],
        noise: GaussianNoise,
    ) -> None:
        super().__init__((first, second), noise)
        self._first = first
        self._second = second
        self._measured = measured

    @property
    def first(self) -> PoseKey:
        return self._first

    @property
    def second(self) -> PoseKey:
        return self._second

    @property
    def measured(self) -> Pose[S, BodyFrame, BodyFrame]:
        return self._measured

    def evaluate(self, values: Values[S]) -> tuple[Vector, tuple[Matrix, ...]]:
        xi, xj = values[self._first], values[self._second]
        residual = xi.between(xj).ominus(self._measured)
        jr_inv = self._measured.right_jacobian_inverse(residual)
        wrt_first = -(jr_inv @ xj.between(xi).adjoint())
        return residual, (Matrix(wrt_first), jr_inv)


class LandmarkFactor[S: Space](Factor[S]):
    """A factor about one landmark. The landmark can turn out to be another one, so
    these are the factors that can be re-keyed."""

    @property
    @abstractmethod
    def landmark(self) -> LandmarkKey: ...

    @abstractmethod
    def about(self, landmark: LandmarkKey) -> LandmarkFactor[S]:
        """The same constraint, on ``landmark`` instead."""


class LandmarkObservationFactor[S: Space](LandmarkFactor[S]):
    """``r = h(x, l) ⊖ z``: one observation of one landmark from one pose."""

    def __init__(
        self,
        pose: PoseKey,
        landmark: LandmarkKey,
        observation: Observation[S],
        loss: RobustLoss | None = None,
    ) -> None:
        noise = GaussianNoise(observation.noise_covariance)
        super().__init__((pose, landmark), noise, loss)
        self._pose = pose
        self._landmark = landmark
        self._observation = observation

    @property
    def landmark(self) -> LandmarkKey:
        return self._landmark

    def about(self, landmark: LandmarkKey) -> LandmarkObservationFactor[S]:
        return LandmarkObservationFactor(
            self._pose, landmark, self._observation, self._loss
        )

    def evaluate(self, values: Values[S]) -> tuple[Vector, tuple[Matrix, ...]]:
        linearization = self._observation.linearize(
            values[self._pose], values[self._landmark]
        )
        return Vector(-linearization.innovation), (
            linearization.wrt_pose,
            linearization.wrt_landmark,
        )


class LandmarkPriorFactor[S: Space](LandmarkFactor[S]):
    """``r = l ⊖ l̄``: a Gaussian prior on one landmark."""

    def __init__(
        self, key: LandmarkKey, prior: Point[S, WorldFrame], noise: GaussianNoise
    ) -> None:
        super().__init__((key,), noise)
        self._key = key
        self._prior = prior

    @property
    def landmark(self) -> LandmarkKey:
        return self._key

    def about(self, landmark: LandmarkKey) -> LandmarkPriorFactor[S]:
        return LandmarkPriorFactor(landmark, self._prior, self._noise)

    def evaluate(self, values: Values[S]) -> tuple[Vector, tuple[Matrix, ...]]:
        residual = values[self._key].ominus(self._prior)
        return residual, (Matrix(np.eye(residual.shape[0])),)
