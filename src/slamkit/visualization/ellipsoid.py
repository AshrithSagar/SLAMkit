"""
Ellipsoids
==========
Confidence regions of Gaussians, in any number of dimensions.
"""
# src/slamkit/visualization/ellipsoid.py

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.probability.chi_square import ChiSquare
from slamkit.probability.covariance import Covariance

__all__ = [
    "Ellipsoid",
]


@dataclass(frozen=True, slots=True)
class Ellipsoid:
    """The points ``x`` with ``(x - c)ᵀ Σ⁻¹ (x - c) ≤ scale²``.

    ``of`` picks the scale so that the region holds a stated share of the
    probability. That scale depends on the dimension: 95% takes 2.45 standard
    deviations in the plane and 2.80 in space.
    """

    center: Vector
    covariance: Matrix
    scale: float

    @classmethod
    def of(cls, mean: Vector, covariance: Matrix, confidence: float) -> Ellipsoid:
        quantile = ChiSquare.quantile(confidence, mean.shape[0])
        return cls(mean, covariance, math.sqrt(quantile))

    def project(self, basis: Matrix) -> Ellipsoid:
        """The outline of the region seen along parallel rays, onto the rows of
        ``basis``. The shadow of an ellipsoid is an ellipsoid of the projected
        covariance, *at the same scale*, so no approximation is involved."""
        return Ellipsoid(
            Vector(basis @ self.center),
            Covariance.propagate(basis, self.covariance),
            self.scale,
        )

    def semi_axes(self) -> Matrix:
        """The principal half-axes, one per column."""
        values, vectors = np.linalg.eigh(Covariance.symmetrize(self.covariance))
        return Matrix(vectors * (self.scale * np.sqrt(np.clip(values, 0.0, None))))

    def rings(self, samples: int = 64) -> tuple[Matrix, ...]:
        """A closed ellipse through each pair of principal axes: the outline in the
        plane, three great circles in space. One point per row."""
        angles = np.linspace(0.0, 2.0 * math.pi, samples)
        axes = self.semi_axes().T
        return tuple(
            Matrix(
                self.center + np.outer(np.cos(angles), a) + np.outer(np.sin(angles), b)
            )
            for a, b in combinations(axes, 2)
        )
