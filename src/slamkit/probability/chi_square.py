"""
Chi-square
==========
Quantiles of the χ² distribution, for gating Mahalanobis distances.
"""
# src/slamkit/probability/chi_square.py

import math
from functools import cache
from statistics import NormalDist
from typing import final

from slamkit.core.namespace import Namespace

__all__ = [
    "ChiSquare",
]


@final
class ChiSquare(Namespace):
    """The χ² distribution without SciPy, to within round-off.

    Quantiles have a closed form for one and two degrees of freedom, the dimensions
    of bearing and of range-bearing / point innovations. Beyond that the
    distribution function is inverted numerically. An associator asks for the same
    few quantiles over and over, so the results are kept.
    """

    @staticmethod
    def quantile(probability: float, dof: int) -> float:
        """The value ``x`` with ``P(χ²_dof ≤ x) = probability``."""
        if not 0.0 < probability < 1.0:
            raise ValueError("probability must lie in (0, 1)")
        if dof < 1:
            raise ValueError("dof must be at least 1")
        if dof == 1:  # χ²₁ is a squared standard normal
            return NormalDist().inv_cdf(0.5 + probability / 2.0) ** 2
        if dof == 2:  # χ²₂ is exponential with mean 2
            return -2.0 * math.log1p(-probability)
        return _Inversion.quantile(probability, dof)

    @staticmethod
    def cdf(x: float, dof: int) -> float:
        """``P(χ²_dof ≤ x)``: the regularised incomplete gamma function
        ``P(a, y)`` at ``a = dof / 2`` and ``y = x / 2``, from its power series
        ``yᵃ e⁻ʸ / Γ(a+1) · (1 + y/(a+1) + y²/((a+1)(a+2)) + …)``."""
        if dof < 1:
            raise ValueError("dof must be at least 1")
        if x <= 0.0:
            return 0.0
        a, y = dof / 2.0, x / 2.0
        total = term = 1.0
        factor = a
        while term > 1e-17 * total:
            factor += 1.0
            term *= y / factor
            total += term
        log_scale = a * math.log(y) - y - math.lgamma(a + 1.0)
        return min(1.0, math.exp(log_scale + math.log(total)))


@final
class _Inversion(Namespace):
    @staticmethod
    @cache
    def quantile(probability: float, dof: int) -> float:
        """By bisection: slower than Newton's method, but it cannot miss, and each
        quantile is only computed once."""
        low, high = 0.0, float(dof)
        while ChiSquare.cdf(high, dof) < probability:
            low, high = high, 2.0 * high
        while low < (middle := 0.5 * (low + high)) < high:
            if ChiSquare.cdf(middle, dof) < probability:
                low = middle
            else:
                high = middle
        return high
