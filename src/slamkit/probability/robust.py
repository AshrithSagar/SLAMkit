"""
Robust losses
=============
How much a residual may pull.

Least squares takes noise to be Gaussian, and then a reading ten deviations off is
as good as impossible: the estimate gives way until it is not. Real readings can be
plainly wrong. A robust loss grows more slowly than the square, so that beyond some
distance a residual pulls less the larger it is, or at least no harder.

Every loss is written in the squared Mahalanobis distance ``d²`` of the residual, and
equals the square for small ones. A solver of least squares can use it by weighting
each residual by ``weight(d²)`` (iteratively reweighted least squares).
"""
# src/slamkit/probability/robust.py

import math
from abc import ABC, abstractmethod
from typing import final

__all__ = [
    "CauchyLoss",
    "HuberLoss",
    "RobustLoss",
    "SquaredLoss",
]


class RobustLoss(ABC):
    """``ρ(d²)``, with ``ρ(d²) ≈ d²`` for small ``d``."""

    @abstractmethod
    def cost(self, squared_distance: float) -> float:
        """``½ ρ(d²)``."""

    @abstractmethod
    def weight(self, squared_distance: float) -> float:
        """``ρ'(d²)``, in ``(0, 1]``: how much the residual counts, 1 being in full."""


@final
class SquaredLoss(RobustLoss):
    """Plain least squares: every residual counts in full."""

    def cost(self, squared_distance: float) -> float:
        return 0.5 * squared_distance

    def weight(self, squared_distance: float) -> float:
        return 1.0


class _ScaledLoss(RobustLoss):
    """A loss that starts to differ from the square around ``d = scale``."""

    def __init__(self, scale: float) -> None:
        if not scale > 0.0:
            raise ValueError("scale must be positive")
        self._scale = scale


@final
class HuberLoss(_ScaledLoss):
    """The square up to ``scale`` and linear beyond: no residual pulls harder than one
    at ``scale``, but none is ever ignored. Convex, so it adds no local optima."""

    def __init__(self, scale: float = 1.345) -> None:
        super().__init__(scale)

    def cost(self, squared_distance: float) -> float:
        distance = math.sqrt(squared_distance)
        if distance <= self._scale:
            return 0.5 * squared_distance
        return self._scale * (distance - 0.5 * self._scale)

    def weight(self, squared_distance: float) -> float:
        distance = math.sqrt(squared_distance)
        return 1.0 if distance <= self._scale else self._scale / distance


@final
class CauchyLoss(_ScaledLoss):
    """Grows like a logarithm: beyond ``scale`` a residual pulls less the larger it is,
    and a hopeless one hardly at all. The price is that it is not convex. If the
    estimate is far off, it is the correct readings that look hopeless."""

    def __init__(self, scale: float = 2.385) -> None:
        super().__init__(scale)

    def cost(self, squared_distance: float) -> float:
        square = self._scale**2
        return 0.5 * square * math.log1p(squared_distance / square)

    def weight(self, squared_distance: float) -> float:
        return 1.0 / (1.0 + squared_distance / self._scale**2)
