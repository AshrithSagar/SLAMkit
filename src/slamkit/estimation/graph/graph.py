"""
Factor graph
============
"""
# src/slamkit/estimation/graph/graph.py

from collections.abc import Iterator, Sequence
from typing import TypeGuard

from slamkit.core.spaces import Space
from slamkit.estimation.graph.factors import Factor, LandmarkFactor
from slamkit.estimation.graph.values import LandmarkKey, Values

__all__ = [
    "FactorGraph",
]


class FactorGraph[S: Space]:
    """A collection of factors defining ``½ Σ_f ‖r_f(x)‖²_Σf``."""

    def __init__(self, factors: Sequence[Factor[S]] = ()) -> None:
        self._factors: list[Factor[S]] = list(factors)

    def add(self, factor: Factor[S]) -> None:
        self._factors.append(factor)

    def rekey(self, old: LandmarkKey, new: LandmarkKey) -> None:
        """Let everything that was about landmark ``old`` be about ``new``."""
        self._factors = [
            factor.about(new) if self._is_about(factor, old) else factor
            for factor in self._factors
        ]

    def drop(self, landmark: LandmarkKey) -> None:
        """Delete every factor about ``landmark``."""
        self._factors = [f for f in self._factors if not self._is_about(f, landmark)]

    @property
    def factors(self) -> Sequence[Factor[S]]:
        return tuple(self._factors)

    def __iter__(self) -> Iterator[Factor[S]]:
        return iter(self._factors)

    def __len__(self) -> int:
        return len(self._factors)

    def error(self, values: Values[S]) -> float:
        return sum(factor.error(values) for factor in self._factors)

    @staticmethod
    def _is_about(
        factor: Factor[S], landmark: LandmarkKey
    ) -> TypeGuard[LandmarkFactor[S]]:
        return isinstance(factor, LandmarkFactor) and factor.landmark == landmark
