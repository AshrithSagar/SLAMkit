"""
Resampling
==========
Strategies for drawing a new particle set in proportion to the weights.

All of them copy a particle ``N·w`` times on average. They differ in how far a single
draw can be from that average, and every needless deviation loses particles that were
worth keeping.
"""
# src/slamkit/estimation/particle/resampling.py

from abc import ABC, abstractmethod

import numpy as np

from slamkit.core.arrays import Vector

__all__ = [
    "MultinomialResampler",
    "PositionalResampler",
    "Resampler",
    "ResidualResampler",
    "StratifiedResampler",
    "SystematicResampler",
]


class Resampler(ABC):
    """Draws ``len(weights)`` particle indices, each with probability ∝ its weight."""

    def indices(self, weights: Vector, rng: np.random.Generator) -> list[int]:
        if weights.ndim != 1 or weights.shape[0] == 0:
            raise ValueError("weights must be a non-empty 1-D array")
        total = float(np.sum(weights))
        if not total > 0.0:
            raise ValueError("weights must have a positive sum")
        return self.draw(Vector(weights / total), weights.shape[0], rng)

    @abstractmethod
    def draw(
        self, probabilities: Vector, count: int, rng: np.random.Generator
    ) -> list[int]:
        """``count`` indices, for ``probabilities`` that sum to one."""


class PositionalResampler(Resampler):
    """Lays the probabilities end to end on ``[0, 1)`` and picks the particles that
    some positions fall on. Subclasses choose the positions."""

    def draw(
        self, probabilities: Vector, count: int, rng: np.random.Generator
    ) -> list[int]:
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.0  # guard against round-off leaving the last bin short
        positions = self._positions(count, rng)
        return [int(i) for i in np.searchsorted(cumulative, positions, side="right")]

    @abstractmethod
    def _positions(self, count: int, rng: np.random.Generator) -> Vector:
        """``count`` sorted-or-unsorted sample points in ``[0, 1)``."""


class MultinomialResampler(PositionalResampler):
    """Independent draws. Simple, but the highest-variance choice."""

    def _positions(self, count: int, rng: np.random.Generator) -> Vector:
        return Vector(rng.random(count))


class StratifiedResampler(PositionalResampler):
    """One independent draw from each of ``N`` equal strata: ``(uₖ + k) / N``.

    Never has a higher variance than independent draws. ``SystematicResampler`` has
    no such guarantee, because its single offset ties all the draws together.
    """

    def _positions(self, count: int, rng: np.random.Generator) -> Vector:
        return Vector((rng.random(count) + np.arange(count)) / count)


class SystematicResampler(PositionalResampler):
    """One random offset, then evenly spaced points: ``(u + k) / N``.
    Low variance and ``O(N)``; the usual default."""

    def _positions(self, count: int, rng: np.random.Generator) -> Vector:
        return Vector((rng.random() + np.arange(count)) / count)


class ResidualResampler(Resampler):
    """Copies each particle ``⌊N·w⌋`` times for certain, and leaves only the places
    that remain to chance. ``rest`` fills those, in proportion to what the rounding
    has cut off; the textbook choice is independent draws.
    """

    def __init__(self, rest: Resampler | None = None) -> None:
        self._rest = rest if rest is not None else MultinomialResampler()

    def draw(
        self, probabilities: Vector, count: int, rng: np.random.Generator
    ) -> list[int]:
        expected = count * probabilities
        # A weight of exactly k/N must not lose a copy to round-off.
        copies = np.floor(expected + 1e-9 * count).astype(np.int64)
        certain = [int(i) for i in np.repeat(np.arange(len(copies)), copies)]
        missing = count - len(certain)
        if missing <= 0:
            return certain[:count]
        residual = np.maximum(expected - copies, 0.0)
        share = Vector(residual / np.sum(residual))
        return certain + self._rest.draw(share, missing, rng)
