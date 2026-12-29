"""
Bounds
======
Axis-aligned boxes, for deciding what a view has to show.
"""
# src/slamkit/visualization/bounds.py

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from slamkit.core.arrays import Matrix, Vector

__all__ = [
    "Bounds",
]


@dataclass(frozen=True, slots=True)
class Bounds:
    """The box between two opposite corners, in any number of dimensions."""

    low: Vector
    high: Vector

    @classmethod
    def around(cls, coordinates: Iterable[Matrix]) -> Bounds:
        """The smallest box around all rows of all ``coordinates``."""
        filled = [block for block in coordinates if block.shape[0] > 0]
        if not filled:
            raise ValueError("cannot put bounds around nothing")
        rows = np.concatenate(filled)
        return cls(Vector(rows.min(axis=0)), Vector(rows.max(axis=0)))

    @property
    def size(self) -> Vector:
        return Vector(self.high - self.low)

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.size))

    def padded(self, fraction: float) -> Bounds:
        """Grown on every side by ``fraction`` of the longest side."""
        margin = fraction * float(self.size.max(initial=0.0))
        return Bounds(Vector(self.low - margin), Vector(self.high + margin))

    def corners(self) -> Matrix:
        """Every corner of the box, one per row."""
        axes = [np.array(pair) for pair in zip(self.low, self.high, strict=True)]
        return Matrix(np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, len(axes)))
