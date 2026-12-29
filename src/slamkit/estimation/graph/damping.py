"""
Damping
=======
What Levenberg-Marquardt adds to the diagonal of ``H`` to keep a step short.

The strength ``λ`` is the optimiser's business. A ``Damping`` says how it is
spread over the variables, which decides the directions a cautious step may still
move in.
"""
# src/slamkit/estimation/graph/damping.py

from abc import ABC, abstractmethod
from typing import final

import numpy as np

from slamkit.core.arrays import Vector

__all__ = [
    "Damping",
    "ScaledDamping",
    "UniformDamping",
]


class Damping(ABC):
    """How damping is spread over the variables."""

    @abstractmethod
    def weights(self, diagonal: Vector) -> Vector:
        """What to add to ``diagonal``, the diagonal of ``H``, per unit of ``λ``."""


@final
class UniformDamping(Damping):
    """The same for every variable: ``H + λ I`` (Levenberg).

    A pose is held tightly by its neighbours, but bending a long chain of poses
    costs almost nothing. Such a direction is soft although every diagonal entry of
    ``H`` is large. Here ``λ`` is small next to those entries, so the chain can still
    swing round to close a loop.

    It adds metres to radians, so the unit of length matters.
    """

    def weights(self, diagonal: Vector) -> Vector:
        return Vector(np.ones_like(diagonal))


@final
class ScaledDamping(Damping):
    """In proportion to the diagonal: ``H + λ diag(H)`` (Marquardt).

    Independent of the units, but it holds back most where the entries of ``H`` are
    large, and with them the soft directions of a long chain.
    """

    def weights(self, diagonal: Vector) -> Vector:
        return diagonal
