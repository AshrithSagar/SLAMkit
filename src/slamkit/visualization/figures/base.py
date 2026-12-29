"""
Figure builders
===============
"""
# src/slamkit/visualization/figures/base.py

from abc import ABC, abstractmethod

from slamkit.visualization.figure import Animation, Figure

__all__ = [
    "AnimationBuilder",
    "FigureBuilder",
]


class FigureBuilder(ABC):
    """Tells one thing about a run, as a figure. Knows no plotting library."""

    @abstractmethod
    def build(self) -> Figure: ...


class AnimationBuilder(ABC):
    """Tells one thing about a run as it unfolds."""

    @abstractmethod
    def build(self) -> Animation: ...
