"""
Renderers
=========
The seam between figures, which are data, and plotting libraries.
"""
# src/slamkit/visualization/rendering/base.py

from abc import ABC, abstractmethod
from pathlib import Path

from slamkit.visualization.figure import Animation, Figure
from slamkit.visualization.theme import Theme

__all__ = [
    "AnimationRenderer",
    "Renderer",
]


class Renderer[F](ABC):
    """Draws figures in one ``Theme`` with one library, whose own figure type is
    ``F``."""

    def __init__(self, theme: Theme | None = None) -> None:
        self._theme = theme if theme is not None else Theme.light()

    @property
    def theme(self) -> Theme:
        return self._theme

    @abstractmethod
    def render(self, figure: Figure) -> F:
        """The library's own figure, for further work or to show in a notebook."""

    @abstractmethod
    def save(self, figure: Figure, path: Path) -> None:
        """Write the figure to a file; the suffix decides the format."""


class AnimationRenderer(ABC):
    """Draws animations. Separate from ``Renderer``, because not every library that
    draws a page can also write a film."""

    @abstractmethod
    def animate(self, animation: Animation, path: Path) -> None:
        """Write the animation to a file; the suffix decides the format."""
