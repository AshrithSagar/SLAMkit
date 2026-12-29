"""
Figures
=======
What goes on a page: panels, each a ``Scene`` in some space or a ``Chart`` over
time, arranged in columns. All of it is plain data. A ``Renderer`` turns it into
a picture.
"""
# src/slamkit/visualization/figure.py

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Space
from slamkit.visualization.bounds import Bounds
from slamkit.visualization.elements import LegendKey, SceneElement
from slamkit.visualization.role import Role
from slamkit.visualization.view import View

__all__ = [
    "Animation",
    "Band",
    "Chart",
    "Column",
    "Curve",
    "Event",
    "Figure",
    "Level",
    "Panel",
    "PanelVisitor",
    "Scene",
]


class PanelVisitor[T](ABC):
    """Does something with a panel that depends on its kind."""

    @abstractmethod
    def scene[S: Space](self, scene: Scene[S]) -> T: ...

    @abstractmethod
    def chart(self, chart: Chart) -> T: ...


class Panel(ABC):
    """One picture within a figure."""

    __slots__ = ()

    @abstractmethod
    def accept[T](self, visitor: PanelVisitor[T]) -> T: ...

    def legend(self) -> tuple[LegendKey, ...]:
        """What the panel's marks mean, without repetition."""
        return ()


@dataclass(frozen=True, slots=True)
class Scene[S: Space](Panel):
    """Elements in one space, painted in order, and how to look at them."""

    elements: tuple[SceneElement[S], ...]
    view: View[S]
    title: str = ""
    note: str = ""
    """A short remark or measurement, shown beside the title."""
    bounds: Bounds | None = None
    """What to show; everything, if not given. Fix it to compare scenes."""

    def accept[T](self, visitor: PanelVisitor[T]) -> T:
        return visitor.scene(self)

    def legend(self) -> tuple[LegendKey, ...]:
        # An element without points, such as no observations, leaves no mark.
        drawn = (e for e in self.elements if e.coordinates().shape[0] > 0)
        keys = (element.legend_key() for element in drawn)
        return LegendKey.arranged(key for key in keys if key is not None)

    @property
    def extent(self) -> Bounds:
        if self.bounds is not None:
            return self.bounds
        return Bounds.around(element.coordinates() for element in self.elements)

    def outline(self) -> Matrix:
        """Points that a page showing the whole scene has to contain. Fixed bounds
        count in full. Otherwise only what is there does: from the side, the corners
        of a box around it would lie far outside."""
        if self.bounds is not None:
            return self.bounds.corners()
        filled = [element.coordinates() for element in self.elements]
        return Matrix(np.concatenate([rows for rows in filled if rows.shape[0] > 0]))

    @staticmethod
    def aligned[T: Space](scenes: Iterable[Scene[T]]) -> tuple[Scene[T], ...]:
        """The same scenes, all showing the same part of the world."""
        scenes = tuple(scenes)
        shared = Bounds.around(
            corners for s in scenes for corners in (s.extent.corners(),)
        )
        return tuple(replace(scene, bounds=shared) for scene in scenes)


@dataclass(frozen=True, slots=True)
class Curve:
    """A quantity over time."""

    role: Role
    x: Vector
    y: Vector
    label: str = ""
    """Written at the curve's end, if given."""


@dataclass(frozen=True, slots=True)
class Band:
    """A range over time, drawn as a wash behind the curves."""

    role: Role
    x: Vector
    low: Vector
    high: Vector
    label: str = ""


@dataclass(frozen=True, slots=True)
class Level:
    """A constant to compare a curve with."""

    value: float
    label: str = ""


@dataclass(frozen=True, slots=True)
class Event:
    """A moment worth pointing out."""

    x: float
    label: str = ""


@dataclass(frozen=True, slots=True)
class Chart(Panel):
    """Quantities over a common horizontal axis."""

    curves: tuple[Curve, ...]
    bands: tuple[Band, ...] = ()
    levels: tuple[Level, ...] = ()
    events: tuple[Event, ...] = ()
    title: str = ""
    note: str = ""
    x_label: str = "step"
    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None

    def accept[T](self, visitor: PanelVisitor[T]) -> T:
        return visitor.chart(self)


@dataclass(frozen=True, slots=True)
class Column:
    """Panels stacked on top of each other, equally high."""

    panels: tuple[Panel, ...]
    width: float = 1.0
    """Relative to the other columns."""


@dataclass(frozen=True, slots=True)
class Figure:
    """A page of panels with a common title and legend."""

    columns: tuple[Column, ...]
    title: str = ""
    subtitle: str = ""
    size: tuple[float, float] = (7.0, 5.0)
    """Width and height in inches."""
    reserved: tuple[LegendKey, ...] = ()
    """Legend entries to list even if no panel needs them."""

    @classmethod
    def grid(
        cls,
        panels: Iterable[Panel],
        columns: int,
        title: str = "",
        subtitle: str = "",
        size: tuple[float, float] = (7.0, 5.0),
    ) -> Figure:
        """Equal panels, filled row by row."""
        filled = tuple(panels)
        return cls(
            tuple(Column(filled[i::columns]) for i in range(columns)),
            title,
            subtitle,
            size,
        )

    def __iter__(self) -> Iterator[Panel]:
        return (panel for column in self.columns for panel in column.panels)

    def legend(self) -> tuple[LegendKey, ...]:
        """One legend for all panels."""
        needed = (key for panel in self for key in panel.legend())
        return LegendKey.arranged((*self.reserved, *needed))


@dataclass(frozen=True, slots=True)
class Animation:
    """Figures of equal layout, shown one after another.

    Every frame gets the legend of the whole film. Otherwise entries would appear,
    and push the others aside, whenever something new comes into the picture.
    """

    frames: tuple[Figure, ...]
    frames_per_second: float = 12.0
    hold_seconds: float = 2.0
    """How long the last frame stays before the animation repeats."""

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError("an animation needs at least one frame")
        keys = LegendKey.arranged(k for frame in self.frames for k in frame.legend())
        frames = tuple(replace(frame, reserved=keys) for frame in self.frames)
        object.__setattr__(self, "frames", frames)
