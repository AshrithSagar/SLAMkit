"""
The Matplotlib we use
=====================
Matplotlib's own annotations leave the keyword arguments of most drawing methods
untyped. These protocols state the few methods the renderer calls, with the
arguments it passes, so that the renderer itself is checked as strictly as the
rest of the library.
"""
# src/slamkit/visualization/rendering/matplotlib_api.py

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.collections import Collection
from matplotlib.gridspec import SubplotSpec
from matplotlib.layout_engine import LayoutEngine
from matplotlib.legend import Legend
from matplotlib.patheffects import AbstractPathEffect

__all__ = [
    "AxesApi",
    "CanvasApi",
    "Dash",
    "PageApi",
    "Rgba",
]

type Dash = tuple[float, tuple[float, float]] | Literal["-"]
type Rgba = tuple[float, float, float, float]
type _Offset = tuple[float, float]
type _Place = str | tuple[str, str]


class AxesApi(Protocol):
    """The methods of ``Axes`` that draw or decorate."""

    @property
    def xaxis(self) -> Axis: ...

    @property
    def yaxis(self) -> Axis: ...

    def add_artist(self, a: Artist, /) -> Artist: ...

    def add_collection(
        self, collection: Collection, autolim: bool = ...
    ) -> Collection: ...

    def annotate(
        self,
        text: str,
        xy: _Offset,
        xytext: _Offset,
        *,
        xycoords: _Place = ...,
        textcoords: _Place = ...,
        color: str = ...,
        fontsize: float = ...,
        fontfamily: Sequence[str] = ...,
        ha: str = ...,
        va: str = ...,
        zorder: float = ...,
        path_effects: Sequence[AbstractPathEffect] = ...,
    ) -> Artist: ...

    def axhline(
        self, y: float, *, color: str, linewidth: float, linestyle: Dash
    ) -> Artist: ...

    def axvline(self, x: float, *, color: str, linewidth: float) -> Artist: ...

    def fill_between(
        self,
        x: npt.NDArray[np.float64],
        y1: npt.NDArray[np.float64],
        y2: npt.NDArray[np.float64],
        *,
        color: str,
        alpha: float,
        linewidth: float,
    ) -> Artist: ...

    def get_xlim(self) -> tuple[float, float]: ...

    def get_ylim(self) -> tuple[float, float]: ...

    def grid(
        self,
        visible: bool,
        *,
        axis: Literal["both", "x", "y"] = ...,
        color: str,
        linewidth: float,
    ) -> None: ...

    def margins(self, *, x: float) -> tuple[float, float] | None: ...

    def scatter(
        self,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        *,
        s: float,
        c: Sequence[Rgba],
        linewidths: float,
        zorder: float,
    ) -> Artist: ...

    def set_aspect(
        self, aspect: Literal["equal"], *, adjustable: Literal["box", "datalim"]
    ) -> None: ...

    def set_axis_off(self) -> None: ...

    def set_axisbelow(self, b: bool, /) -> None: ...

    def set_facecolor(self, color: str, /) -> None: ...

    def set_title(
        self,
        label: str,
        *,
        loc: Literal["left", "right"],
        color: str,
        fontsize: float,
        fontfamily: Sequence[str],
        fontweight: str = ...,
    ) -> Artist: ...

    def set_xlabel(
        self, xlabel: str, *, color: str, fontsize: float, fontfamily: Sequence[str]
    ) -> Artist: ...

    def set_xlim(self, left: float, right: float) -> tuple[float, float]: ...

    def set_ylim(self, bottom: float, top: float) -> tuple[float, float]: ...

    def tick_params(
        self,
        *,
        length: float = ...,
        labelsize: float = ...,
        labelcolor: str = ...,
        labelfontfamily: Sequence[str] = ...,
        labelbottom: bool = ...,
    ) -> None: ...


class PageApi(Protocol):
    """The methods of Matplotlib's ``Figure`` that draw or save."""

    def add_subplot(self, position: SubplotSpec, /) -> Axes: ...

    def get_dpi(self) -> float: ...

    def get_figheight(self) -> float: ...

    def get_figwidth(self) -> float: ...

    def legend(
        self,
        *,
        handles: Sequence[Artist],
        labels: Sequence[str],
        loc: Literal["upper left"],
        bbox_to_anchor: _Offset,
        ncols: int,
        frameon: bool,
        prop: dict[str, float | Sequence[str]],
        labelcolor: str,
        borderpad: float,
        borderaxespad: float,
        columnspacing: float,
        handlelength: float,
        handletextpad: float,
    ) -> Legend: ...

    def savefig(self, fname: Path, *, facecolor: str) -> None: ...

    def set_layout_engine(self, layout: LayoutEngine) -> None: ...

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        color: str,
        fontsize: float,
        fontfamily: Sequence[str],
        fontweight: str,
        va: str,
    ) -> Artist: ...


class CanvasApi(Protocol):
    """A canvas that keeps its pixels in memory."""

    def draw(self) -> None: ...

    def buffer_rgba(self) -> memoryview: ...
