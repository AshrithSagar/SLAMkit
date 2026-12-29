"""
Matplotlib renderer
===================
Static figures (PNG, SVG, PDF) and animations (GIF, MP4).

Space is drawn without Matplotlib's 3D axes. A ``View`` projects everything onto
the page first, so the painter below is the only one, for both spaces: lines stay
vector graphics, covariance outlines are exact, and 2D and 3D look alike.
"""
# src/slamkit/visualization/rendering/matplotlib.py

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path as FilePath
from typing import ClassVar, override

import numpy as np
from matplotlib import font_manager
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure as MatplotlibFigure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from PIL import Image

from slamkit.core.arrays import Matrix
from slamkit.core.spaces import Space
from slamkit.visualization.bounds import Bounds
from slamkit.visualization.elements import (
    Cloud,
    LegendKey,
    Links,
    Mark,
    Markers,
    Note,
    Painter,
    Path,
    Region,
    Robot,
)
from slamkit.visualization.figure import (
    Animation,
    Band,
    Chart,
    Curve,
    Event,
    Figure,
    Level,
    PanelVisitor,
    Scene,
)
from slamkit.visualization.rendering.base import AnimationRenderer, Renderer
from slamkit.visualization.rendering.film import Film
from slamkit.visualization.rendering.matplotlib_api import (
    AxesApi,
    CanvasApi,
    PageApi,
)
from slamkit.visualization.theme import Style, Symbol, Theme
from slamkit.visualization.view import Floor, View

__all__ = [
    "MatplotlibRenderer",
]


class _ScenePainter[S: Space](Painter[S]):
    """Paints onto one ``Axes``, back to front, through a ``View``."""

    _ROBOT_SIZE: ClassVar[float] = 0.045
    """Relative to the diagonal of what is shown."""

    def __init__(
        self, axes: AxesApi, theme: Theme, view: View[S], bounds: Bounds
    ) -> None:
        self._axes = axes
        self._theme = theme
        self._view = view
        self._robot_size = self._ROBOT_SIZE * bounds.diagonal
        self._floor = view.floor(bounds)
        self._order = 2.0
        if self._floor is not None:
            self._paint_floor(self._floor)

    # ── Painter ───────────────────────────────────────────────────────────────

    def path(self, path: Path[S]) -> None:
        style, coordinates = self._theme[path.role], path.coordinates()
        if self._floor is not None and not style.dashed:
            shadow = self._floor.beneath(coordinates)
            self._line(shadow, self._theme.grid, 1.4)
        self._line(coordinates, style.color, style.width, style.opacity, style.dashed)

    def markers(self, markers: Markers[S]) -> None:
        style, coordinates = self._theme[markers.role], markers.coordinates()
        if self._floor is not None and style.symbol is Symbol.DISC and markers.points:
            feet = self._floor.beneath(coordinates)
            stems = [
                Matrix(np.stack(pair)) for pair in zip(coordinates, feet, strict=True)
            ]
            self._segments(stems, self._theme.grid, 0.8)
        page = self._view.project(coordinates)
        crossed = style.symbol is Symbol.CROSS
        self._add(
            Line2D(
                page[:, 0],
                page[:, 1],
                linestyle="none",
                marker="x" if crossed else "o",
                markersize=style.symbol_size,
                markerfacecolor=style.color,
                markeredgecolor=style.color if crossed else self._theme.surface,
                markeredgewidth=style.width if crossed else 0.8,
            )
        )

    def region(self, region: Region[S]) -> None:
        style = self._theme[region.role]
        outline = region.ellipsoid.project(self._view.basis).rings()[0]
        self._polygon(outline, style, wash=style.wash)
        if self._floor is not None:  # great circles give the outline some volume
            rings = region.ellipsoid.rings()
            self._segments(rings, style.color, 0.5, [0.45] * len(rings))

    def robot(self, robot: Robot[S]) -> None:
        color = self._theme[robot.role].color
        for face in robot.faces(self._robot_size):
            page = self._view.project(face)
            self._add(
                Polygon(
                    np.asarray(page),
                    closed=True,
                    facecolor=color,
                    edgecolor=self._theme.surface,
                    linewidth=0.7,
                    joinstyle="round",
                )
            )

    def cloud(self, cloud: Cloud[S]) -> None:
        if not cloud.points:
            return
        style = self._theme[cloud.role]
        page = self._view.project(cloud.coordinates())
        # Never quite invisible: a light particle is still a hypothesis.
        opacities = style.opacity * (0.15 + 0.85 * cloud.relative_weights())
        self._order += 0.01
        self._axes.scatter(
            page[:, 0],
            page[:, 1],
            s=(0.7 * style.symbol_size) ** 2,
            c=[to_rgba(style.color, float(a)) for a in opacities],
            linewidths=0.0,
            zorder=self._order,
        )

    def links(self, links: Links[S]) -> None:
        style = self._theme[links.role]
        rows = links.coordinates()
        self._segments(
            [Matrix(rows[i : i + 2]) for i in range(0, rows.shape[0], 2)],
            style.color,
            style.width,
            [style.opacity * link.strength for link in links.links],
        )

    def note(self, note: Note[S]) -> None:
        page = self._view.project(note.coordinates())
        self._write(page, note.text, self._theme.ink, 8.0, offset=(6.0, 6.0))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _paint_floor(self, floor: Floor) -> None:
        self._segments(floor.lines, self._theme.grid, 0.8)
        for tick in floor.ticks:
            page = self._view.project(Matrix(tick.position[None, :]))
            self._write(page, tick.text, self._theme.muted_ink, 7.0, centered=True)

    def _line(
        self,
        coordinates: Matrix,
        color: str,
        width: float,
        opacity: float = 1.0,
        dashed: bool = False,
    ) -> None:
        page = self._view.project(coordinates)
        self._add(
            Line2D(
                page[:, 0],
                page[:, 1],
                color=color,
                linewidth=width,
                alpha=opacity,
                linestyle=(0.0, (3.5, 2.0)) if dashed else "-",
                solid_capstyle="round",
                solid_joinstyle="round",
            )
        )

    def _segments(
        self,
        lines: Sequence[Matrix],
        color: str,
        width: float,
        opacities: Sequence[float] | None = None,
    ) -> None:
        shades = opacities if opacities is not None else [1.0] * len(lines)
        self._order += 0.01
        self._axes.add_collection(
            LineCollection(
                [np.asarray(self._view.project(line)) for line in lines],
                colors=[to_rgba(color, a) for a in shades],
                linewidths=width,
                zorder=self._order,
            ),
            autolim=False,
        )

    def _polygon(self, page: Matrix, style: Style, wash: float) -> None:
        self._add(
            Polygon(
                np.asarray(page),
                closed=True,
                facecolor=to_rgba(style.color, wash),
                edgecolor=to_rgba(style.color, 0.9),
                linewidth=0.9,
            )
        )

    def _write(
        self,
        page: Matrix,
        text: str,
        color: str,
        size: float,
        offset: tuple[float, float] = (0.0, 0.0),
        centered: bool = False,
    ) -> None:
        self._order += 0.01
        self._axes.annotate(
            text,
            (float(page[0, 0]), float(page[0, 1])),
            offset,
            textcoords="offset points",
            color=color,
            fontsize=size,
            fontfamily=self._theme.fonts,
            ha="center" if centered else "left",
            va="center" if centered else "bottom",
            zorder=self._order,
            path_effects=[withStroke(linewidth=2.5, foreground=self._theme.surface)],
        )

    def _add(self, artist: Line2D | Polygon) -> None:
        self._order += 0.01
        artist.set_zorder(self._order)
        self._axes.add_artist(artist)


class _PanelDrawer(PanelVisitor[None]):
    """Fills one ``Axes`` with one panel."""

    _MARGIN: ClassVar[float] = 0.04

    def __init__(self, axes: Axes, theme: Theme, over_chart: bool) -> None:
        self._spines = tuple(axes.spines.values())
        self._axes: AxesApi = axes
        self._theme = theme
        self._over_chart = over_chart
        """Whether a chart with the same horizontal axis is right below."""
        self._equal_aspect = False

    @override
    def scene[S: Space](self, scene: Scene[S]) -> None:
        axes, view = self._axes, scene.view
        self._prepare(scene.title, scene.note)
        extent = scene.extent
        painter = _ScenePainter(axes, self._theme, view, extent)
        for element in scene.elements:
            element.paint(painter)
        floor = view.floor(extent)
        if floor is None:
            shown = view.project(extent.corners())
            axes.grid(True, color=self._theme.grid, linewidth=0.8)
            for axis in (axes.xaxis, axes.yaxis):
                axis.set_major_locator(MaxNLocator(5))
                axis.set_major_formatter(FormatStrFormatter("%g m"))
        else:
            corners = [Matrix(tick.position[None, :]) for tick in floor.ticks]
            shown = view.project(
                Matrix(np.concatenate([*floor.lines, *corners, extent.corners()]))
            )
            axes.set_axis_off()
        page = Bounds.around([shown]).padded(self._MARGIN)
        axes.set_xlim(float(page.low[0]), float(page.high[0]))
        axes.set_ylim(float(page.low[1]), float(page.high[1]))
        self._equal_aspect = True

    def fit(self, width: float, height: float) -> None:
        """Give both axes the same scale in a panel of this size, by showing more of
        the world on one side rather than leaving the panel partly empty."""
        if not self._equal_aspect:
            return
        axes = self._axes
        (left, right), (bottom, top) = axes.get_xlim(), axes.get_ylim()
        scale = max((right - left) / width, (top - bottom) / height)
        x, y = (left + right) / 2.0, (bottom + top) / 2.0
        axes.set_xlim(x - scale * width / 2.0, x + scale * width / 2.0)
        axes.set_ylim(y - scale * height / 2.0, y + scale * height / 2.0)
        axes.set_aspect("equal", adjustable="box")

    @override
    def chart(self, chart: Chart) -> None:
        axes = self._axes
        self._prepare(chart.title, chart.note)
        axes.grid(True, axis="y", color=self._theme.grid, linewidth=0.8)
        axes.yaxis.set_major_locator(MaxNLocator(4))
        axes.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        for band in chart.bands:
            self._band(band)
        for level in chart.levels:
            self._level(level)
        for event in chart.events:
            self._event(event)
        for curve in chart.curves:
            self._curve(curve)
        if chart.x_range is not None:
            axes.set_xlim(*chart.x_range)
        else:
            axes.margins(x=0.0)
        if chart.y_range is not None:
            axes.set_ylim(*chart.y_range)
        if self._over_chart:
            axes.tick_params(labelbottom=False)
        else:
            axes.set_xlabel(
                chart.x_label,
                color=self._theme.muted_ink,
                fontsize=8.0,
                fontfamily=self._theme.fonts,
            )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _prepare(self, title: str, note: str) -> None:
        axes = self._axes
        axes.set_facecolor(self._theme.surface)
        axes.set_axisbelow(True)
        for spine in self._spines:
            spine.set_visible(False)
        axes.tick_params(
            length=0.0,
            labelsize=7.5,
            labelcolor=self._theme.muted_ink,
            labelfontfamily=self._theme.fonts,
        )
        axes.set_title(
            title,
            loc="left",
            color=self._theme.ink,
            fontsize=9.5,
            fontfamily=self._theme.fonts,
            fontweight=self._theme.title_weight,
        )
        axes.set_title(
            note,
            loc="right",
            color=self._theme.muted_ink,
            fontsize=8.0,
            fontfamily=self._theme.fonts,
        )

    def _curve(self, curve: Curve) -> None:
        style = self._theme[curve.role]
        self._axes.add_artist(
            Line2D(
                curve.x,
                curve.y,
                color=style.color,
                linewidth=style.width,
                solid_joinstyle="round",
            )
        )
        if len(curve.x) > 0:
            self._name_end(curve.label, float(curve.y[-1]))

    def _band(self, band: Band) -> None:
        color = self._theme[band.role].color
        wash = self._theme[band.role].wash
        self._axes.fill_between(
            band.x, band.low, band.high, color=color, alpha=wash, linewidth=0.0
        )
        self._name_end(band.label, float(band.high[-1]))

    def _level(self, level: Level) -> None:
        self._axes.axhline(
            level.value,
            color=self._theme.muted_ink,
            linewidth=1.0 if level.label else 0.6,
            linestyle=(0.0, (4.0, 3.0)) if level.label else "-",
        )
        self._name_end(level.label, level.value)

    def _event(self, event: Event) -> None:
        self._axes.axvline(event.x, color=self._theme.muted_ink, linewidth=0.8)
        self._axes.annotate(
            event.label,
            (event.x, 1.0),
            (-4.0, -2.0),
            xycoords=("data", "axes fraction"),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8.0,
            fontfamily=self._theme.fonts,
            color=self._theme.ink,
        )

    def _name_end(self, name: str, height: float) -> None:
        if not name:
            return
        self._axes.annotate(
            name,
            (1.0, height),
            (4.0, 0.0),
            xycoords=("axes fraction", "data"),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            fontfamily=self._theme.fonts,
            color=self._theme.muted_ink,
        )


class _Header:
    """The title, subtitle and legend above the panels, set flush left."""

    _MARGIN: ClassVar[float] = 0.14
    """Inches around the page."""

    def __init__(self, page: PageApi, theme: Theme) -> None:
        self._page = page
        self._theme = theme
        self._used = self._MARGIN

    def draw(self, figure: Figure) -> float:
        """Draws it and returns its height in inches."""
        self._text(figure.title, self._theme.ink, 12.5, self._theme.title_weight, 0.25)
        self._text(figure.subtitle, self._theme.muted_ink, 9.0, "normal", 0.2)
        self._legend(figure.legend())
        return self._used

    def _text(
        self, text: str, color: str, size: float, weight: str, height: float
    ) -> None:
        if not text:
            return
        x, y = self._position()
        self._page.text(
            x,
            y,
            text,
            color=color,
            fontsize=size,
            fontfamily=self._theme.fonts,
            fontweight=weight,
            va="top",
        )
        self._used += height

    def _legend(self, keys: Sequence[LegendKey]) -> None:
        if not keys:
            return
        available = self._page.get_figwidth() - 2.0 * self._MARGIN
        for columns in range(len(keys), 0, -1):
            legend = self._page.legend(
                handles=[self._handle(key) for key in keys],
                labels=[key.label for key in keys],
                loc="upper left",
                bbox_to_anchor=self._position(),
                ncols=columns,
                frameon=False,
                prop={"family": self._theme.fonts, "size": 8.0},
                labelcolor=self._theme.muted_ink,
                borderpad=0.0,
                borderaxespad=0.0,
                columnspacing=1.6,
                handlelength=1.8,
                handletextpad=0.6,
            )
            legend.set_in_layout(False)
            box = legend.get_window_extent()
            if box.width / self._page.get_dpi() <= available or columns == 1:
                self._used += box.height / self._page.get_dpi() + 0.08
                return
            legend.remove()

    def _handle(self, key: LegendKey) -> Artist:
        style = self._theme[key.role]
        if key.mark is Mark.AREA:
            return Patch(
                facecolor=to_rgba(style.color, style.wash),
                edgecolor=to_rgba(style.color, 0.9),
                linewidth=0.9,
            )
        if key.mark is Mark.LINE:
            return Line2D(
                [],
                [],
                color=style.color,
                linewidth=style.width,
                linestyle=(0.0, (3.5, 2.0)) if style.dashed else "-",
            )
        crossed = style.symbol is Symbol.CROSS
        return Line2D(
            [],
            [],
            linestyle="none",
            marker="x" if crossed else "o",
            markersize=style.symbol_size,
            markerfacecolor=style.color,
            markeredgecolor=style.color if crossed else self._theme.surface,
            markeredgewidth=style.width if crossed else 0.8,
        )

    def _position(self) -> tuple[float, float]:
        width, height = self._page.get_figwidth(), self._page.get_figheight()
        return self._MARGIN / width, 1.0 - self._used / height


class MatplotlibRenderer(Renderer[MatplotlibFigure], AnimationRenderer):
    """Draws figures for papers and pages, and films of runs."""

    def __init__(self, theme: Theme | None = None, dpi: float = 200.0) -> None:
        super().__init__(self._with_installed_font(theme or Theme.light()))
        self._dpi = dpi

    def render(self, figure: Figure) -> MatplotlibFigure:
        page = MatplotlibFigure(
            figsize=figure.size, dpi=self._dpi, facecolor=self.theme.surface
        )
        FigureCanvasAgg(page)
        header = _Header(page, self.theme).draw(figure)
        engine = ConstrainedLayoutEngine(
            w_pad=0.08,
            h_pad=0.08,
            wspace=0.03,
            hspace=0.03,
            rect=(0.0, 0.0, 1.0, 1.0 - header / figure.size[1]),
        )
        self._attach(page, engine)
        drawers = self._draw_panels(page, figure)
        engine.execute(page)  # only now is it known how large each panel is
        for axes, drawer in drawers:
            box = axes.get_position()
            drawer.fit(box.width * figure.size[0], box.height * figure.size[1])
        return page

    def save(self, figure: Figure, path: FilePath) -> None:
        self._write(self.render(figure), path)

    def animate(self, animation: Animation, path: FilePath) -> None:
        Film.for_path(path).write(
            self._images(animation),
            path,
            animation.frames_per_second,
            animation.hold_seconds,
        )

    def _images(self, animation: Animation) -> Iterator[Image.Image]:
        for figure in animation.frames:
            canvas: CanvasApi = FigureCanvasAgg(self.render(figure))
            canvas.draw()
            yield Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")

    def _write(self, page: PageApi, path: FilePath) -> None:
        page.savefig(path, facecolor=self.theme.surface)

    def _draw_panels(
        self, page: MatplotlibFigure, figure: Figure
    ) -> list[tuple[Axes, _PanelDrawer]]:
        widths = [column.width for column in figure.columns]
        outer = GridSpec(1, len(widths), figure=page, width_ratios=widths)
        drawers: list[tuple[Axes, _PanelDrawer]] = []
        for i, column in enumerate(figure.columns):
            inner = GridSpecFromSubplotSpec(len(column.panels), 1, outer[0, i])
            for j, panel in enumerate(column.panels):
                below = column.panels[j + 1 : j + 2]
                axes = page.add_subplot(inner[j, 0])
                drawer = _PanelDrawer(
                    axes,
                    self.theme,
                    over_chart=isinstance(panel, Chart)
                    and any(isinstance(p, Chart) for p in below),
                )
                panel.accept(drawer)
                drawers.append((axes, drawer))
        return drawers

    @staticmethod
    def _attach(page: PageApi, engine: ConstrainedLayoutEngine) -> None:
        page.set_layout_engine(engine)

    @staticmethod
    def _with_installed_font(theme: Theme) -> Theme:
        """Matplotlib warns about every font and weight it cannot find, so settle on
        ones that exist."""
        weights: dict[str, set[str | int]] = {}
        for font in font_manager.fontManager.ttflist:
            weights.setdefault(font.name, set()).add(font.weight)
        family = next((f for f in theme.fonts if f in weights), "DejaVu Sans")
        exact = not {"semibold", 600}.isdisjoint(weights.get(family, ()))
        return replace(
            theme, fonts=(family,), title_weight="semibold" if exact else "bold"
        )
