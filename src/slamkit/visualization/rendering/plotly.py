"""
Plotly renderer
===============
Interactive figures: a web page to turn, zoom and hover over.

A Plotly figure is a JSON document, so this module writes that document and needs
Plotly itself only to put it in a page. Plotly ships without type annotations.
This way they are missed in a single call.
"""
# src/slamkit/visualization/rendering/plotly.py

import json
from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path as FilePath
from typing import ClassVar, Protocol, override

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Space
from slamkit.visualization.bounds import Bounds
from slamkit.visualization.elements import (
    Cloud,
    LegendKey,
    Links,
    Markers,
    Note,
    Painter,
    Path,
    Region,
    Robot,
)
from slamkit.visualization.figure import Chart, Column, Figure, PanelVisitor, Scene
from slamkit.visualization.rendering.base import Renderer
from slamkit.visualization.role import Role
from slamkit.visualization.theme import Symbol, Theme

__all__ = [
    "Json",
    "PlotlyRenderer",
]

type Json = str | float | bool | None | Sequence[Json] | Mapping[str, Json]


class _HtmlWriter(Protocol):
    """``plotly.io.to_html``, as far as it is used here."""

    def __call__(
        self,
        fig: Mapping[str, Json],
        *,
        config: Mapping[str, Json],
        include_plotlyjs: bool | str,
        full_html: bool,
    ) -> str: ...


class _Document:
    """A Plotly figure being put together."""

    def __init__(self, theme: Theme) -> None:
        self.theme = theme
        self.traces: list[Json] = []
        self.layout: dict[str, Json] = {}
        self.annotations: list[Json] = []
        self._explained: set[str] = set()

    def add(
        self,
        place: Mapping[str, Json],
        trace: Mapping[str, Json],
        key: LegendKey | None,
    ) -> None:
        """Add a trace. Traces with the same legend entry are switched on and off
        together, and only the first of them is listed."""
        entry: dict[str, Json] = {"showlegend": False}
        if key is not None:
            entry = {
                "name": key.label,
                "legendgroup": key.label,
                "legendrank": key.rank + 1,
                "showlegend": key.label not in self._explained,
            }
            self._explained.add(key.label)
        self.traces.append({"hoverinfo": "skip", **entry, **place, **trace})

    def rgba(self, role: Role, opacity: float) -> str:
        color = self.theme[role].color
        r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
        return f"rgba({r},{g},{b},{opacity:.3g})"


class _ScenePainter[S: Space](Painter[S]):
    """Turns elements into traces, in the plane or in space.

    The two differ in the names of Plotly's trace types and in how a region is
    filled. Coordinates decide which it is: three columns are space.
    """

    _ROBOT_SIZE: ClassVar[float] = 0.05
    _MESH: ClassVar[tuple[int, int]] = (13, 24)
    """Rings and spokes of an ellipsoid's surface. An odd number of rings, so that
    one is the equator and the widest place is not cut off."""

    def __init__(
        self, document: _Document, place: Mapping[str, Json], bounds: Bounds
    ) -> None:
        self._document = document
        self._place = place
        self._theme = document.theme
        self._spatial = bounds.low.shape[0] > 2
        self._robot_size = self._ROBOT_SIZE * bounds.diagonal

    # ── Painter ───────────────────────────────────────────────────────────────

    def path(self, path: Path[S]) -> None:
        style = self._theme[path.role]
        self._scatter(
            path.coordinates(),
            {
                "mode": "lines",
                "line": {
                    "color": style.color,
                    "width": self._width(style.width),
                    "dash": "dash" if style.dashed else "solid",
                },
            },
            path.legend_key(),
        )

    def markers(self, markers: Markers[S]) -> None:
        style = self._theme[markers.role]
        crossed = style.symbol is Symbol.CROSS
        self._scatter(
            markers.coordinates(),
            {
                "mode": "markers",
                "marker": {
                    "color": style.color,
                    "symbol": "x" if crossed else "circle",
                    "size": style.symbol_size * self._symbol_scale(crossed),
                },
                "text": markers.names,
                "hoverinfo": "text" if markers.names else "skip",
            },
            markers.legend_key(),
        )

    def region(self, region: Region[S]) -> None:
        style = self._theme[region.role]
        if self._spatial:
            self._mesh(region)
            return
        self._scatter(
            region.ellipsoid.rings()[0],
            {
                "mode": "lines",
                "fill": "toself",
                "fillcolor": self._document.rgba(region.role, style.wash),
                "line": {"color": style.color, "width": 1.2},
            },
            region.legend_key(),
        )

    def robot(self, robot: Robot[S]) -> None:
        color = self._theme[robot.role].color
        for face in robot.faces(self._robot_size):
            if self._spatial:
                fan = [[0, i, i + 1] for i in range(1, face.shape[0] - 1)]
                # The notch makes the dart's outline concave, so fan from there.
                turned = Matrix(np.roll(face, -2, axis=0)) if len(fan) > 1 else face
                self._triangles(turned, fan, {"color": color, "opacity": 1.0}, None)
            else:
                closed = Matrix(np.vstack((face, face[:1])))
                self._scatter(
                    closed,
                    {
                        "mode": "lines",
                        "fill": "toself",
                        "fillcolor": color,
                        "line": {"color": self._theme.surface, "width": 1.0},
                    },
                    None,
                )

    def cloud(self, cloud: Cloud[S]) -> None:
        style = self._theme[cloud.role]
        colors = [
            self._document.rgba(cloud.role, style.opacity * (0.15 + 0.85 * float(w)))
            for w in cloud.relative_weights()
        ]
        self._scatter(
            cloud.coordinates(),
            {
                "mode": "markers",
                "marker": {"color": colors, "size": style.symbol_size},
            },
            cloud.legend_key(),
        )

    def links(self, links: Links[S]) -> None:
        if not links.links:
            return
        style = self._theme[links.role]
        rows = links.coordinates()
        # A row of nan after every pair lifts the pen between links.
        pairs = rows.reshape(-1, 2, rows.shape[1])
        gaps = np.full((pairs.shape[0], 1, rows.shape[1]), np.nan)
        broken = np.concatenate((pairs, gaps), axis=1).reshape(-1, rows.shape[1])
        mean_strength = sum(link.strength for link in links.links) / len(links.links)
        self._scatter(
            Matrix(broken),
            {
                "mode": "lines",
                "line": {
                    "color": self._document.rgba(
                        links.role, style.opacity * mean_strength
                    ),
                    "width": self._width(style.width),
                },
            },
            links.legend_key(),
        )

    def note(self, note: Note[S]) -> None:
        self._scatter(
            note.coordinates(),
            {
                "mode": "text",
                "text": [note.text],
                "textposition": "top right",
                "textfont": {"color": self._theme.ink, "size": 12},
            },
            None,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _width(self, points: float) -> float:
        """Lines in space look thinner than equally wide ones in the plane."""
        return points * (2.0 if self._spatial else 1.3)

    def _symbol_scale(self, crossed: bool) -> float:
        """Plotly's symbols come out larger in space, and its cross is a heavy one."""
        if self._spatial:
            return 0.35 if crossed else 0.8
        return 1.0 if crossed else 1.2

    def _scatter(
        self, coordinates: Matrix, trace: Mapping[str, Json], key: LegendKey | None
    ) -> None:
        if coordinates.shape[0] == 0:
            return
        kind = "scatter3d" if self._spatial else "scatter"
        self._document.add(
            self._place, {"type": kind, **self._columns(coordinates), **trace}, key
        )

    def _mesh(self, region: Region[S]) -> None:
        """An ellipsoid as a sphere, stretched along the principal axes."""
        rings, spokes = self._MESH
        polar = np.linspace(0.0, np.pi, rings)
        around = np.linspace(0.0, 2.0 * np.pi, spokes, endpoint=False)
        p, a = (grid.ravel() for grid in np.meshgrid(polar, around, indexing="ij"))
        sphere = np.column_stack(
            (np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p))
        )
        ellipsoid = region.ellipsoid
        vertices = Matrix(sphere @ ellipsoid.semi_axes().T + ellipsoid.center)
        triangles: list[list[int]] = []
        for i in range(rings - 1):
            for j in range(spokes):
                here, beside = i * spokes + j, i * spokes + (j + 1) % spokes
                triangles.append([here, beside, here + spokes])
                triangles.append([beside, beside + spokes, here + spokes])
        style = self._theme[region.role]
        self._triangles(
            vertices,
            triangles,
            {"color": style.color, "opacity": 1.4 * style.wash},
            region.legend_key(),
        )

    def _triangles(
        self,
        vertices: Matrix,
        triangles: Sequence[Sequence[int]],
        trace: Mapping[str, Json],
        key: LegendKey | None,
    ) -> None:
        i, j, k = (list(corner) for corner in zip(*triangles, strict=True))
        self._document.add(
            self._place,
            {
                "type": "mesh3d",
                **self._columns(vertices),
                "i": i,
                "j": j,
                "k": k,
                "flatshading": False,
                "lighting": {"ambient": 0.75, "diffuse": 0.5, "specular": 0.05},
                **trace,
            },
            key,
        )

    @staticmethod
    def _columns(coordinates: Matrix) -> dict[str, Json]:
        return {
            name: _Numbers.listed(Vector(column))
            for name, column in zip("xyz", coordinates.T, strict=False)
        }


class _Numbers:
    """Numbers as JSON has them."""

    @staticmethod
    def listed(vector: Vector) -> list[Json]:
        """Rounded to a tenth of a millimetre, which keeps pages small. JSON has no
        ``nan``; Plotly takes ``null`` for a gap."""
        return [None if np.isnan(v) else round(float(v), 4) for v in vector]


class _PanelWriter(PanelVisitor[None]):
    """Adds one panel to the document, in a rectangle of the page."""

    def __init__(
        self,
        document: _Document,
        index: int,
        across: tuple[float, float],
        up: tuple[float, float],
        over_chart: bool,
    ) -> None:
        self._document = document
        self._over_chart = over_chart
        """Whether a chart with the same horizontal axis is right below."""
        self._theme = document.theme
        self._suffix = "" if index == 0 else str(index + 1)
        self._across = across
        self._up = up

    @override
    def scene[S: Space](self, scene: Scene[S]) -> None:
        self._name(scene.title, scene.note)
        extent, layout = scene.extent, self._document.layout
        place: Mapping[str, Json]
        if extent.low.shape[0] > 2:
            place = {"scene": f"scene{self._suffix}"}
            right, up = scene.view.basis
            toward_viewer = np.cross(right, up)
            shown = extent.padded(0.05)
            # Fixing the ranges and their proportions keeps a metre a metre on every
            # axis. The factor decides how much of the panel the box fills.
            proportions = 1.65 * shown.size / float(shown.size.max())
            layout[f"scene{self._suffix}"] = {
                "domain": {"x": self._across, "y": self._up},
                "aspectmode": "manual",
                "aspectratio": dict(zip("xyz", map(float, proportions), strict=True)),
                "camera": {
                    "eye": dict(zip("xyz", map(float, toward_viewer), strict=True)),
                    "projection": {"type": "orthographic"},
                },
                **{
                    f"{name}axis": {
                        **self._axis(),
                        "title": {"text": f"{name} (m)"},
                        "backgroundcolor": self._theme.surface,
                        "showspikes": False,
                        "range": [float(low), float(high)],
                    }
                    for name, low, high in zip(
                        "xyz", shown.low, shown.high, strict=True
                    )
                },
            }
        else:
            place = self._flat_axes(
                {
                    "scaleanchor": f"y{self._suffix}",
                    "ticksuffix": " m",
                },
                {"ticksuffix": " m"},
            )
        painter = _ScenePainter[S](self._document, place, extent)
        for element in scene.elements:
            element.paint(painter)

    @override
    def chart(self, chart: Chart) -> None:
        self._name(chart.title, chart.note)
        across: dict[str, Json] = {"showgrid": False}
        if self._over_chart:
            across["showticklabels"] = False
        else:
            font: dict[str, Json] = {"color": self._theme.muted_ink, "size": 12}
            across["title"] = {"text": chart.x_label, "font": font, "standoff": 6}
        upward: dict[str, Json] = {}
        if chart.x_range is not None:
            across["range"] = chart.x_range
        if chart.y_range is not None:
            upward["range"] = chart.y_range
        place = self._flat_axes(across, upward)
        for band in chart.bands:
            style = self._theme[band.role]
            self._line(
                place,
                Vector(np.concatenate((band.x, band.x[::-1]))),
                Vector(np.concatenate((band.high, band.low[::-1]))),
                {
                    "fill": "toself",
                    "fillcolor": self._document.rgba(band.role, style.wash),
                    "line": {"width": 0},
                },
            )
        for level in chart.levels:
            self._mark(place, {"y": level.value, "text": level.label}, upright=False)
        for event in chart.events:
            self._mark(place, {"x": event.x, "text": event.label}, upright=True)
        for curve in chart.curves:
            style = self._theme[curve.role]
            self._line(
                place,
                curve.x,
                curve.y,
                {
                    "line": {"color": style.color, "width": 1.3 * style.width},
                    "hoverinfo": "x+y",
                },
            )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _line(
        self,
        place: Mapping[str, Json],
        x: Vector,
        y: Vector,
        trace: Mapping[str, Json],
    ) -> None:
        data: dict[str, Json] = {"x": _Numbers.listed(x), "y": _Numbers.listed(y)}
        self._document.add(
            place, {"type": "scatter", "mode": "lines", **data, **trace}, None
        )

    def _mark(
        self, place: Mapping[str, Json], mark: Mapping[str, Json], upright: bool
    ) -> None:
        """A line right across the panel, with its name at the far end."""
        x, y = place["xaxis"], place["yaxis"]
        ends: dict[str, Json] = (
            {"x0": mark["x"], "x1": mark["x"], "y0": 0, "y1": 1}
            if upright
            else {"x0": 0, "x1": 1, "y0": mark["y"], "y1": mark["y"]}
        )
        references: dict[str, Json] = {
            "xref": x if upright else f"{x} domain",
            "yref": f"{y} domain" if upright else y,
        }
        shapes = self._document.layout.get("shapes")
        earlier = list(shapes) if isinstance(shapes, list) else []
        self._document.layout["shapes"] = [
            *earlier,
            {
                "type": "line",
                **ends,
                **references,
                "line": {"color": self._theme.muted_ink, "width": 1, "dash": "dot"},
            },
        ]
        self._document.annotations.append(
            {
                "x": 1,
                "y": 1,
                **mark,
                **references,
                "showarrow": False,
                "xanchor": "right",
                "yanchor": "top" if upright else "bottom",
            }
        )

    def _flat_axes(
        self, across: Mapping[str, Json], upward: Mapping[str, Json]
    ) -> Mapping[str, Json]:
        x, y = f"x{self._suffix}", f"y{self._suffix}"
        layout = self._document.layout
        layout[f"xaxis{self._suffix}"] = {
            **self._axis(),
            "domain": self._across,
            "anchor": y,
            **across,
        }
        layout[f"yaxis{self._suffix}"] = {
            **self._axis(),
            "domain": self._up,
            "anchor": x,
            **upward,
        }
        return {"xaxis": x, "yaxis": y}

    def _axis(self) -> dict[str, Json]:
        return {
            "gridcolor": self._theme.grid,
            "linecolor": self._theme.grid,
            "zeroline": False,
            "tickfont": {"color": self._theme.muted_ink, "size": 11},
        }

    def _name(self, title: str, note: str) -> None:
        muted = self._theme.muted_ink
        text = f"<b>{title}</b>" if title else ""
        if note:
            text += f"  <span style='color:{muted}'>{note}</span>"
        if text:
            self._document.annotations.append(
                {
                    "text": text,
                    "x": self._across[0],
                    "y": self._up[1],
                    "xref": "paper",
                    "yref": "paper",
                    "xanchor": "left",
                    "yanchor": "bottom",
                    "showarrow": False,
                }
            )


class PlotlyRenderer(Renderer[Mapping[str, Json]]):
    """Draws figures to explore in a browser.

    ``render`` returns the figure as Plotly's JSON. ``plotly.graph_objects.Figure``
    takes it as it is, and so does ``Plotly.newPlot`` in a web page. ``save`` writes
    ``.html`` or ``.json``.

    A saved page holds the whole Plotly library (about 5 MB) and works offline. With
    ``embed_library=False`` it is small, but fetches the library when opened.
    """

    _GAP: ClassVar[float] = 0.07
    """Between panels, as a share of the page."""

    def __init__(self, theme: Theme | None = None, embed_library: bool = True) -> None:
        super().__init__(theme)
        self._embed_library = embed_library

    def render(self, figure: Figure) -> Mapping[str, Json]:
        document = _Document(self.theme)
        index = 0
        for column, across in zip(
            figure.columns, self._shares([c.width for c in figure.columns]), strict=True
        ):
            rows = self._rows(column)
            for i, (panel, up) in enumerate(zip(column.panels, rows, strict=True)):
                over_chart = isinstance(panel, Chart) and any(
                    isinstance(below, Chart) for below in column.panels[i + 1 : i + 2]
                )
                writer = _PanelWriter(document, index, across, up, over_chart)
                panel.accept(writer)
                index += 1
        layout = {**self._page(figure), **document.layout}
        return {
            "data": document.traces,
            "layout": {**layout, "annotations": document.annotations},
        }

    def save(self, figure: Figure, path: FilePath) -> None:
        document = self.render(figure)
        match path.suffix.lower():
            case ".html":
                path.write_text(self._html(document), encoding="utf-8")
            case ".json":
                path.write_text(json.dumps(document), encoding="utf-8")
            case suffix:
                raise ValueError(f"cannot write {suffix!r}; use .html or .json")

    def _html(self, document: Mapping[str, Json]) -> str:
        to_html: _HtmlWriter = import_module("plotly.io").to_html
        page = to_html(
            document,
            config={"displaylogo": False, "responsive": True},
            include_plotlyjs=True if self._embed_library else "cdn",
            full_html=True,
        )
        # Plotly colours its figure, not the page around it.
        return page.replace(
            "<body>", f'<body style="margin:0;background:{self.theme.surface}">', 1
        )

    def _page(self, figure: Figure) -> dict[str, Json]:
        theme = self.theme
        return {
            "title": {
                "text": figure.title,
                "subtitle": {
                    "text": figure.subtitle,
                    "font": {"color": theme.muted_ink, "size": 13},
                },
                "font": {"color": theme.ink, "size": 19},
                "x": 0.02,
                "xanchor": "left",
            },
            "font": {
                "family": ", ".join((*theme.fonts, "sans-serif")),
                "color": theme.ink,
                "size": 12,
            },
            "paper_bgcolor": theme.surface,
            "plot_bgcolor": theme.surface,
            "legend": {
                "orientation": "h",
                "x": 0.0,
                "y": 0.01,
                "yref": "container",
                "yanchor": "bottom",
                "font": {"color": theme.muted_ink},
                "itemsizing": "constant",
            },
            "margin": {"l": 48, "r": 24, "t": 96, "b": 88},
        }

    def _rows(self, column: Column) -> list[tuple[float, float]]:
        """The vertical share of each panel. Plotly counts from the bottom."""
        shares = self._shares([1.0] * len(column.panels))
        return [(1.0 - high, 1.0 - low) for low, high in shares]

    def _shares(self, weights: Sequence[float]) -> list[tuple[float, float]]:
        """``[0, 1]`` cut into parts of these relative sizes, with gaps between."""
        free = 1.0 - self._GAP * (len(weights) - 1)
        shares: list[tuple[float, float]] = []
        start = 0.0
        for weight in weights:
            end = start + free * weight / sum(weights)
            shares.append((start, min(end, 1.0)))
            start = end + self._GAP
        return shares
