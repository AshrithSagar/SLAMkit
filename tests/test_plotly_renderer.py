"""Smoke tests of the Plotly renderer, in both spaces and themes."""

import json
import math
from collections.abc import Mapping
from pathlib import Path

import pytest
from sample_page import THEMES, page, solid

from slamkit.visualization import (
    Column,
    Figure,
    Theme,
)
from slamkit.visualization.rendering.plotly import PlotlyRenderer


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
class TestPlotly:
    def test_plotly_accepts_the_document(self, theme: Theme, tmp_path: Path) -> None:
        """``to_html`` validates every attribute against Plotly's schema."""
        path = tmp_path / "page.html"
        PlotlyRenderer(theme, embed_library=False).save(page(), path)
        text = path.read_text(encoding="utf-8")
        assert "scatter3d" in text
        assert "mesh3d" in text
        assert len(text) < 200_000

    def test_the_document_is_strict_json(self, theme: Theme, tmp_path: Path) -> None:
        path = tmp_path / "page.json"
        PlotlyRenderer(theme).save(page(), path)
        text = path.read_text(encoding="utf-8")
        assert "NaN" not in text
        assert set(json.loads(text)) == {"data", "layout"}

    def test_legend_entries_are_unique(self, theme: Theme) -> None:
        document = PlotlyRenderer(theme).render(page())
        traces = document["data"]
        assert isinstance(traces, list)
        listed = [
            trace["name"]
            for trace in traces
            if isinstance(trace, Mapping) and trace["showlegend"]
        ]
        assert len(listed) == len(set(map(str, listed)))
        ranks = {
            str(trace["name"]): trace["legendrank"]
            for trace in traces
            if isinstance(trace, Mapping) and trace["showlegend"]
        }
        assert ranks == {key.label: key.rank + 1 for key in page().legend()}


def test_pages_can_work_offline(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    PlotlyRenderer().save(Figure((Column((solid(),)),)), path)
    assert path.stat().st_size > 1_000_000
    with pytest.raises(ValueError, match=r"\.html or \.json"):
        PlotlyRenderer().save(page(), tmp_path / "page.png")


def test_an_ellipsoid_is_drawn_to_scale() -> None:
    """The mesh reaches exactly as far as the confidence region does."""
    document = PlotlyRenderer().render(Figure((Column((solid(),)),)))
    traces = document["data"]
    assert isinstance(traces, list)
    mesh = next(
        t
        for t in traces
        if isinstance(t, Mapping) and t["type"] == "mesh3d" and t["showlegend"]
    )
    heights = mesh["z"]
    assert isinstance(heights, list)
    top = max(float(str(z)) for z in heights)
    assert top == pytest.approx(2.0 + 2.8 * math.sqrt(0.1), abs=0.01)
