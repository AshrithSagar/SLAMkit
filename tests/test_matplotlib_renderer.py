"""Smoke tests of the Matplotlib renderer, in both spaces and themes."""

import shutil
import warnings
from pathlib import Path

import pytest
from PIL import Image
from sample_page import THEMES, flat, page

from slamkit.visualization import (
    Animation,
    Column,
    Figure,
    Theme,
)
from slamkit.visualization.rendering.matplotlib import MatplotlibRenderer


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
class TestMatplotlib:
    @pytest.mark.parametrize("suffix", [".png", ".svg", ".pdf"])
    def test_saves(self, theme: Theme, suffix: str, tmp_path: Path) -> None:
        path = tmp_path / f"page{suffix}"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MatplotlibRenderer(theme, dpi=60.0).save(page(), path)
        assert path.stat().st_size > 1000

    def test_a_metre_is_a_metre_on_both_axes(self, theme: Theme) -> None:
        drawn = MatplotlibRenderer(theme, dpi=60.0).render(page())
        width, height = drawn.get_size_inches()
        for axes in drawn.axes[:2]:
            box = axes.get_position()
            (left, right), (bottom, top) = axes.get_xlim(), axes.get_ylim()
            across = box.width * float(width) / (right - left)
            upward = box.height * float(height) / (top - bottom)
            assert across == pytest.approx(upward, rel=1e-6)

    def test_gif_background_matches_the_page(
        self, theme: Theme, tmp_path: Path
    ) -> None:
        path = tmp_path / "film.gif"
        MatplotlibRenderer(theme, dpi=50.0).animate(
            Animation((page(), Figure((Column((flat(),)),), size=(12.0, 4.0)))), path
        )
        with Image.open(path) as film:
            assert (film.width, film.height) == (600, 200)
            corner = film.convert("RGB").getpixel((0, 0))
            film.seek(1)
            with pytest.raises(EOFError):
                film.seek(2)
        surface = theme.surface
        assert corner == tuple(int(surface[i : i + 2], 16) for i in (1, 3, 5))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_mp4(tmp_path: Path) -> None:
    path = tmp_path / "film.mp4"
    MatplotlibRenderer(dpi=50.0).animate(Animation((page(), page())), path)
    assert path.stat().st_size > 1000


def test_unknown_film_formats_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.gif or \.mp4"):
        MatplotlibRenderer().animate(Animation((page(),)), tmp_path / "film.avi")
