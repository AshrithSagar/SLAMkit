"""
Films
=====
Writing a sequence of images to a file, one class per format.
"""
# src/slamkit/visualization/rendering/film.py

import shutil
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

import numpy as np
import numpy.typing as npt
from PIL import Image

__all__ = [
    "Film",
    "GifFilm",
    "Mp4Film",
]


class Film(ABC):
    """A file format for moving pictures."""

    @abstractmethod
    def write(
        self,
        images: Iterable[Image.Image],
        path: Path,
        frames_per_second: float,
        hold_seconds: float,
    ) -> None:
        """Write ``images``, all of one size, and let the last one stay a while."""

    @staticmethod
    def for_path(path: Path) -> Film:
        match path.suffix.lower():
            case ".gif":
                return GifFilm()
            case ".mp4":
                return Mp4Film()
            case suffix:
                raise ValueError(f"cannot write a film as {suffix!r}; use .gif or .mp4")


class GifFilm(Film):
    """All frames share one palette, chosen from a sample of them. With a palette per
    frame, flat areas would flicker and the file would be larger."""

    _SAMPLES: ClassVar[int] = 6

    def __init__(self, colors: int = 96) -> None:
        self._colors = colors

    def write(
        self,
        images: Iterable[Image.Image],
        path: Path,
        frames_per_second: float,
        hold_seconds: float,
    ) -> None:
        frames = list(images)
        palette = self._palette(frames)
        indexed = [self._indexed(frame, palette) for frame in frames]
        durations = [round(1000.0 / frames_per_second)] * len(frames)
        durations[-1] = max(durations[-1], round(1000.0 * hold_seconds))
        indexed[0].save(
            path,
            save_all=True,
            append_images=indexed[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )

    def _palette(self, frames: list[Image.Image]) -> npt.NDArray[np.int64]:
        """One colour per row, the background first."""
        step = max(1, len(frames) // self._SAMPLES)
        sample = frames[::-1][::step]  # the last frame has the most in it
        width, height = sample[0].size
        sheet = Image.new("RGB", (width, height * len(sample)))
        for i, frame in enumerate(sample):
            sheet.paste(frame, (0, i * height))
        # Reducing averages colours. The background must not be off by even one, or
        # the film stands out from a page of the same colour.
        background = list(sheet.crop((0, 0, 1, 1)).tobytes())
        reduced = sheet.quantize(self._colors - 1).getpalette() or []
        return np.array(background + reduced, dtype=np.int64).reshape(-1, 3)

    @staticmethod
    def _indexed(frame: Image.Image, palette: npt.NDArray[np.int64]) -> Image.Image:
        """``frame`` with every colour replaced by the nearest one in ``palette``.
        Pillow can do this too, but rounds colours first and confuses close ones."""
        pixels = np.asarray(frame, dtype=np.int64)
        packed = pixels @ np.array([1 << 16, 1 << 8, 1])
        colors, positions = np.unique(packed, return_inverse=True)
        unpacked = np.stack((colors >> 16, (colors >> 8) & 255, colors & 255), axis=1)
        distances = np.sum((unpacked[:, None, :] - palette[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(distances, axis=1).astype(np.uint8)
        image = Image.fromarray(nearest[positions].reshape(packed.shape))
        image.putpalette(palette.astype(np.uint8).tobytes())
        return image


class Mp4Film(Film):
    """H.264, through the ``ffmpeg`` program."""

    def write(
        self,
        images: Iterable[Image.Image],
        path: Path,
        frames_per_second: float,
        hold_seconds: float,
    ) -> None:
        program = shutil.which("ffmpeg")
        if program is None:
            raise RuntimeError("writing .mp4 needs ffmpeg on the PATH; .gif does not")
        frames = list(images)
        frames += [frames[-1]] * round(hold_seconds * frames_per_second)
        width, height = frames[0].size
        command = [program, "-y", "-loglevel", "error"]
        command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
        command += ["-r", f"{frames_per_second:g}", "-i", "-"]
        # The common pixel format has colour at half resolution, so needs even sizes.
        command += ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p"]
        command += ["-c:v", "libx264", "-crf", "18", str(path)]
        pixels = b"".join(frame.tobytes() for frame in frames)
        subprocess.run(command, input=pixels, check=True)
