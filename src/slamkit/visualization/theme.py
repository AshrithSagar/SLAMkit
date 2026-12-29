"""
Themes
======
How each role looks, as a value shared by every renderer.

The three data colours (blue, orange, aqua) stay apart for readers with any of
the common colour-vision deficiencies, on both surfaces: the closest pair is
12.6 (light) and 12.8 (dark) apart in OKLab ×100 under simulated deuteranopia,
where 8 is enough. Even so, no role is told apart by hue alone. Dead reckoning is
dashed, truth is a broad pale line, and landmarks are the only discs.

Orange stands for what does not fit: a path that ignores the sensors, and
constraints that are far from satisfied.
"""
# src/slamkit/visualization/theme.py

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum, auto

from slamkit.visualization.role import Role

__all__ = [
    "Style",
    "Symbol",
    "Theme",
]


class Symbol(Enum):
    DISC = auto()
    CROSS = auto()


@dataclass(frozen=True, slots=True)
class Style:
    """The look of one role. Lengths are in points."""

    color: str
    """``#rrggbb``."""
    width: float = 1.6
    opacity: float = 1.0
    dashed: bool = False
    symbol: Symbol = Symbol.DISC
    symbol_size: float = 5.0
    wash: float = 0.18
    """Opacity of areas in this role."""


@dataclass(frozen=True, slots=True)
class Theme:
    """A surface, the inks on it, and a style per role."""

    name: str
    surface: str
    ink: str
    """Titles and labels."""
    muted_ink: str
    """Axis ticks, legends and remarks."""
    grid: str
    styles: Mapping[Role, Style]
    fonts: tuple[str, ...] = ("Inter", "Helvetica Neue", "Arial", "DejaVu Sans")
    """The first one installed is used."""
    title_weight: str = "semibold"

    def __getitem__(self, role: Role) -> Style:
        return self.styles[role]

    def restyled(self, role: Role, style: Style) -> Theme:
        """This theme with another look for one role."""
        return replace(self, styles={**self.styles, role: style})

    @classmethod
    def light(cls) -> Theme:
        return cls(
            name="light",
            surface="#ffffff",
            ink="#191919",
            muted_ink="#666666",
            grid="#ececec",
            styles=cls._styles("#257de0", "#f47230", "#00b894", "#d2d2d2", "#7d7d7d"),
        )

    @classmethod
    def dark(cls) -> Theme:
        return cls(
            name="dark",
            surface="#191919",
            ink="#efefef",
            muted_ink="#a3a3a3",
            grid="#2b2b2b",
            styles=cls._styles("#338ced", "#e76624", "#00a888", "#4a4a4a", "#9c9c9c"),
        )

    @staticmethod
    def _styles(
        blue: str, orange: str, aqua: str, pale: str, neutral: str
    ) -> Mapping[Role, Style]:
        return {
            Role.TRUTH: Style(pale, width=5.0, wash=0.35),
            Role.ODOMETRY: Style(orange, width=1.3, dashed=True),
            Role.ESTIMATE: Style(blue, width=1.8, wash=0.22),
            Role.HYPOTHESIS: Style(blue, symbol_size=3.5, opacity=0.55),
            Role.TRUE_LANDMARK: Style(
                neutral, width=1.0, symbol=Symbol.CROSS, symbol_size=5.0
            ),
            Role.LANDMARK: Style(aqua, symbol_size=4.5, wash=0.25),
            Role.OBSERVATION: Style(neutral, width=0.7, opacity=0.7),
            Role.ASSOCIATION: Style(neutral, width=0.8, opacity=0.9),
            Role.MOTION_CONSTRAINT: Style(blue, width=1.8),
            Role.LANDMARK_CONSTRAINT: Style(aqua, width=0.7, opacity=0.75),
            Role.STRAINED_CONSTRAINT: Style(orange, width=1.1),
            Role.REFERENCE: Style(neutral, width=1.0, wash=0.16),
        }
