"""
Runs as they unfold
===================
"""
# src/slamkit/visualization/figures/unfolding.py

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from slamkit.core.arrays import Vector
from slamkit.core.spaces import Space
from slamkit.visualization.bounds import Bounds
from slamkit.visualization.elements import SceneElement
from slamkit.visualization.figure import (
    Animation,
    Chart,
    Column,
    Curve,
    Event,
    Figure,
    Scene,
)
from slamkit.visualization.figures.base import AnimationBuilder, FigureBuilder
from slamkit.visualization.figures.setting import Setting
from slamkit.visualization.recording import Moment, Recording
from slamkit.visualization.role import Role

__all__ = [
    "RunAnimation",
    "RunFigure",
]


@dataclass(frozen=True, slots=True)
class RunFigure[S: Space](FigureBuilder):
    """The belief at one step on a map, beside how uncertain it has been so far."""

    setting: Setting[S]
    recording: Recording[S]
    step: int
    title: str = "Closing a loop"
    subtitle: str = ""
    events: Mapping[int, str] = field(default_factory=dict[int, str])
    """Steps worth marking in the charts."""
    size: tuple[float, float] = (8.8, 5.2)

    def build(self) -> Figure:
        moment = self.recording.at(self.step)
        return Figure(
            (
                Column((self._map(moment),), 1.7),
                Column(
                    (
                        self._chart(moment, "Position uncertainty", on_map=False),
                        self._chart(moment, "Landmark uncertainty", on_map=True),
                    )
                ),
            ),
            self.title,
            self.subtitle,
            self.size,
        )

    def _map(self, moment: Moment[S]) -> Scene[S]:
        setting = self.setting
        elements: tuple[SceneElement[S], ...] = (
            *setting.world(),
            setting.drift(moment.step),
            self.recording.path_until(moment.step),
            moment.rays(),
            *moment.belief.elements(setting.confidence),
        )
        return Scene(elements, setting.view, bounds=self._bounds())

    def _bounds(self) -> Bounds:
        """The same for every step, so that nothing jumps."""
        reckoned = (self.setting.drift(), *self.setting.world())
        return Bounds.around(element.coordinates() for element in reckoned)

    def _chart(self, moment: Moment[S], title: str, on_map: bool) -> Chart:
        beliefs = [(m.step, m.belief) for m in self.recording]
        values = np.array(
            [b.map_deviation if on_map else b.position_deviation for _, b in beliefs]
        )
        steps = np.array([step for step, _ in beliefs], dtype=np.float64)
        shown = (steps <= moment.step) & np.isfinite(values)
        return Chart(
            curves=(
                Curve(
                    Role.LANDMARK if on_map else Role.ESTIMATE,
                    Vector(steps[shown]),
                    Vector(values[shown]),
                ),
            ),
            events=tuple(
                Event(float(step), text)
                for step, text in self.events.items()
                if step <= moment.step
            ),
            title=title,
            note="σ in metres",
            x_range=(0.0, float(steps[-1])),
            y_range=(0.0, 1.15 * float(np.nanmax(values))),
        )


@dataclass(frozen=True, slots=True)
class RunAnimation[S: Space](AnimationBuilder):
    """A ``RunFigure`` for every recorded moment, or every ``stride``-th."""

    setting: Setting[S]
    recording: Recording[S]
    title: str = "Closing a loop"
    subtitle: str = ""
    events: Mapping[int, str] = field(default_factory=dict[int, str])
    stride: int = 1
    frames_per_second: float = 12.0
    size: tuple[float, float] = (8.8, 5.2)

    def build(self) -> Animation:
        steps = [moment.step for moment in self.recording][:: self.stride]
        last = self.recording.final.step
        if steps[-1] != last:
            steps.append(last)
        return Animation(
            tuple(
                RunFigure(
                    self.setting,
                    self.recording,
                    step,
                    self.title,
                    self.subtitle,
                    self.events,
                    self.size,
                ).build()
                for step in steps
            ),
            self.frames_per_second,
        )
