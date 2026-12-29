"""
Maps
====
Figures that show where things are: the end of one run, several estimators side by
side, and one run at several moments.
"""
# src/slamkit/visualization/figures/maps.py

import math
from collections.abc import Mapping
from dataclasses import dataclass

from slamkit.core.arrays import Vector
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import SlamEstimate
from slamkit.evaluation.metrics import Evaluator
from slamkit.pipeline.runner import RunResult
from slamkit.visualization.bounds import Bounds
from slamkit.visualization.elements import SceneElement
from slamkit.visualization.figure import Figure, Scene
from slamkit.visualization.figures.base import FigureBuilder
from slamkit.visualization.figures.setting import Setting
from slamkit.visualization.recording import Moment, Recording

__all__ = [
    "ComparisonFigure",
    "SnapshotFigure",
    "TrajectoryFigure",
]


@dataclass(frozen=True, slots=True)
class TrajectoryFigure[S: Space](FigureBuilder):
    """Truth, dead reckoning, and the estimated path and map at the end of a run."""

    setting: Setting[S]
    recording: Recording[S]
    title: str = "Trajectory and map"
    subtitle: str = ""
    size: tuple[float, float] = (6.4, 5.4)

    def build(self) -> Figure:
        belief = self.recording.final.belief
        setting = self.setting
        scene = Scene(
            (
                *setting.world(),
                setting.drift(),
                setting.map_errors(belief),
                *belief.map_elements(setting.confidence),
                self.recording.smoothed_path(),
                *belief.pose_elements(setting.confidence),
            ),
            setting.view,
        )
        return Figure.grid([scene], 1, self.title, self.subtitle, self.size)


@dataclass(frozen=True, slots=True)
class ComparisonFigure[S: Space](FigureBuilder):
    """The same dataset through several estimators, one panel each."""

    setting: Setting[S]
    recordings: Mapping[str, Recording[S]]
    columns: int = 3
    title: str = "One dataset, several estimators"
    subtitle: str = ""
    size: tuple[float, float] = (9.6, 6.4)

    def build(self) -> Figure:
        reckoned = Scene(
            (*self.setting.world(), self.setting.drift()),
            self.setting.view,
            "Dead reckoning",
            self._error(self._reckoned()),
        )
        panels = [reckoned, *(self._panel(*item) for item in self.recordings.items())]
        return Figure.grid(
            Scene[S].aligned(panels), self.columns, self.title, self.subtitle, self.size
        )

    def _panel(self, name: str, recording: Recording[S]) -> Scene[S]:
        belief = recording.final.belief
        return Scene(
            (
                *self.setting.world(),
                *belief.map_elements(self.setting.confidence),
                recording.smoothed_path(),
                *belief.pose_elements(self.setting.confidence),
            ),
            self.setting.view,
            name,
            self._error(recording.result),
        )

    def _reckoned(self) -> RunResult[S]:
        """Dead reckoning, as if it were an estimator that maps nothing."""
        poses = self.setting.odometry
        return RunResult((SlamEstimate(poses[-1]),), poses, elapsed_seconds=0.0)

    def _error(self, result: RunResult[S]) -> str:
        report = Evaluator().evaluate(result, self.setting.truth)
        return f"error {report.position_rmse:.2f} m"


@dataclass(frozen=True, slots=True)
class SnapshotFigure[S: Space](FigureBuilder):
    """One run at several moments, each with the belief in full: the particles of a
    particle filter, the constraints of a graph.

    A recording that was thinned out may lack a step. That is an error, because the
    panel would show another one under a name that was meant for this one.

    ``window`` zooms in: panels then show that many metres around the robot.
    """

    setting: Setting[S]
    recording: Recording[S]
    moments: Mapping[int, str]
    """Which steps to show, and what to call each."""
    columns: int = 2
    window: float | None = None
    title: str = "The belief over time"
    subtitle: str = ""
    size: tuple[float, float] = (8.4, 4.8)

    def build(self) -> Figure:
        panels = [self._panel(*item) for item in self.moments.items()]
        if self.window is None:
            panels = list(Scene[S].aligned(panels))
        return Figure.grid(panels, self.columns, self.title, self.subtitle, self.size)

    def _panel(self, step: int, name: str) -> Scene[S]:
        moment = self._recorded(step)
        deviation = moment.belief.position_deviation
        elements: tuple[SceneElement[S], ...] = (
            *self.setting.world(),
            self.setting.drift(moment.step),
            self.recording.path_until(moment.step),
            moment.rays(),
            *moment.belief.elements(self.setting.confidence),
        )
        return Scene(
            elements,
            self.setting.view,
            name,
            "" if math.isnan(deviation) else f"σ {deviation:.2f} m",
            self._bounds(moment),
        )

    def _recorded(self, step: int) -> Moment[S]:
        moment = self.recording.at(step)
        if moment.step != step:
            later = [str(m.step) for m in self.recording if m.step > step][:1]
            nearest = " and ".join([str(moment.step), *later])
            raise ValueError(
                f"step {step} was not recorded; the nearest recorded: {nearest}"
            )
        return moment

    def _bounds(self, moment: Moment[S]) -> Bounds | None:
        if self.window is None:
            return None
        center = moment.belief.pose.translation
        half = self.window / 2.0
        return Bounds(Vector(center - half), Vector(center + half))
