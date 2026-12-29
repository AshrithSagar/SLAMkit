"""
Graph figures
=============
"""
# src/slamkit/visualization/figures/graphs.py

from dataclasses import dataclass

from slamkit.core.spaces import Space
from slamkit.visualization.belief import GraphBelief
from slamkit.visualization.figure import Figure, Scene
from slamkit.visualization.figures.base import FigureBuilder
from slamkit.visualization.figures.setting import Setting

__all__ = [
    "OptimizationFigure",
]


@dataclass(frozen=True, slots=True)
class OptimizationFigure[S: Space](FigureBuilder):
    """A factor graph before and after it is solved.

    Before, the poses come from dead reckoning, and every constraint to a landmark
    seen again later is stretched. Solving lets them pull the trajectory straight.
    """

    setting: Setting[S]
    before: GraphBelief[S]
    after: GraphBelief[S]
    title: str = "Factor graph before and after optimisation"
    subtitle: str = ""
    size: tuple[float, float] = (9.6, 4.9)

    def build(self) -> Figure:
        panels = [
            self._panel("Before", self.before),
            self._panel("After", self.after),
        ]
        return Figure.grid(
            Scene[S].aligned(panels), 2, self.title, self.subtitle, self.size
        )

    def _panel(self, name: str, belief: GraphBelief[S]) -> Scene[S]:
        return Scene(
            (
                *self.setting.world(),
                *belief.structure(),
                *belief.map_elements(self.setting.confidence),
                *belief.pose_elements(self.setting.confidence),
            ),
            self.setting.view,
            name,
            f"error {belief.error:,.0f}",
        )
