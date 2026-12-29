"""
Ready-made figures
==================
Each class turns a recorded run into a ``Figure`` that makes one point.
"""
# src/slamkit/visualization/figures/__init__.py

from slamkit.visualization.figures.base import AnimationBuilder, FigureBuilder
from slamkit.visualization.figures.consistency import ConsistencyFigure, PoseErrors
from slamkit.visualization.figures.graphs import OptimizationFigure
from slamkit.visualization.figures.maps import (
    ComparisonFigure,
    SnapshotFigure,
    TrajectoryFigure,
)
from slamkit.visualization.figures.setting import Setting
from slamkit.visualization.figures.unfolding import RunAnimation, RunFigure

__all__ = [
    "AnimationBuilder",
    "ComparisonFigure",
    "ConsistencyFigure",
    "FigureBuilder",
    "OptimizationFigure",
    "PoseErrors",
    "RunAnimation",
    "RunFigure",
    "Setting",
    "SnapshotFigure",
    "TrajectoryFigure",
]
