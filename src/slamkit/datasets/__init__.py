"""
Datasets
========
Real recordings as ``Dataset``s, ready for any estimator, and recorded pose
graphs for the graph backend.
"""
# src/slamkit/datasets/__init__.py

from slamkit.datasets.g2o import (
    G2oFile,
    G2oFormat,
    PlanarG2oFormat,
    PoseGraph,
    SpatialG2oFormat,
)
from slamkit.datasets.loader import DatasetLoader
from slamkit.datasets.mrclam import MrclamLoader
from slamkit.datasets.records import Record, RecordFile
from slamkit.datasets.signals import HeldSignal, TimedPoses

__all__ = [
    "DatasetLoader",
    "G2oFile",
    "G2oFormat",
    "HeldSignal",
    "MrclamLoader",
    "PlanarG2oFormat",
    "PoseGraph",
    "Record",
    "RecordFile",
    "SpatialG2oFormat",
    "TimedPoses",
]
