"""
Datasets
========
Real recordings as ``Dataset``s, ready for any estimator.
"""
# src/slamkit/datasets/__init__.py

from slamkit.datasets.loader import DatasetLoader
from slamkit.datasets.mrclam import MrclamLoader
from slamkit.datasets.records import Record, RecordFile
from slamkit.datasets.signals import HeldSignal, TimedPoses

__all__ = [
    "DatasetLoader",
    "HeldSignal",
    "MrclamLoader",
    "Record",
    "RecordFile",
    "TimedPoses",
]
