"""
Map management
==============
Merging, confirming and pruning landmarks, independently of the estimator.
"""
# src/slamkit/estimation/management/__init__.py

from slamkit.estimation.management.base import (
    KeepEverything,
    ManagerSequence,
    MapManager,
)
from slamkit.estimation.management.lifecycle import (
    Confirmation,
    SparsePruning,
    UnseenPruning,
)
from slamkit.estimation.management.merging import MahalanobisMerging

__all__ = [
    "Confirmation",
    "KeepEverything",
    "MahalanobisMerging",
    "ManagerSequence",
    "MapManager",
    "SparsePruning",
    "UnseenPruning",
]
