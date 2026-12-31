"""
Estimation
==========
SLAM backends: different belief representations behind one interface.
"""
# src/slamkit/estimation/__init__.py

from slamkit.estimation.belief import LandmarkBelief, PriorMap
from slamkit.estimation.estimator import (
    MapHypothesis,
    SlamEstimate,
    SlamEstimator,
    SmoothingSlamEstimator,
)
from slamkit.estimation.gaussian import (
    EkfSlam,
    GaussianSlam,
    IteratedEkfSlam,
    UkfSlam,
)
from slamkit.estimation.graph import GraphSlam
from slamkit.estimation.management import (
    Confirmation,
    KeepEverything,
    MahalanobisMerging,
    ManagerSequence,
    MapManager,
    SparsePruning,
    UnseenPruning,
)
from slamkit.estimation.particle import FastSlam
from slamkit.estimation.tracks import LandmarkTrack

__all__ = [
    "Confirmation",
    "EkfSlam",
    "FastSlam",
    "GaussianSlam",
    "GraphSlam",
    "IteratedEkfSlam",
    "KeepEverything",
    "LandmarkBelief",
    "LandmarkTrack",
    "MahalanobisMerging",
    "ManagerSequence",
    "MapHypothesis",
    "MapManager",
    "PriorMap",
    "SlamEstimate",
    "SlamEstimator",
    "SmoothingSlamEstimator",
    "SparsePruning",
    "UkfSlam",
    "UnseenPruning",
]
