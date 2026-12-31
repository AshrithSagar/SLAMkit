"""
Gaussian SLAM
=============
EKF-, iterated EKF- and UKF-SLAM: one joint Gaussian, three ways of linearising.
"""
# src/slamkit/estimation/gaussian/__init__.py

from slamkit.estimation.gaussian.errors import (
    ErrorPersistence,
    IndependentErrors,
    LastingErrors,
)
from slamkit.estimation.gaussian.gaussian_slam import (
    EkfSlam,
    GaussianSlam,
    IteratedEkfSlam,
    UkfSlam,
)
from slamkit.estimation.gaussian.linearizer import (
    AnalyticLinearizer,
    IteratedLinearizer,
    Linearizer,
    UnscentedLinearizer,
)
from slamkit.estimation.gaussian.state import (
    GaussianSlamState,
    PoseStamp,
    SightingError,
)

__all__ = [
    "AnalyticLinearizer",
    "EkfSlam",
    "ErrorPersistence",
    "GaussianSlam",
    "GaussianSlamState",
    "IndependentErrors",
    "IteratedEkfSlam",
    "IteratedLinearizer",
    "LastingErrors",
    "Linearizer",
    "PoseStamp",
    "SightingError",
    "UkfSlam",
    "UnscentedLinearizer",
]
