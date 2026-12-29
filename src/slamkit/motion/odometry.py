"""
Odometry motion models
======================
"""
# src/slamkit/motion/odometry.py

import math

import numpy as np

from slamkit.core.arrays import Mat3, Mat6
from slamkit.core.frames import BodyFrame
from slamkit.core.spaces import Planar, Space, Spatial
from slamkit.geometry.se2 import SE2, InPlane
from slamkit.geometry.se3 import SE3, InSpace
from slamkit.motion.controls import Control, Odometry, Odometry3
from slamkit.motion.model import MotionModel
from slamkit.probability.covariance import Covariance

__all__ = [
    "OdometryMotionModel",
    "OdometryMotionModel3",
]


class _MotionProportionalModel[S: Space, C: Control](MotionModel[S, C]):
    """Noise that grows with the motion, the same way in every space.

    Standard deviations per step, for a motion of length ``|d|`` that turns by
    ``|Δθ|``::

        σ_translation = translation_noise · |d| + floor
        σ_rotation    = rotation_noise · |Δθ| + drift_per_meter · |d| + floor
    """

    def __init__(
        self,
        translation_noise: float = 0.05,
        rotation_noise: float = 0.05,
        drift_per_meter: float = 0.01,
        floor: float = 1e-3,
    ) -> None:
        self._translation_noise: float = translation_noise
        self._rotation_noise: float = rotation_noise
        self._drift_per_meter: float = drift_per_meter
        self._floor: float = floor

    def _deviations(self, distance: float, angle: float) -> tuple[float, float]:
        """``(σ_translation, σ_rotation)``, each for every axis of its kind."""
        return (
            self._translation_noise * distance + self._floor,
            self._rotation_noise * angle
            + self._drift_per_meter * distance
            + self._floor,
        )


class OdometryMotionModel(InPlane, _MotionProportionalModel[Planar, Odometry]):
    """The odometry reading *is* the increment; its noise grows with the motion.

    Standard deviations per step::

        σ_xy = translation_noise · |d| + floor
        σ_θ  = rotation_noise · |Δθ| + drift_per_meter · |d| + floor
    """

    def increment(self, control: Odometry) -> SE2[BodyFrame, BodyFrame]:
        return SE2[BodyFrame, BodyFrame](control.dx, control.dy, control.dtheta)

    def increment_covariance(self, control: Odometry) -> Mat3:
        sigma_xy, sigma_theta = self._deviations(
            math.hypot(control.dx, control.dy), abs(control.dtheta)
        )
        return Mat3(Covariance.diagonal(sigma_xy, sigma_xy, sigma_theta))


class OdometryMotionModel3(InSpace, _MotionProportionalModel[Spatial, Odometry3]):
    """``OdometryMotionModel`` in space: the reading is a relative ``SE3``, with
    equal noise on the three translation axes and on the three rotation axes."""

    def increment(self, control: Odometry3) -> SE3[BodyFrame, BodyFrame]:
        return control.increment

    def increment_covariance(self, control: Odometry3) -> Mat6:
        sigma_translation, sigma_rotation = self._deviations(
            math.hypot(*control.increment.translation),
            math.hypot(*control.increment.orientation.log()),
        )
        deviations = np.repeat((sigma_translation, sigma_rotation), 3)
        return Mat6(Covariance.diagonal(*deviations))
