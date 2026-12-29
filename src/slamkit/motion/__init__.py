"""
Motion
======
Controls and the motion models they drive.
"""
# src/slamkit/motion/__init__.py

from slamkit.motion.controls import Control, Odometry, Odometry3, VelocityCommand
from slamkit.motion.model import MotionLinearization, MotionModel
from slamkit.motion.odometry import OdometryMotionModel, OdometryMotionModel3
from slamkit.motion.unicycle import UnicycleMotionModel

__all__ = [
    "Control",
    "MotionLinearization",
    "MotionModel",
    "Odometry",
    "Odometry3",
    "OdometryMotionModel",
    "OdometryMotionModel3",
    "UnicycleMotionModel",
    "VelocityCommand",
]
