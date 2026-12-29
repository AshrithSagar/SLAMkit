"""
Controls
========
Inputs that drive the robot between two timesteps.
"""
# src/slamkit/motion/controls.py

from abc import ABC
from dataclasses import dataclass

from slamkit.core.frames import BodyFrame
from slamkit.geometry.se3 import SE3

__all__ = [
    "Control",
    "Odometry",
    "Odometry3",
    "VelocityCommand",
]


class Control(ABC):
    """Marker base for control inputs; ``MotionModel[S, C]`` is bound to it."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class Odometry(Control):
    """Measured relative motion, expressed in the robot's *previous* body frame
    ("forward / left / turn"), as reported by wheel encoders or scan matching."""

    dx: float
    dy: float
    dtheta: float


@dataclass(frozen=True, slots=True)
class Odometry3(Control):
    """Measured relative motion in space: the new body frame as seen from the
    previous one, as reported by visual or inertial odometry."""

    increment: SE3[BodyFrame, BodyFrame]


@dataclass(frozen=True, slots=True)
class VelocityCommand(Control):
    """Commanded forward speed and turn rate, held constant for ``dt`` seconds."""

    linear: float
    angular: float
    dt: float
