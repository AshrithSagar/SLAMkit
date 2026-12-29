"""
Paths
=====
Control sequences for canonical test trajectories.
"""
# src/slamkit/simulation/paths.py

import math

import numpy as np

from slamkit.core.arrays import Vec3, Vector
from slamkit.core.frames import BodyFrame
from slamkit.geometry.se2 import SE2
from slamkit.geometry.se3 import SE3
from slamkit.motion.controls import Odometry, Odometry3, VelocityCommand

__all__ = [
    "CircularPath",
    "HelixPath",
]


class CircularPath:
    """Counter-clockwise laps of a circle, starting at the origin facing +x
    (so the circle is centred at ``(0, radius)``)."""

    def __init__(self, radius: float, steps_per_loop: int, loops: int = 1) -> None:
        if radius <= 0.0 or steps_per_loop < 3 or loops < 1:
            raise ValueError("need radius > 0, steps_per_loop >= 3, loops >= 1")
        self._radius = radius
        self._steps = steps_per_loop * loops
        self._turn = 2.0 * math.pi / steps_per_loop

    @property
    def arc_length(self) -> float:
        """Distance travelled per step."""
        return self._radius * self._turn

    def odometry(self) -> list[Odometry]:
        step = SE2[BodyFrame, BodyFrame].exp(Vector([self.arc_length, 0.0, self._turn]))
        return [Odometry(step.x, step.y, step.theta)] * self._steps

    def velocity_commands(self, dt: float = 1.0) -> list[VelocityCommand]:
        return [
            VelocityCommand(self.arc_length / dt, self._turn / dt, dt)
        ] * self._steps


class HelixPath:
    """A climbing spiral, starting at the origin facing +x and turning left.

    The robot's nose follows the curve, so every step turns about more than one
    body axis. It starts level, which leaves the axis of the spiral leaning
    forward by the climb angle; the axis passes through ``(0, radius, 0)``.
    """

    def __init__(
        self,
        radius: float,
        climb_per_loop: float,
        steps_per_loop: int,
        loops: int = 1,
    ) -> None:
        if radius <= 0.0 or steps_per_loop < 3 or loops < 1:
            raise ValueError("need radius > 0, steps_per_loop >= 3, loops >= 1")
        self._steps = steps_per_loop * loops
        self._turn = 2.0 * math.pi / steps_per_loop
        around, up = radius * self._turn, climb_per_loop / steps_per_loop
        self._arc_length = math.hypot(around, up)
        self._climb_angle = math.atan2(up, around)

    @property
    def arc_length(self) -> float:
        """Distance travelled per step."""
        return self._arc_length

    @property
    def axis(self) -> Vec3:
        """The unit direction in which the spiral climbs."""
        return Vec3([math.sin(self._climb_angle), 0.0, math.cos(self._climb_angle)])

    def odometry(self) -> list[Odometry3]:
        twist = np.concatenate(([self._arc_length, 0.0, 0.0], self._turn * self.axis))
        step = SE3[BodyFrame, BodyFrame].exp(Vector(twist))
        return [Odometry3(step)] * self._steps
