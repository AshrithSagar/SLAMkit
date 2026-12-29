"""
Frames
======
Phantom-typed coordinate frames.

These classes carry no data and are never instantiated. They exist purely as
type-level tags on geometric values (``Point2[WorldFrame]``,
``SE2[WorldFrame, BodyFrame]``) so that mixing frames is a *static* error.

A frame parameter is *invariant*: points and poses both return and accept
values in their own frame (``ominus`` alone does both), so mypy and pyright
allow neither direction of subtyping. ``Point2[WorldFrame]`` is therefore not a
``Point2[BodyFrame]``, and not a ``Point2[Frame]`` either: code that works in any
frame takes a type parameter ``F: Frame``. The tags are ``@final`` siblings
because no frame is a special case of another.
"""
# src/slamkit/core/frames.py

from typing import final

from slamkit.core.namespace import Namespace

__all__ = [
    "BodyFrame",
    "Frame",
    "SensorFrame",
    "WorldFrame",
]


class Frame(Namespace):
    """Base of all frame tags; the bound of every frame type parameter."""


@final
class WorldFrame(Frame):
    """The fixed global/map frame. Landmarks and trajectories live here."""


@final
class BodyFrame(Frame):
    """The robot's frame: origin at the robot, moving and rotating with it."""


@final
class SensorFrame(Frame):
    """A sensor's own frame, offset from ``BodyFrame`` by its extrinsic calibration."""
