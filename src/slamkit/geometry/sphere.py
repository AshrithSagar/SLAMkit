"""
Sphere
======
All points at one distance from a centre: the locus a range-only measurement allows. In
the plane it is a circle.
"""
# src/slamkit/geometry/sphere.py

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from slamkit.core.arrays import Vector
from slamkit.core.frames import Frame
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point

__all__ = [
    "Sphere",
]


@dataclass(frozen=True, slots=True)
class Sphere[S: Space, F: Frame]:
    """The points ``p`` with ``‖p - center‖ = radius``, in frame ``F``."""

    center: Point[S, F]
    radius: float
    """May be negative, as noise can make a small distance; no point is on it then."""

    @staticmethod
    def common_points[R: Space, G: Frame](
        spheres: Sequence[Sphere[R, G]],
    ) -> tuple[Point[R, G], ...]:
        """About where all spheres meet: two points that mirror each other, or none if
        the centres do not span enough directions.

        Subtracting the mean of the equations ``‖p - cᵢ‖² = rᵢ²`` leaves linear ones,
        which give the position along every direction in which the centres are spread.
        In the direction of least spread they say little; there, the mean equation
        gives the distance from the centres' line or plane, but not the side.
        """
        centers = np.array([sphere.center.to_vector() for sphere in spheres])
        dof = centers.shape[1]
        if len(spheres) < dof:
            return ()
        middle = centers.mean(axis=0)
        offsets = centers - middle
        _, spreads, axes = np.linalg.svd(offsets)
        if spreads[dof - 2] <= 1e-9 * max(1.0, float(spreads[0])):
            return ()
        squares = np.sum(offsets**2, axis=1) - [s.radius**2 for s in spheres]
        along = np.array(
            [
                float((offsets @ axis) @ squares) / (2.0 * spread**2)
                for axis, spread in itertools.islice(
                    zip(axes, spreads, strict=False), dof - 1
                )
            ]
        )
        foot = middle + along @ axes[: dof - 1]
        # The mean of ``‖p - cᵢ‖² = rᵢ²``; the cross terms cancel around ``middle``.
        height = math.sqrt(max(0.0, -float(np.mean(squares)) - float(along @ along)))
        origin = spheres[0].center
        return tuple(
            origin.from_vector(Vector(foot + side * height * axes[dof - 1]))
            for side in (1.0, -1.0)
        )

    @staticmethod
    def mirror_images[R: Space, G: Frame](
        point: Point[R, G], spheres: Sequence[Sphere[R, G]]
    ) -> tuple[Point[R, G], ...]:
        """``point`` reflected through the middle of the centres, along every
        combination of directions but the one in which they are spread most: where the
        spheres nearly meet as well if the centres are nearly on a line or a plane."""
        centers = np.array([sphere.center.to_vector() for sphere in spheres])
        middle = centers.mean(axis=0)
        _, _, axes = np.linalg.svd(centers - middle)
        coordinates = axes @ (point.to_vector() - middle)
        flips = itertools.product((1.0, -1.0), repeat=len(axes) - 1)
        next(flips)  # the point itself
        return tuple(
            point.from_vector(Vector(middle + (coordinates * (1.0, *flip)) @ axes))
            for flip in flips
        )
