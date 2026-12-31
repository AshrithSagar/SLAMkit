"""
Triangulation
=============
Delayed initialisation from several sightings that each give a direction.
"""
# src/slamkit/initialization/triangulation.py

import itertools
import math
from collections.abc import Sequence
from typing import ClassVar

from slamkit.core.arrays import Matrix
from slamkit.core.frames import WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.ray import Ray
from slamkit.initialization.base import Sighting
from slamkit.initialization.delayed import DelayedInitializer

__all__ = [
    "TriangulatingInitializer",
]


class TriangulatingInitializer(DelayedInitializer):
    """Intersects the sightings' rays.

    Works for *any* sensor whose readings give a direction, which is what makes
    bearing-only SLAM possible. It waits until the lines along two of
    the rays cross at an angle of at least ``min_parallax`` -- below that, depth
    is too poorly determined to be worth inserting. Rays that meet head-on are as
    bad as parallel ones: the landmark may be anywhere between the viewpoints.

    It also waits if the refined landmark is not clearly in front of every viewpoint,
    given how well its depth is known. A Gaussian around such a point would mean little.
    See ``DelayedInitializer`` for the rest. Sightings without a direction do not count
    towards ``min_sightings``, but the refinement uses them.
    """

    _DOUBT: ClassVar[float] = 3.0
    """How many standard deviations a depth has to be above zero."""

    def __init__(
        self,
        min_parallax: float = math.radians(20.0),
        min_sightings: int = 2,
        iterations: int = 10,
        covariance_inflation: float = 1.0,
    ) -> None:
        if min_sightings < 2:
            raise ValueError("triangulation needs at least two sightings")
        super().__init__(iterations, covariance_inflation)
        self._min_parallax = min_parallax
        self._min_sightings = min_sightings

    def _candidates[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> Sequence[Point[S, WorldFrame]]:
        if len(sightings) < self._min_sightings:
            return ()
        rays = self._rays(sightings)
        if len(rays) < self._min_sightings or self._parallax(rays) < self._min_parallax:
            return ()
        guess = Ray.closest_point(rays)
        if guess is None or any(ray.depth_of(guess) <= 0.0 for ray in rays):
            return ()
        return (guess,)

    def _is_reliable[S: Space, A](
        self,
        point: Point[S, WorldFrame],
        covariance: Matrix,
        sightings: Sequence[Sighting[S, A]],
    ) -> bool:
        """Whether the depth along every ray is positive beyond doubt, if the poses
        are right."""
        return all(
            ray.depth_of(point)
            > self._DOUBT * math.sqrt(ray.direction @ covariance @ ray.direction)
            for ray in self._rays(sightings)
        )

    @staticmethod
    def _rays[S: Space, A](
        sightings: Sequence[Sighting[S, A]],
    ) -> Sequence[Ray[S, WorldFrame]]:
        rays = (sighting.observation.ray(sighting.pose) for sighting in sightings)
        return [ray for ray in rays if ray is not None]

    @staticmethod
    def _parallax[S: Space](rays: Sequence[Ray[S, WorldFrame]]) -> float:
        """The largest angle, up to a right one, between the lines of two rays."""
        angles = [a.angle_to(b) for a, b in itertools.combinations(rays, 2)]
        return max((min(angle, math.pi - angle) for angle in angles), default=0.0)
