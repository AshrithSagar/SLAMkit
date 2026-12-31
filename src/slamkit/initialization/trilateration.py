"""
Trilateration
=============
Delayed initialisation from several sightings that each give a distance.
"""
# src/slamkit/initialization/trilateration.py

import math
from collections.abc import Sequence

import numpy as np

from slamkit.core.arrays import Matrix
from slamkit.core.frames import WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.sphere import Sphere
from slamkit.initialization.base import Sighting
from slamkit.initialization.delayed import DelayedInitializer

__all__ = [
    "TrilateratingInitializer",
]


class TrilateratingInitializer(DelayedInitializer):
    """Intersects the spheres around the places the landmark was seen from, or the
    circles if they lie in a plane. It needs no direction, so it is what makes
    range-only SLAM possible.

    A robot that drives straight cannot tell left from right: every distance fits a
    landmark on either side. So the landmark waits until the path has bent enough for
    its mirror image to fit clearly worse. In space, a robot that stays on a plane
    cannot tell above from below, and waits for ever. The poses are taken as given, so
    the path has to bend by more than the odometry drifts meanwhile. Otherwise the wrong
    side may be chosen, and an estimator hardly ever recovers from that. A larger
    ``min_advantage`` makes it rarer, and the wait longer.

    It also waits until the landmark is known, in every direction, to within
    ``max_spread`` of its distance from the nearest place it was seen from. A distance
    is about linear in the position only over moves that are small next to it, so a
    Gaussian much wider than that would mean little.

    One more sighting is needed than there are dimensions. Sightings without a distance
    do not count, but the refinement uses them. See ``DelayedInitializer`` for the rest.
    """

    def __init__(
        self,
        max_spread: float = 0.1,
        min_advantage: float = 25.0,
        iterations: int = 20,
        covariance_inflation: float = 1.0,
    ) -> None:
        if not max_spread > 0.0:
            raise ValueError("max_spread must be positive")
        super().__init__(iterations, covariance_inflation, min_advantage)
        self._max_spread = max_spread

    def _candidates[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> Sequence[Point[S, WorldFrame]]:
        spheres = self._spheres(sightings)
        if not spheres or len(spheres) <= spheres[0].center.DOF:
            return ()
        return Sphere.common_points(spheres)

    def _rivals[S: Space, A](
        self, point: Point[S, WorldFrame], sightings: Sequence[Sighting[S, A]]
    ) -> Sequence[Point[S, WorldFrame]]:
        """The mirror images in the line or plane through the centres. In space the
        centres may be spread little in two directions, so each of them counts."""
        return Sphere.mirror_images(point, self._spheres(sightings))

    def _is_reliable[S: Space, A](
        self,
        point: Point[S, WorldFrame],
        covariance: Matrix,
        sightings: Sequence[Sighting[S, A]],
    ) -> bool:
        nearest = min(s.center.distance_to(point) for s in self._spheres(sightings))
        spread = math.sqrt(float(np.linalg.eigvalsh(covariance)[-1]))
        return spread <= self._max_spread * nearest

    @staticmethod
    def _spheres[S: Space, A](
        sightings: Sequence[Sighting[S, A]],
    ) -> Sequence[Sphere[S, WorldFrame]]:
        spheres = (sighting.observation.sphere(sighting.pose) for sighting in sightings)
        return [sphere for sphere in spheres if sphere is not None]
