"""
Single-shot initialisation
==========================
"""
# src/slamkit/initialization/single_shot.py

from collections.abc import Sequence

import numpy as np

from slamkit.core.arrays import Matrix
from slamkit.core.spaces import Space
from slamkit.initialization.base import (
    LandmarkInitializer,
    LandmarkPlacement,
    Sighting,
)

__all__ = [
    "SingleShotInitializer",
]


class SingleShotInitializer(LandmarkInitializer):
    """Inverts the newest reading through its sensor model (undelayed
    initialisation). Waits forever for sensors that cannot invert one reading;
    combine with a triangulating initialiser for those.

    The landmark then depends on the newest pose alone."""

    def initialize[S: Space, A](
        self, sightings: Sequence[Sighting[S, A]]
    ) -> LandmarkPlacement[S] | None:
        if not sightings:
            return None
        *earlier, latest = sightings
        implied = latest.observation.initialize_landmark(latest.pose)
        if implied is None:
            return None
        unused = Matrix(np.zeros_like(implied.wrt_pose))
        return LandmarkPlacement(
            implied.position,
            (*(unused for _ in earlier), implied.wrt_pose),
            implied.measurement_covariance,
        )
