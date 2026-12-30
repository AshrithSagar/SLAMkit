"""
Sensor errors that last
=======================
Whether the error of a sighting says anything about that of the next one.

A Kalman filter takes every sighting to be off independently of the others, so that
a hundred of them pin a landmark down ten times better than one. Real sensors are
often off by the same amount again and again: the lighting, the angle at which a
marker is seen or a calibration error hardly change from frame to frame.

An ``ErrorPersistence`` splits the noise ``R`` of a sensor into a part that lasts
and one that is fresh every time. The filter then estimates the lasting error of
each landmark's sightings along with everything else. Because it knows that error
to be there, repeated sightings do not make it sure of where the landmark is. They
still show how the robot moved in between, since the error cancels.
"""
# src/slamkit/estimation/gaussian/errors.py

import math
from abc import ABC, abstractmethod
from typing import final

__all__ = [
    "ErrorPersistence",
    "IndependentErrors",
    "LastingErrors",
]


class ErrorPersistence(ABC):
    """How the errors of successive sightings of one landmark hang together."""

    @property
    @abstractmethod
    def share(self) -> float:
        """The part of ``R`` that lasts, from 0 up to but not including 1."""

    @property
    @abstractmethod
    def retention(self) -> float:
        """How much of a lasting error is left after one motion, from 0 to 1."""


@final
class IndependentErrors(ErrorPersistence):
    """Every sighting is off on its own: the textbook assumption."""

    @property
    def share(self) -> float:
        return 0.0

    @property
    def retention(self) -> float:
        return 0.0


@final
class LastingErrors(ErrorPersistence):
    """A lasting error that fades exponentially: a first-order Gauss-Markov process.

    ``duration`` is the number of motions after which the correlation has dropped to
    ``1/e``. The errors of sightings ``n`` motions apart then have the correlation
    ``share · exp(-n / duration)``, which is how to read both off a recording with
    ground truth.
    """

    def __init__(self, share: float, duration: float) -> None:
        if not 0.0 <= share < 1.0:
            raise ValueError("share must be at least 0 and below 1")
        if not duration > 0.0:
            raise ValueError("duration must be positive")
        self._share = share
        self._retention = math.exp(-1.0 / duration)

    @property
    def share(self) -> float:
        return self._share

    @property
    def retention(self) -> float:
        return self._retention
