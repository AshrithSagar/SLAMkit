"""
Map managers
============
Deciding which landmarks stay in the map.

Data association is decided once and never revisited: a reading that falls
outside every gate starts a new landmark, even if it was of an old one seen from
a pose that had drifted. Later sightings often make it plain that two landmarks
are one, or that one was never there. A ``MapManager`` looks at a map hypothesis
after every update and acts on that.

Like an associator, it knows nothing about the estimator. It works on the
operations every ``MapHypothesis`` has (``merge``, ``remove``, ``confirm``,
``track``, ``squared_separations``), and each backend carries them out in its
own exact way.
"""
# src/slamkit/estimation/management/base.py

from abc import ABC, abstractmethod
from collections.abc import Sequence

from slamkit.core.spaces import Space
from slamkit.estimation.estimator import MapHypothesis
from slamkit.sensing.observation import Observation

__all__ = [
    "KeepEverything",
    "ManagerSequence",
    "MapManager",
]


class MapManager(ABC):
    """Tidies one map hypothesis. Holds no state about it, so one manager can serve
    every particle of a particle filter."""

    @property
    def starts_provisional(self) -> bool:
        """Whether this manager needs new landmarks to start out unconfirmed."""
        return False

    @abstractmethod
    def manage[S: Space, A](
        self, hypothesis: MapHypothesis[S, A], observations: Sequence[Observation[S]]
    ) -> None:
        """Tidy ``hypothesis``, into which ``observations`` have just been folded."""


class KeepEverything(MapManager):
    """Leaves the map as association made it."""

    def manage[S: Space, A](
        self, hypothesis: MapHypothesis[S, A], observations: Sequence[Observation[S]]
    ) -> None:
        pass


class ManagerSequence(MapManager):
    """Runs several managers in the order given (composite)."""

    def __init__(self, *managers: MapManager) -> None:
        self._managers = managers

    @property
    def starts_provisional(self) -> bool:
        return any(manager.starts_provisional for manager in self._managers)

    def manage[S: Space, A](
        self, hypothesis: MapHypothesis[S, A], observations: Sequence[Observation[S]]
    ) -> None:
        for manager in self._managers:
            manager.manage(hypothesis, observations)
