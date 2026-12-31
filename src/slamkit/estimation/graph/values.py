"""
Keys and values
===============
Variables of a SLAM factor graph, and an assignment of estimates to them.

Keys are typed by what they name, and ``Values`` is typed accordingly:
in a ``Values[S]``, ``values[PoseKey(3)]`` is statically a ``Pose[S, WorldFrame,
BodyFrame]`` and ``values[LandmarkKey(7)]`` a ``Point[S, WorldFrame]``. A key only
names a variable; how many degrees of freedom it has is up to its value.
"""
# src/slamkit/estimation/graph/values.py

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import overload

from slamkit.core.arrays import Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose

__all__ = [
    "Key",
    "LandmarkKey",
    "PoseKey",
    "Values",
]


@dataclass(frozen=True, slots=True, order=True)
class PoseKey:
    """The robot pose at timestep ``index``."""

    index: int

    def __str__(self) -> str:
        return f"x{self.index}"


@dataclass(frozen=True, slots=True, order=True)
class LandmarkKey:
    """The position of landmark ``landmark_id``."""

    landmark_id: LandmarkId

    def __str__(self) -> str:
        return f"l{self.landmark_id}"


type Key = PoseKey | LandmarkKey


class Values[S: Space]:
    """A typed assignment ``key → manifold value``."""

    def __init__(self) -> None:
        self._poses: dict[PoseKey, Pose[S, WorldFrame, BodyFrame]] = {}
        self._landmarks: dict[LandmarkKey, Point[S, WorldFrame]] = {}

    @overload
    def __getitem__(self, key: PoseKey) -> Pose[S, WorldFrame, BodyFrame]: ...
    @overload
    def __getitem__(self, key: LandmarkKey) -> Point[S, WorldFrame]: ...
    def __getitem__(
        self, key: Key
    ) -> Pose[S, WorldFrame, BodyFrame] | Point[S, WorldFrame]:
        match key:
            case PoseKey():
                return self._poses[key]
            case LandmarkKey():
                return self._landmarks[key]

    def set_pose(self, key: PoseKey, pose: Pose[S, WorldFrame, BodyFrame]) -> None:
        self._poses[key] = pose

    def set_landmark(self, key: LandmarkKey, landmark: Point[S, WorldFrame]) -> None:
        self._landmarks[key] = landmark

    def drop_landmark(self, key: LandmarkKey) -> None:
        del self._landmarks[key]

    def drop(self, keys: Iterable[Key]) -> None:
        """Forget the values of ``keys``."""
        for key in keys:
            match key:
                case PoseKey():
                    del self._poses[key]
                case LandmarkKey():
                    del self._landmarks[key]

    def take(self, other: Values[S], keys: Iterable[Key]) -> None:
        """Take over the values that ``other`` has for ``keys``."""
        for key in keys:
            match key:
                case PoseKey():
                    self._poses[key] = other._poses[key]
                case LandmarkKey():
                    self._landmarks[key] = other._landmarks[key]

    def __contains__(self, key: Key) -> bool:
        return key in self._poses or key in self._landmarks

    def __iter__(self) -> Iterator[Key]:
        yield from sorted(self._poses)
        yield from sorted(self._landmarks)

    def __len__(self) -> int:
        return len(self._poses) + len(self._landmarks)

    @property
    def poses(self) -> Mapping[PoseKey, Pose[S, WorldFrame, BodyFrame]]:
        return self._poses

    @property
    def landmarks(self) -> Mapping[LandmarkKey, Point[S, WorldFrame]]:
        return self._landmarks

    def retract(self, deltas: Mapping[Key, Vector]) -> Values[S]:
        """A new ``Values`` with ``value ⊕ deltas[key]`` for every key in ``deltas``."""
        result = self.copy()
        for key, delta in deltas.items():
            match key:
                case PoseKey():
                    result.set_pose(key, self._poses[key].oplus(delta))
                case LandmarkKey():
                    result.set_landmark(key, self._landmarks[key].oplus(delta))
        return result

    def copy(self) -> Values[S]:
        result = Values[S]()
        result._poses = dict(self._poses)
        result._landmarks = dict(self._landmarks)
        return result
