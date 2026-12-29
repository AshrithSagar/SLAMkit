"""
Scene elements
==============
What can be in a picture of SLAM, as plain values in world coordinates.

Every element is generic in the space, carries a ``Role`` instead of a colour,
and knows nothing about plotting libraries. A library is reached through a
``Painter``, which has one method per kind of element: adding a kind of element
makes every painter that does not handle it yet a type error.
"""
# src/slamkit/visualization/elements.py

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.visualization.ellipsoid import Ellipsoid
from slamkit.visualization.role import Role

__all__ = [
    "Cloud",
    "LegendKey",
    "Link",
    "Links",
    "Mark",
    "Markers",
    "Note",
    "Painter",
    "Path",
    "Region",
    "Robot",
    "SceneElement",
]


class Mark(Enum):
    """The shape of a mark, for the key beside its name in a legend."""

    LINE = auto()
    POINT = auto()
    AREA = auto()


@dataclass(frozen=True, slots=True)
class LegendKey:
    role: Role
    mark: Mark
    label: str

    @property
    def rank(self) -> int:
        """Where it belongs in a legend: roles in their own order, then the areas,
        which qualify what came before."""
        position = tuple(Role).index(self.role)
        return position + (len(Role) if self.mark is Mark.AREA else 0)

    @staticmethod
    def arranged(keys: Iterable[LegendKey]) -> tuple[LegendKey, ...]:
        """Sorted by rank, with one key per label. The result does not depend on the
        order in which things were drawn, so a role is found in the same place in
        every figure. Of several keys with one label, the last in rank stands."""
        ranked = sorted(keys, key=lambda key: key.rank)
        return tuple({key.label: key for key in ranked}.values())


class Painter[S: Space](ABC):
    """Draws the elements of a scene with some library."""

    @abstractmethod
    def path(self, path: Path[S]) -> None: ...

    @abstractmethod
    def markers(self, markers: Markers[S]) -> None: ...

    @abstractmethod
    def region(self, region: Region[S]) -> None: ...

    @abstractmethod
    def robot(self, robot: Robot[S]) -> None: ...

    @abstractmethod
    def cloud(self, cloud: Cloud[S]) -> None: ...

    @abstractmethod
    def links(self, links: Links[S]) -> None: ...

    @abstractmethod
    def note(self, note: Note[S]) -> None: ...


@dataclass(frozen=True, slots=True)
class SceneElement[S: Space](ABC):
    """Something to draw, and what it means."""

    role: Role

    @abstractmethod
    def paint(self, painter: Painter[S]) -> None:
        """Hand this element to the painter's method for its kind."""

    @abstractmethod
    def coordinates(self) -> Matrix:
        """The points a view has to contain to show this element, one per row."""

    def legend_key(self) -> LegendKey | None:
        """How a legend should explain this element, if it needs explaining."""
        return None

    @staticmethod
    def _stack(points: Iterable[Point[S, WorldFrame]]) -> Matrix:
        rows = [point.to_vector() for point in points]
        return Matrix(np.stack(rows)) if rows else Matrix(np.zeros((0, 0)))


@dataclass(frozen=True, slots=True)
class Path[S: Space](SceneElement[S]):
    """A trajectory."""

    points: tuple[Point[S, WorldFrame], ...]

    @staticmethod
    def through[T: Space](
        role: Role, poses: Iterable[Pose[T, WorldFrame, BodyFrame]]
    ) -> Path[T]:
        return Path(role, tuple(pose.position for pose in poses))

    def paint(self, painter: Painter[S]) -> None:
        painter.path(self)

    def coordinates(self) -> Matrix:
        return self._stack(self.points)

    def legend_key(self) -> LegendKey:
        return LegendKey(self.role, Mark.LINE, self.role.value)


@dataclass(frozen=True, slots=True)
class Markers[S: Space](SceneElement[S]):
    """Single points: landmarks, usually."""

    points: tuple[Point[S, WorldFrame], ...]
    names: tuple[str, ...] = ()
    """One per point, or none. Interactive renderers show them on hover."""

    def __post_init__(self) -> None:
        if self.names and len(self.names) != len(self.points):
            raise ValueError("markers need one name per point, or no names")

    def paint(self, painter: Painter[S]) -> None:
        painter.markers(self)

    def coordinates(self) -> Matrix:
        return self._stack(self.points)

    def legend_key(self) -> LegendKey:
        return LegendKey(self.role, Mark.POINT, self.role.value)


@dataclass(frozen=True, slots=True)
class Region[S: Space](SceneElement[S]):
    """Where a point lies with probability ``confidence``: an ellipse in the plane,
    an ellipsoid in space."""

    mean: Point[S, WorldFrame]
    covariance: Matrix
    """Of the position, along the world axes."""
    confidence: float

    @staticmethod
    def of_position[T: Space](
        role: Role,
        pose: Pose[T, WorldFrame, BodyFrame],
        covariance: Matrix,
        confidence: float,
    ) -> Region[T]:
        """The region of a pose's position. ``covariance`` is that of the whole pose,
        in its right tangent space, so its translation block is along the *body*
        axes and is turned into the world here."""
        n = pose.position.DOF
        r = pose.rotation
        return Region(
            role, pose.position, Matrix(r @ covariance[:n, :n] @ r.T), confidence
        )

    @property
    def ellipsoid(self) -> Ellipsoid:
        return Ellipsoid.of(self.mean.to_vector(), self.covariance, self.confidence)

    def paint(self, painter: Painter[S]) -> None:
        painter.region(self)

    def coordinates(self) -> Matrix:
        return Matrix(np.concatenate(self.ellipsoid.rings(samples=9)))

    def legend_key(self) -> LegendKey:
        return LegendKey(
            self.role, Mark.AREA, f"{self.confidence:.0%} confidence region"
        )


@dataclass(frozen=True, slots=True)
class Robot[S: Space](SceneElement[S]):
    """A pose, drawn as a dart that points along the body's +x axis."""

    pose: Pose[S, WorldFrame, BodyFrame]

    def faces(self, size: float) -> tuple[Matrix, ...]:
        """The polygons of a dart of length ``size``, one corner per row. In space it
        also gets a fin along +z, which shows roll."""
        body = np.array([[0.6, 0.0], [-0.4, 0.34], [-0.2, 0.0], [-0.4, -0.34]])
        faces = [body]
        if self.pose.translation.shape[0] > 2:
            fin = np.array([[0.1, 0.0, 0.0], [-0.4, 0.0, 0.32], [-0.2, 0.0, 0.0]])
            faces = [np.column_stack((body, np.zeros(len(body)))), fin]
        r, t = self.pose.rotation, self.pose.translation
        return tuple(Matrix(size * face @ r.T + t) for face in faces)

    def paint(self, painter: Painter[S]) -> None:
        painter.robot(self)

    def coordinates(self) -> Matrix:
        return self._stack((self.pose.position,))


@dataclass(frozen=True, slots=True)
class Cloud[S: Space](SceneElement[S]):
    """Weighted samples: a belief shown by where its hypotheses lie."""

    points: tuple[Point[S, WorldFrame], ...]
    weights: Vector
    """Relative; only the ratios matter."""

    def __post_init__(self) -> None:
        if self.weights.shape != (len(self.points),):
            raise ValueError("a cloud needs one weight per point")

    def relative_weights(self) -> Vector:
        """The weights with the largest scaled to 1."""
        peak = float(self.weights.max(initial=0.0))
        return Vector(self.weights / peak) if peak > 0.0 else self.weights

    def paint(self, painter: Painter[S]) -> None:
        painter.cloud(self)

    def coordinates(self) -> Matrix:
        return self._stack(self.points)

    def legend_key(self) -> LegendKey:
        return LegendKey(self.role, Mark.POINT, self.role.value)


@dataclass(frozen=True, slots=True)
class Link[S: Space]:
    """A straight connection between two points."""

    start: Point[S, WorldFrame]
    end: Point[S, WorldFrame]
    strength: float = 1.0
    """In ``[0, 1]``: how visible it should be next to the others."""


@dataclass(frozen=True, slots=True)
class Links[S: Space](SceneElement[S]):
    """Connections of one kind: observation rays, associations, graph edges."""

    links: tuple[Link[S], ...]

    def paint(self, painter: Painter[S]) -> None:
        painter.links(self)

    def coordinates(self) -> Matrix:
        return self._stack(p for link in self.links for p in (link.start, link.end))

    def legend_key(self) -> LegendKey:
        return LegendKey(self.role, Mark.LINE, self.role.value)


@dataclass(frozen=True, slots=True)
class Note[S: Space](SceneElement[S]):
    """A few words attached to a place."""

    anchor: Point[S, WorldFrame]
    text: str

    def paint(self, painter: Painter[S]) -> None:
        painter.note(self)

    def coordinates(self) -> Matrix:
        return self._stack((self.anchor,))
