"""A page with every kind of panel and element, for the renderer tests."""

import numpy as np

from slamkit.core import BodyFrame, Matrix, Planar, Space, Spatial, Vector, WorldFrame
from slamkit.geometry import SE2, SE3, SO3, Point, Point2, Point3, Pose
from slamkit.visualization import (
    Band,
    Chart,
    Cloud,
    Column,
    Curve,
    Event,
    Figure,
    Level,
    Link,
    Links,
    Markers,
    Note,
    OrbitView,
    Region,
    Robot,
    Role,
    Scene,
    Theme,
    TopView,
    View,
)
from slamkit.visualization import Path as Trajectory

THEMES = [Theme.light(), Theme.dark()]


def everything[S: Space](
    pose: Pose[S, WorldFrame, BodyFrame],
    points: tuple[Point[S, WorldFrame], ...],
    view: View[S],
) -> Scene[S]:
    """One element of every kind."""
    covariance = Matrix(np.diag([0.5, 0.2, 0.1][: points[0].DOF]))
    return Scene(
        (
            Trajectory(Role.TRUTH, points),
            Trajectory(Role.ODOMETRY, points[::-1]),
            Markers(Role.TRUE_LANDMARK, points),
            Markers(Role.LANDMARK, points, tuple(f"point {i}" for i in range(3))),
            Region(Role.LANDMARK, points[1], covariance, 0.95),
            Cloud(Role.HYPOTHESIS, points, Vector([0.2, 0.3, 0.5])),
            Links(Role.OBSERVATION, (Link(points[0], points[2], 0.5),)),
            Links(Role.ASSOCIATION, ()),
            Robot(Role.ESTIMATE, pose),
            Note(Role.ESTIMATE, points[0], "start"),
        ),
        view,
        "Everything",
        "a note",
    )


def flat() -> Scene[Planar]:
    points = tuple(Point2[WorldFrame](*p) for p in ((0.0, 0.0), (4.0, 1.0), (5.0, 7.0)))
    return everything(SE2[WorldFrame, BodyFrame](1.0, 1.0, 0.5), points, TopView())


def solid() -> Scene[Spatial]:
    corners = ((0.0, 0.0, 0.0), (4.0, 1.0, 2.0), (5.0, 7.0, 4.0))
    points = tuple(Point3[WorldFrame](*p) for p in corners)
    turn = SO3[WorldFrame, BodyFrame].exp(Vector([0.1, 0.2, 0.3]))
    pose = SE3[WorldFrame, BodyFrame](1.0, 1.0, 1.0, turn)
    return everything(pose, points, OrbitView())


def chart() -> Chart:
    x = Vector(np.arange(5.0))
    return Chart(
        curves=(Curve(Role.ESTIMATE, x, Vector(np.sin(x)), "error"),),
        bands=(Band(Role.ESTIMATE, x, Vector(-x), x, "±3σ"),),
        levels=(Level(0.0), Level(1.0, "expected")),
        events=(Event(2.0, "loop closes"),),
        title="A chart",
        x_range=(0.0, 4.0),
        y_range=(-5.0, 5.0),
    )


def page() -> Figure:
    return Figure(
        (Column((flat(),), 2.0), Column((solid(),)), Column((chart(), chart()))),
        "Title",
        "Subtitle",
        (12.0, 4.0),
    )
