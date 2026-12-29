"""
Visualize
=========
Draws the ready-made figures from two simulated drives, each in light and dark::

    uv run --extra viz python examples/visualize.py --out figures
    uv run --extra viz python examples/visualize.py --out figures --only graph helix

All of them take about two minutes; most of that is FastSLAM and the animation.
"""
# examples/visualize.py

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from itertools import pairwise
from pathlib import Path

import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.core import BodyFrame, LandmarkId, Planar, Spatial, WorldFrame
from slamkit.estimation import EkfSlam, FastSlam, GraphSlam, UkfSlam
from slamkit.estimation.particle import ObservationProposal
from slamkit.geometry import SE2, Point2
from slamkit.motion import (
    Odometry,
    Odometry3,
    OdometryMotionModel,
    OdometryMotionModel3,
)
from slamkit.sensing import (
    PointSensor,
    RangeBearingElevationModel,
    RangeBearingModel,
    SensingRange,
)
from slamkit.simulation import HelixPath, LandmarkWorld, Simulator
from slamkit.visualization import (
    Animation,
    BeliefRecorder,
    BeliefSource,
    Figure,
    GaussianSource,
    GraphSource,
    OrbitView,
    ParticleSource,
    Recording,
    Theme,
    TopView,
)
from slamkit.visualization.figures import (
    ComparisonFigure,
    ConsistencyFigure,
    OptimizationFigure,
    RunAnimation,
    Setting,
    SnapshotFigure,
    TrajectoryFigure,
)
from slamkit.visualization.rendering.matplotlib import MatplotlibRenderer
from slamkit.visualization.rendering.plotly import PlotlyRenderer


class Circuit:
    """A closed, winding course, driven a little further than once around, so that
    the robot meets its first landmarks again."""

    def __init__(self, radius: float, steps_per_lap: int, steps: int) -> None:
        self._radius = radius
        self._lap = steps_per_lap
        self._steps = steps

    def poses(self) -> list[SE2[WorldFrame, BodyFrame]]:
        poses: list[SE2[WorldFrame, BodyFrame]] = []
        for step in range(self._steps + 1):
            (x0, y0), (x1, y1) = self._point(step - 0.5), self._point(step + 0.5)
            poses.append(SE2(*self._point(step), math.atan2(y1 - y0, x1 - x0)))
        return poses

    def odometry(self) -> list[Odometry]:
        steps = [a.between(b) for a, b in pairwise(self.poses())]
        return [Odometry(step.x, step.y, step.theta) for step in steps]

    def roadside(self, count: int, rng: np.random.Generator) -> LandmarkWorld[Planar]:
        """Landmarks on alternating sides of the course."""
        poses = self.poses()
        landmarks: dict[LandmarkId, Point2[WorldFrame]] = {}
        for i in range(count):
            beside = Point2[BodyFrame](
                rng.uniform(-0.8, 0.8), (-1.0) ** (i + 1) * rng.uniform(1.8, 3.6)
            )
            landmarks[LandmarkId(i)] = poses[round(i * self._lap / count)].transform(
                beside
            )
        return LandmarkWorld(landmarks)

    def _point(self, step: float) -> tuple[float, float]:
        angle = 2.0 * math.pi * step / self._lap - math.pi / 2.0
        wobble = 0.22 * math.cos(2.0 * angle) + 0.1 * math.sin(3.0 * angle)
        r = self._radius * (1.0 + wobble)
        return 1.25 * r * math.cos(angle), r * math.sin(angle)


class Drive:
    """One lap in the plane, recorded with every estimator (each only when asked).

    The seed was picked for a clear picture: dead reckoning drifts visibly, and the
    EKF corrects it. Not every seed does that. ``docs/guides/visualization.md`` says
    what the first twelve look like.
    """

    SEED = 2
    LAP = 150
    PARTICLES = 60

    def __init__(self) -> None:
        circuit = Circuit(11.0, steps_per_lap=self.LAP, steps=self.LAP + 22)
        rng = np.random.default_rng(self.SEED)
        lidar = PointSensor(
            "lidar",
            RangeBearingModel(range_std=0.15, bearing_std=math.radians(1.5)),
            sensing_range=SensingRange(
                max_range=6.5, field_of_view=math.radians(200.0)
            ),
        )
        self.motion = OdometryMotionModel(
            translation_noise=0.08, rotation_noise=0.04, drift_per_meter=0.012
        )
        self.start = circuit.poses()[0]
        self.dataset = Simulator(
            circuit.roadside(26, rng),
            self.motion,
            [lidar],
            rng,
            initial_pose=self.start,
        ).run(circuit.odometry())
        self.setting = Setting[Planar].of(self.dataset, self.motion, TopView())

    @cached_property
    def ekf(self) -> Recording[Planar]:
        return self._record(
            GaussianSource(EkfSlam(self.motion, KnownCorrespondence(), self.start))
        )

    @cached_property
    def ukf(self) -> Recording[Planar]:
        return self._record(
            GaussianSource(UkfSlam(self.motion, KnownCorrespondence(), self.start))
        )

    @cached_property
    def fastslam_1(self) -> Recording[Planar]:
        return self._record(
            ParticleSource(
                FastSlam(
                    self.motion,
                    KnownCorrespondence(),
                    np.random.default_rng(self.SEED),
                    self.PARTICLES,
                    initial_pose=self.start,
                )
            )
        )

    @cached_property
    def fastslam_2(self) -> Recording[Planar]:
        return self._record(
            ParticleSource(
                FastSlam(
                    self.motion,
                    KnownCorrespondence(),
                    np.random.default_rng(self.SEED),
                    self.PARTICLES,
                    initial_pose=self.start,
                    proposal=ObservationProposal(),
                )
            ),
        )

    @cached_property
    def graph(self) -> Recording[Planar]:
        source = GraphSource(self.graph_slam(optimize_every=43), covariances=True)
        return self._record(source, every=len(self.dataset))

    def graph_slam(self, optimize_every: int) -> GraphSlam[Planar, Odometry]:
        return GraphSlam(
            self.motion,
            KnownCorrespondence(),
            initial_pose=self.start,
            optimize_every=optimize_every,
        )

    def _record(
        self, source: BeliefSource[Planar, Odometry], every: int = 1
    ) -> Recording[Planar]:
        return BeliefRecorder[Planar, Odometry].record(source, self.dataset, every)


class Climb:
    """Two turns of a helix in space, with GraphSLAM."""

    SEED = 7

    def __init__(self) -> None:
        lidar = PointSensor(
            "lidar",
            RangeBearingElevationModel(0.1, math.radians(1.0), math.radians(1.0)),
            sensing_range=SensingRange(max_range=9.0),
        )
        motion = OdometryMotionModel3(
            translation_noise=0.05, rotation_noise=0.05, drift_per_meter=0.012
        )
        world = LandmarkWorld.uniform_in_space(
            20,
            np.random.default_rng(self.SEED),
            x_range=(-9.0, 11.0),
            y_range=(-4.0, 16.0),
            z_range=(-1.0, 10.0),
        )
        path = HelixPath(radius=6.0, climb_per_loop=4.0, steps_per_loop=60, loops=2)
        self.dataset = Simulator(
            world, motion, [lidar], np.random.default_rng(self.SEED)
        ).run(path.odometry())
        self.setting = Setting[Spatial].of(self.dataset, motion, OrbitView())
        slam = GraphSlam(motion, KnownCorrespondence(), optimize_every=20)
        self.recording = BeliefRecorder[Spatial, Odometry3].record(
            GraphSource(slam, covariances=True), self.dataset, every=len(self.dataset)
        )


class Gallery:
    """Every figure by name, drawn in both themes."""

    CLOSURE = 144
    """The step at which the drive sees its first landmark again."""

    def __init__(self, out: Path) -> None:
        self._out = out
        self._themes = (Theme.light(), Theme.dark())
        self._pictures: Mapping[str, Callable[[], None]] = {
            "trajectory": lambda: self._save("trajectory", self._trajectory()),
            "loop-closure": lambda: self._save("loop-closure", self._loop_closure()),
            "comparison": lambda: self._save("comparison", self._comparison()),
            "consistency": lambda: self._save("consistency", self._consistency()),
            "particles": lambda: self._save("particles", self._particles()),
            "graph": lambda: self._save("graph", self._graph()),
            "helix": self._helix,
            "run": self._run,
        }

    @cached_property
    def drive(self) -> Drive:
        return Drive()

    @property
    def names(self) -> Sequence[str]:
        return tuple(self._pictures)

    def draw(self, names: Sequence[str]) -> None:
        self._out.mkdir(parents=True, exist_ok=True)
        for name in names:
            self._pictures[name]()

    # ── The figures ───────────────────────────────────────────────────────────

    def _trajectory(self) -> Figure:
        return TrajectoryFigure(
            self.drive.setting,
            self.drive.ekf,
            "EKF-SLAM after one lap",
            "The path jumps where the robot recognises where it started.",
        ).build()

    def _loop_closure(self) -> Figure:
        return SnapshotFigure(
            self.drive.setting,
            self.drive.ekf,
            {self.CLOSURE - 1: "One step before", self.CLOSURE + 4: "Five steps later"},
            title="Closing the loop",
            subtitle="Seeing old landmarks again corrects the pose and, through their "
            "correlations, the whole map.",
            size=(9.6, 4.8),
        ).build()

    def _comparison(self) -> Figure:
        drive = self.drive
        return ComparisonFigure(
            drive.setting,
            {
                "EKF-SLAM": drive.ekf,
                "UKF-SLAM": drive.ukf,
                "FastSLAM 1.0": drive.fastslam_1,
                "FastSLAM 2.0": drive.fastslam_2,
                "GraphSLAM": drive.graph,
            },
            subtitle="Filters show each pose as it was estimated at the time; "
            "GraphSLAM revises all of them.",
        ).build()

    def _consistency(self) -> Figure:
        truth = self.drive.setting.truth
        return ConsistencyFigure(
            truth,
            {"EKF": self.drive.ekf, "UKF": self.drive.ukf},
            subtitle="One run. The error should stay in its ±3σ band, and NEES near "
            "the number of degrees of freedom.",
        ).build()

    def _particles(self) -> Figure:
        return SnapshotFigure(
            self.drive.setting,
            self.drive.fastslam_1,
            {
                20: "Step 20",
                105: "Step 105: rival hypotheses",
                self.CLOSURE - 1: "Before closing the loop",
                self.CLOSURE + 8: "After",
            },
            window=14.0,
            title="FastSLAM: 60 particles, 60 maps",
            subtitle="The estimate is the heaviest particle, so it jumps when "
            "another takes over. Closing the loop leaves only those that agree.",
            size=(8.4, 7.8),
        ).build()

    def _graph(self) -> Figure:
        source = GraphSource(self.drive.graph_slam(optimize_every=0))
        BeliefRecorder[Planar, Odometry].record(
            source, self.drive.dataset, every=len(self.drive.dataset)
        )
        before = source.snapshot()
        source.estimator.optimize()
        return OptimizationFigure(
            self.drive.setting,
            before,
            source.snapshot(),
            subtitle="Back at the start, old landmarks are not where dead reckoning "
            "expects them. Moving every pose a little settles it.",
        ).build()

    def _helix(self) -> None:
        climb = Climb()
        figure = TrajectoryFigure(
            climb.setting,
            climb.recording,
            "GraphSLAM in space",
            "The estimators are the ones used in the plane; only the sensor and "
            "motion model are 3D.",
            size=(7.2, 5.3),
        ).build()
        self._save("helix", figure)
        for theme in self._themes:
            path = self._out / f"helix-{theme.name}.html"
            PlotlyRenderer(theme, embed_library=False).save(figure, path)
            print(path)

    def _run(self) -> None:
        animation: Animation = RunAnimation(
            self.drive.setting,
            self.drive.ekf,
            "EKF-SLAM: uncertainty grows, until the loop closes",
            events={self.CLOSURE: "loop closes"},
            stride=2,
        ).build()
        for theme in self._themes:
            path = self._out / f"run-{theme.name}.gif"
            MatplotlibRenderer(theme, dpi=100.0).animate(animation, path)
            print(path)

    def _save(self, name: str, figure: Figure) -> None:
        for theme in self._themes:
            path = self._out / f"{name}-{theme.name}.png"
            MatplotlibRenderer(theme, dpi=130.0).save(figure, path)
            print(path)


class Main:
    @staticmethod
    def run() -> None:
        parser = argparse.ArgumentParser(description="Draw the example figures.")
        parser.add_argument("--out", type=Path, default=Path("figures"))
        parser.add_argument("--only", nargs="+", metavar="NAME", help="some of them")
        arguments = parser.parse_args()
        gallery = Gallery(arguments.out)
        chosen: Sequence[str] = arguments.only or gallery.names
        unknown = set(chosen) - set(gallery.names)
        if unknown:
            parser.error(f"choose from {', '.join(gallery.names)}")
        gallery.draw(chosen)


if __name__ == "__main__":
    Main.run()
