import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import BodyFrame, LandmarkId, WorldFrame
from slamkit.datasets import HeldSignal, MrclamLoader, RecordFile
from slamkit.estimation.gaussian import EkfSlam
from slamkit.geometry import SE2, Point2
from slamkit.motion import UnicycleMotionModel
from slamkit.pipeline import SlamRunner

# Everything below is synthetic: hand-made files in the MRCLAM format, not data.
START = 1248272260.0
BARCODES = {1: 5, 2: 14, 6: 72, 7: 27}
LANDMARKS = {6: (2.0, 1.0), 7: (-1.0, 3.0)}


class Fixture:
    """Writes one robot's files into a directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._write("Barcodes", [(s, b) for s, b in BARCODES.items()])
        self._write(
            "Landmark_Groundtruth",
            [(s, x, y, 0.001, 0.001) for s, (x, y) in LANDMARKS.items()],
        )

    def robot(
        self,
        odometry: Sequence[Sequence[float]],
        truth: Sequence[Sequence[float]],
        measurements: Sequence[Sequence[float]],
    ) -> Path:
        for kind, rows in (
            ("Odometry", odometry),
            ("Groundtruth", truth),
            ("Measurement", measurements),
        ):
            self._write(f"Robot1_{kind}", [(START + t, *rest) for t, *rest in rows])
        return self.directory

    def _write(self, name: str, rows: Sequence[Sequence[float]]) -> None:
        lines = ["# synthetic test data", "# columns as in MRCLAM"]
        lines += ["\t".join(f"{value:.6f}" for value in row) for row in rows]
        (self.directory / f"{name}.dat").write_text("\n".join(lines) + "\n")


def turning_log(directory: Path) -> Path:
    """One second on the spot, turning through ±π."""
    return Fixture(directory).robot(
        odometry=[(0.0, 1.0, 0.0), (0.25, 3.0, 0.4), (1.0, 0.0, 0.0)],
        truth=[(0.0, 1.0, 2.0, 3.0), (1.0, 1.0, 2.0, -3.0)],
        measurements=[
            (0.52, 72, 2.5, 0.1),
            (0.53, 14, 1.0, 0.0),  # another robot
            (0.54, 99, 1.0, 0.0),  # a misread barcode
            (1.0, 27, 3.0, -0.2),
        ],
    )


class TestMrclamLoader:
    def test_controls_average_the_commands_over_each_step(self, tmp_path: Path) -> None:
        dataset = MrclamLoader(turning_log(tmp_path), time_step=0.5).load()
        first, second = (step.control for step in dataset)
        assert (first.linear, first.angular) == pytest.approx((2.0, 0.2))
        assert (second.linear, second.angular) == pytest.approx((3.0, 0.4))
        assert first.dt == second.dt == 0.5

    def test_heading_is_interpolated_across_the_wrap(self, tmp_path: Path) -> None:
        dataset = MrclamLoader(turning_log(tmp_path), time_step=0.5).load()
        assert dataset.ground_truth is not None
        start, middle, end = map(SE2.of, dataset.ground_truth.trajectory)
        assert dataset.initial_pose == dataset.ground_truth.trajectory[0]
        assert start.theta == pytest.approx(3.0)
        assert abs(middle.theta) == pytest.approx(math.pi)
        assert end.theta == pytest.approx(-3.0)
        assert (middle.x, middle.y) == pytest.approx((1.0, 2.0))

    def test_keeps_landmark_sightings_only(self, tmp_path: Path) -> None:
        dataset = MrclamLoader(turning_log(tmp_path), time_step=0.5).load()
        assert [[o.tag for o in step.observations] for step in dataset] == [[6], [7]]
        (observation,) = dataset.steps[0].observations
        assert "RangeBearing(range=2.5, bearing=0.1" in repr(observation)
        assert dataset.ground_truth is not None
        assert set(dataset.ground_truth.landmarks) == {LandmarkId(6), LandmarkId(7)}

    def test_tags_are_optional(self, tmp_path: Path) -> None:
        loader = MrclamLoader(
            turning_log(tmp_path), time_step=0.5, tag_observations=False
        )
        tags = [o.tag for step in loader.load() for o in step.observations]
        assert tags == [None, None]

    @pytest.mark.parametrize("tagged", [True, False])
    def test_a_step_sees_each_landmark_once(self, tmp_path: Path, tagged: bool) -> None:
        """A camera faster than the steps sights a landmark again and again. The
        sighting nearest to the step's end stands for the others."""
        directory = Fixture(tmp_path).robot(
            odometry=[(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
            truth=[(0.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)],
            measurements=[
                (0.6, 72, 6.6, 0.0),
                (0.7, 27, 7.7, 0.0),
                (0.9, 72, 6.9, 0.0),
                (1.2, 72, 6.2, 0.0),
                (1.4, 27, 7.4, 0.0),
                (1.6, 72, 6.0, 0.0),
            ],
        )
        loader = MrclamLoader(directory, time_step=1.0, tag_observations=tagged)
        # Straight ahead of a robot at the origin: the range is where it is along x.
        origin = SE2[WorldFrame, BodyFrame]()
        ranges: list[list[float]] = []
        for step in loader.load():
            implied = [o.initialize_landmark(origin) for o in step.observations]
            places = [Point2.of(i.position).x for i in implied if i is not None]
            ranges.append(sorted(places))
        assert ranges == [[6.9, 7.7], [6.0]]

    def test_delayed_commands_act_later(self, tmp_path: Path) -> None:
        loader = MrclamLoader(turning_log(tmp_path), time_step=0.25, command_delay=0.25)
        dataset = loader.load()
        # The first command starts to act at 0.25 s, which is where the run begins.
        speeds = [step.control.linear for step in dataset]
        assert speeds == pytest.approx([1.0, 3.0, 3.0])
        assert dataset.ground_truth is not None
        turned = SE2.of(dataset.initial_pose).angle_to(
            SE2[WorldFrame, BodyFrame](1.0, 2.0, 3.0)
        )
        assert turned == pytest.approx(0.25 * (2.0 * math.pi - 6.0))
        # Sightings keep their own time: 0.52 s is the end of the first step.
        assert [[o.tag for o in step.observations] for step in dataset] == [
            [6],
            [],
            [7],
        ]

    def test_sightings_are_spaced_by_landmark(self, tmp_path: Path) -> None:
        times = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        directory = Fixture(tmp_path).robot(
            odometry=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
            truth=[(0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)],
            measurements=[(t, 72, 1.0 + t, 0.0) for t in times] + [(0.4, 27, 3.0, 0.0)],
        )

        def seen(interval: float) -> list[list[int | None]]:
            loader = MrclamLoader(directory, sighting_interval=interval)
            return [[o.tag for o in step.observations] for step in loader.load()]

        assert sum(6 in step for step in seen(0.0)) == len(times)
        # The other landmark, seen in between, has a clock of its own.
        assert seen(0.3) == [[6], [], [], [6, 7], [], [], [6], [], [], []]

    def test_first_command_may_be_stamped_too_late(self, tmp_path: Path) -> None:
        directory = Fixture(tmp_path).robot(
            odometry=[(0.1, 9.0, 0.0), (0.0, 1.0, 0.0), (0.5, 1.0, 0.0)],
            truth=[(0.0, 0.0, 0.0, 0.0), (0.5, 0.5, 0.0, 0.0)],
            measurements=[(0.1, 72, 1.0, 0.0)],
        )
        dataset = MrclamLoader(directory).load()
        assert [step.control.linear for step in dataset] == pytest.approx([1.0] * 5)

    def test_corrections_exchange_landmarks(self, tmp_path: Path) -> None:
        six, seven = LandmarkId(6), LandmarkId(7)
        directory = turning_log(tmp_path)
        loader = MrclamLoader(directory, corrections={six: seven, seven: six})
        truth = loader.load().ground_truth
        assert truth is not None
        assert truth.landmarks[six] == Point2[WorldFrame](*LANDMARKS[7])
        assert truth.landmarks[seven] == Point2[WorldFrame](*LANDMARKS[6])
        with pytest.raises(ValueError, match="exchange"):
            MrclamLoader(directory, corrections={six: seven})

    def test_duration_cuts_the_run(self, tmp_path: Path) -> None:
        loader = MrclamLoader(turning_log(tmp_path), time_step=0.25, duration=0.6)
        assert len(loader.load()) == 2

    def test_estimator_follows_a_consistent_log(self, tmp_path: Path) -> None:
        radius, turn = 2.0, 0.5
        times = np.arange(0.0, 4.01, 0.1)
        poses = [
            SE2[WorldFrame, BodyFrame](
                radius * math.sin(turn * t),
                radius * (1 - math.cos(turn * t)),
                turn * t,
            )
            for t in times
        ]
        sightings: list[tuple[float, ...]] = []
        for t, pose in zip(times[2::2], poses[2::2], strict=True):  # step ends
            for subject, (x, y) in LANDMARKS.items():
                dx, dy = x - pose.x, y - pose.y
                bearing = math.atan2(dy, dx) - pose.theta
                sightings.append((t, BARCODES[subject], math.hypot(dx, dy), bearing))
        directory = Fixture(tmp_path).robot(
            odometry=[(float(t), radius * turn, turn) for t in times],
            truth=[
                (float(t), p.x, p.y, p.theta) for t, p in zip(times, poses, strict=True)
            ],
            measurements=sightings,
        )
        dataset = MrclamLoader(directory, time_step=0.2).load()
        estimator = EkfSlam(
            UnicycleMotionModel(),
            KnownCorrespondence(),
            initial_pose=dataset.initial_pose,
        )
        result = SlamRunner(estimator).run(dataset)
        assert dataset.ground_truth is not None
        truth = dataset.ground_truth
        assert (
            result.final.pose.position.distance_to(truth.trajectory[-1].position) < 0.01
        )
        for landmark_id, point in truth.landmarks.items():
            assert result.final.landmarks[landmark_id].distance_to(point) < 0.01


class TestMrclamErrors:
    def test_bad_line_names_file_and_line(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.dat"
        path.write_text("# header\n1 2\n1 oops\n")
        with pytest.raises(ValueError, match=r"bad\.dat:3"):
            RecordFile(path).table(2)

    def test_logs_that_do_not_overlap(self, tmp_path: Path) -> None:
        directory = Fixture(tmp_path).robot(
            odometry=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
            truth=[(5.0, 0.0, 0.0, 0.0), (6.0, 0.0, 0.0, 0.0)],
            measurements=[(0.5, 72, 1.0, 0.0)],
        )
        with pytest.raises(ValueError, match="overlap"):
            MrclamLoader(directory).load()

    def test_time_step_must_be_positive(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="time_step"):
            MrclamLoader(tmp_path, time_step=0.0)

    def test_signal_is_not_extrapolated(self) -> None:
        signal = HeldSignal(np.array([0.0, 1.0]), np.array([[1.0], [2.0]]))
        with pytest.raises(ValueError, match="not inside"):
            signal.mean(0.5, 1.5)
