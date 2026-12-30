"""
UTIAS MRCLAM
============
The UTIAS multi-robot cooperative localisation and mapping dataset (Leung et al.,
IJRR 2011): wheeled robots in the plane, each logging its velocity commands and
the range and bearing to barcoded cylinders, with motion-capture ground truth.

One loader reads one robot of one of the recordings. Its directory holds:

============================ ==================================
``Barcodes.dat``             subject, barcode
``Landmark_Groundtruth.dat`` subject, x, y, σx, σy
``Robot{n}_Odometry.dat``    time, v, ω
``Robot{n}_Measurement.dat`` time, barcode, range, bearing
``Robot{n}_Groundtruth.dat`` time, x, y, θ
============================ ==================================

Subjects 1-5 are the robots and 6-20 the landmarks. Only sightings of landmarks
are kept: other robots move, so they cannot be part of the map, and a barcode
that names no subject is a misread.
"""
# src/slamkit/datasets/mrclam.py

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import numpy.typing as npt

from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Planar
from slamkit.datasets.loader import DatasetLoader
from slamkit.datasets.records import RecordFile
from slamkit.datasets.signals import HeldSignal, TimedPoses
from slamkit.geometry.point import Point2
from slamkit.geometry.se2 import SE2
from slamkit.motion.controls import VelocityCommand
from slamkit.pipeline.dataset import Dataset, GroundTruth, SlamStep
from slamkit.sensing.measurement import RangeBearing
from slamkit.sensing.models import RangeBearingModel
from slamkit.sensing.sensor import PointObservation, PointSensor

__all__ = [
    "MrclamLoader",
]


@dataclass(frozen=True, slots=True)
class _Sighting:
    delay: float
    """How far from the end of its step it was made, either way, in steps."""
    observation: PointObservation[Planar, RangeBearing]


class MrclamLoader(DatasetLoader[Planar, VelocityCommand]):
    """One robot's log, resampled to steps of ``time_step`` seconds.

    A step's control is the average command over its interval, and its
    observations are the sightings logged closest to its end. Ground truth is
    interpolated to the step times, and the first pose of it starts the run.

    The observations of a step count as simultaneous, and associators rely on a
    sensor seeing each landmark once at a time. So if a step is long enough for
    several sightings of one landmark, only the one closest to its end is kept. The
    barcode decides that, even if it is then withheld. A shorter ``time_step``
    keeps more sightings.

    ``sighting_interval`` (seconds) drops a sighting of a landmark that comes sooner
    than that after the last one kept. The camera's errors last: a range that is off
    is off by the same in the next frame, and mostly still a second later. Estimators
    take every sighting for new evidence, so many alike make them far too sure. As
    above, the barcode decides, even if it is then withheld.

    The dataset does not state the sensor's noise: ``range_std`` (metres) and
    ``bearing_std`` (radians) are starting points to tune. The camera is taken to
    sit at the robot's origin, facing forward.

    Without ``tag_observations`` the landmark identities are withheld, and the
    estimator has to associate. ``duration`` (seconds) cuts the run short.

    ``command_delay`` (seconds) is how long after a command the robot moves. The
    odometry files hold commands, not measured motion.

    ``corrections`` puts landmark labels right: ``{a: b, b: a}`` says that the
    position listed for ``a`` is that of ``b`` and the other way round. Only the
    ground truth changes, so it matters for scoring and not for the estimate.
    ``DATASET_1_CORRECTIONS`` is for the first recording, where every sighting of
    11 is at the place listed for 17, and of 17 at that of 11.
    """

    LANDMARK_SUBJECTS: ClassVar[range] = range(6, 21)
    DATASET_1_CORRECTIONS: ClassVar[Mapping[LandmarkId, LandmarkId]] = {
        LandmarkId(11): LandmarkId(17),
        LandmarkId(17): LandmarkId(11),
    }

    def __init__(
        self,
        directory: Path,
        robot: int = 1,
        time_step: float = 0.1,
        range_std: float = 0.15,
        bearing_std: float = 0.05,
        tag_observations: bool = True,
        duration: float | None = None,
        command_delay: float = 0.0,
        corrections: Mapping[LandmarkId, LandmarkId] | None = None,
        sighting_interval: float = 0.0,
    ) -> None:
        if not time_step > 0.0:
            raise ValueError("time_step must be positive")
        if duration is not None and not duration >= time_step:
            raise ValueError("duration must cover at least one step")
        relabelled = dict(corrections) if corrections is not None else {}
        if relabelled.keys() != set(relabelled.values()):
            raise ValueError("corrections must exchange labels among themselves")
        self._directory = directory
        self._robot = robot
        self._time_step = time_step
        self._tag_observations = tag_observations
        self._duration = duration
        self._command_delay = command_delay
        self._corrections = relabelled
        self._sighting_interval = sighting_interval
        self._sensor = PointSensor(
            "camera", RangeBearingModel(range_std=range_std, bearing_std=bearing_std)
        )

    @property
    def sensor(self) -> PointSensor[Planar, RangeBearing]:
        return self._sensor

    def load(self) -> Dataset[Planar, VelocityCommand]:
        odometry = self._in_order(self._robot_table("Odometry", 3))
        truth = self._robot_table("Groundtruth", 4)
        # Times are Unix seconds: measure from the start to keep their precision.
        origin = float(odometry[0, 0])
        executed = odometry[:, 0] - origin + self._command_delay
        commands = HeldSignal(executed, odometry[:, 1:])
        poses = TimedPoses[Planar](
            truth[:, 0] - origin,
            tuple(
                SE2[WorldFrame, BodyFrame](float(x), float(y), float(theta))
                for x, y, theta in truth[:, 1:]
            ),
        )

        start = max(float(executed[0]), float(truth[0, 0]) - origin)
        end = min(float(executed[-1]), float(truth[-1, 0]) - origin)
        if self._duration is not None:
            end = min(end, start + self._duration)
        count = math.floor((end - start) / self._time_step + 1e-6)
        if count < 1:
            raise ValueError(
                "odometry and ground truth overlap by less than one time step"
            )
        times = [start + k * self._time_step for k in range(count + 1)]

        sightings = self._sightings(origin + start, count)
        steps: list[SlamStep[Planar, VelocityCommand]] = []
        for k in range(count):
            linear, angular = commands.mean(times[k], times[k + 1])
            control = VelocityCommand(float(linear), float(angular), self._time_step)
            steps.append(SlamStep(control, tuple(sightings.get(k, ()))))

        trajectory = tuple(poses.at(time) for time in times)
        ground_truth = GroundTruth[Planar](trajectory, self._landmarks())
        return Dataset(trajectory[0], tuple(steps), ground_truth)

    def _sightings(
        self, start: float, count: int
    ) -> Mapping[int, Sequence[PointObservation[Planar, RangeBearing]]]:
        """Landmark sightings, one per landmark, keyed by the index of the step they
        belong to."""
        subjects = {
            int(barcode): int(subject)
            for subject, barcode in RecordFile(self._directory / "Barcodes.dat").table(
                2
            )
        }
        by_step: dict[int, dict[int, _Sighting]] = {}
        for time, barcode, distance, bearing in self._robot_table("Measurement", 4):
            subject = subjects.get(int(barcode))
            if subject is None or subject not in self.LANDMARK_SUBJECTS:
                continue
            elapsed = (float(time) - start) / self._time_step
            step = round(elapsed) - 1
            if 0 <= step < count:
                tag = LandmarkId(subject) if self._tag_observations else None
                measurement = RangeBearing(float(distance), float(bearing))
                sighting = _Sighting(
                    abs(elapsed - round(elapsed)),
                    PointObservation(self._sensor, measurement, tag),
                )
                seen = by_step.setdefault(step, {})
                if subject not in seen or sighting.delay < seen[subject].delay:
                    seen[subject] = sighting
        return self._spaced(by_step)

    def _spaced(
        self, by_step: Mapping[int, Mapping[int, _Sighting]]
    ) -> Mapping[int, Sequence[PointObservation[Planar, RangeBearing]]]:
        """Without the sightings that follow another of their landmark too soon."""
        gap = self._sighting_interval / self._time_step - 1e-6
        last: dict[int, int] = {}
        kept: dict[int, list[PointObservation[Planar, RangeBearing]]] = {}
        for step in sorted(by_step):
            for subject, sighting in by_step[step].items():
                if subject not in last or step - last[subject] >= gap:
                    last[subject] = step
                    kept.setdefault(step, []).append(sighting.observation)
        return kept

    def _landmarks(self) -> Mapping[LandmarkId, Point2[WorldFrame]]:
        table = RecordFile(self._directory / "Landmark_Groundtruth.dat").table(5)
        listed = {
            LandmarkId(int(subject)): Point2[WorldFrame](float(x), float(y))
            for subject, x, y, _, _ in table
        }
        return {self._corrections.get(key, key): p for key, p in listed.items()}

    @staticmethod
    def _in_order(table: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Without a first record that is stamped later than the second, as in every
        odometry file of the ninth recording. Disorder further on stays an error."""
        late = len(table) > 1 and table[0, 0] > table[1, 0]
        return table[1:] if late else table

    def _robot_table(self, kind: str, columns: int) -> npt.NDArray[np.float64]:
        path = self._directory / f"Robot{self._robot}_{kind}.dat"
        table = RecordFile(path).table(columns)
        if len(table) == 0:
            raise ValueError(f"{path}: no records")
        return table
