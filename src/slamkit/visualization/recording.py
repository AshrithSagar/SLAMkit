"""
Recordings
==========
A run with its beliefs kept, so that any moment of it can be drawn afterwards.
"""
# src/slamkit/visualization/recording.py

from collections.abc import Iterator
from dataclasses import dataclass

from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import SlamEstimate
from slamkit.geometry.pose import Pose
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.pipeline.dataset import Dataset, SlamStep
from slamkit.pipeline.runner import RunObserver, RunResult, SlamRunner
from slamkit.sensing.observation import Observation
from slamkit.visualization.belief import Belief, BeliefSource
from slamkit.visualization.elements import Link, Links, Path
from slamkit.visualization.role import Role

__all__ = [
    "BeliefRecorder",
    "DeadReckoning",
    "Moment",
    "Recording",
]


@dataclass(frozen=True, slots=True)
class Moment[S: Space]:
    """What was believed after a step, and what was seen in it."""

    step: int
    """``0`` is before the first step."""
    belief: Belief[S]
    observations: tuple[Observation[S], ...] = ()

    def rays(self) -> Links[S]:
        """From the robot to where each reading alone puts its landmark. A reading
        that fixes no position, such as a bearing, is left out."""
        pose = self.belief.pose
        implied = [reading.initialize_landmark(pose) for reading in self.observations]
        return Links(
            Role.OBSERVATION,
            tuple(Link(pose.position, i.position) for i in implied if i is not None),
        )


@dataclass(frozen=True, slots=True)
class Recording[S: Space]:
    """Every recorded moment of a run, and its result."""

    moments: tuple[Moment[S], ...]
    result: RunResult[S]

    @property
    def final(self) -> Moment[S]:
        return self.moments[-1]

    def __iter__(self) -> Iterator[Moment[S]]:
        return iter(self.moments)

    def __len__(self) -> int:
        return len(self.moments)

    def at(self, step: int) -> Moment[S]:
        """The last moment recorded up to and including ``step``."""
        earlier = [moment for moment in self.moments if moment.step <= step]
        if not earlier:
            raise ValueError(f"nothing was recorded up to step {step}")
        return earlier[-1]

    def path_until(self, step: int) -> Path[S]:
        """The poses as they were estimated at the time, without hindsight."""
        poses = [m.belief.pose for m in self.moments if m.step <= step]
        return Path[S].through(Role.ESTIMATE, poses)

    def smoothed_path(self) -> Path[S]:
        """The run's final trajectory: with hindsight, if the estimator has any."""
        return Path[S].through(Role.ESTIMATE, self.result.trajectory)


class BeliefRecorder[S: Space, C: Control](RunObserver[S, C]):
    """Takes a snapshot of the belief as a run goes along.

    ``every`` thins the recording out. ``record`` keeps the first and the last moment
    in any case.
    """

    def __init__(self, source: BeliefSource[S, C], every: int = 1) -> None:
        if every < 1:
            raise ValueError("every must be at least 1")
        self._source = source
        self._every = every
        self._step = 0
        self._moments: list[Moment[S]] = []
        self._observations: tuple[Observation[S], ...] = ()

    @property
    def moments(self) -> tuple[Moment[S], ...]:
        return tuple(self._moments)

    def on_start(self, estimate: SlamEstimate[S]) -> None:
        self._step = 0
        self._moments = [Moment(0, self._source.snapshot())]

    def on_step(self, step: SlamStep[S, C], estimate: SlamEstimate[S]) -> None:
        self._step += 1
        self._observations = step.observations
        if self._step % self._every == 0:
            self._keep()

    def _keep(self) -> None:
        self._moments.append(
            Moment(self._step, self._source.snapshot(), self._observations)
        )

    @classmethod
    def record(
        cls,
        source: BeliefSource[S, C],
        dataset: Dataset[S, C],
        every: int = 1,
        runtime_checks: bool = False,
    ) -> Recording[S]:
        """Run the source's estimator through ``dataset`` and keep its beliefs."""
        recorder = cls(source, every)
        runner = SlamRunner(source.estimator, runtime_checks, [recorder])
        result = runner.run(dataset)
        if recorder.moments[-1].step != len(dataset):
            recorder._keep()
        return Recording(recorder.moments, result)


class DeadReckoning[S: Space, C: Control]:
    """Where the robot would think it is if it never looked around."""

    def __init__(self, motion_model: MotionModel[S, C]) -> None:
        self._motion_model = motion_model

    def trajectory(
        self, dataset: Dataset[S, C]
    ) -> tuple[Pose[S, WorldFrame, BodyFrame], ...]:
        """The initial pose, then one pose per step."""
        poses = [dataset.initial_pose]
        for step in dataset:
            poses.append(self._motion_model.predict(poses[-1], step.control))
        return tuple(poses)
