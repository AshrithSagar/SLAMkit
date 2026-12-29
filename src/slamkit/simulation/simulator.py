"""
Simulator
=========
Generates datasets with ground truth from a world, a motion model and sensors.
"""
# src/slamkit/simulation/simulator.py

from collections.abc import Sequence

import numpy as np

from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.pose import Pose
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.pipeline.dataset import Dataset, GroundTruth, SlamStep
from slamkit.sensing.observation import Observation
from slamkit.sensing.sensor import Sensor
from slamkit.simulation.world import LandmarkWorld

__all__ = [
    "Simulator",
]


class Simulator[S: Space, C: Control]:
    """Moves a true robot by *sampling* the motion model (so the estimator's model
    is exactly right in expectation), and records each sensor's noisy readings.

    With ``tag_observations`` the true landmark ids are attached, enabling
    known-correspondence association; without it the estimator must associate.
    """

    def __init__(
        self,
        world: LandmarkWorld[S],
        motion_model: MotionModel[S, C],
        sensors: Sequence[Sensor[S]],
        rng: np.random.Generator,
        tag_observations: bool = True,
        initial_pose: Pose[S, WorldFrame, BodyFrame] | None = None,
    ) -> None:
        if not sensors:
            raise ValueError("at least one sensor is required")
        self._world = world
        self._motion_model = motion_model
        self._sensors = tuple(sensors)
        self._rng = rng
        self._tag_observations = tag_observations
        self._initial_pose: Pose[S, WorldFrame, BodyFrame] = (
            initial_pose
            if initial_pose is not None
            else motion_model.geometry.identity()
        )

    def run(self, controls: Sequence[C]) -> Dataset[S, C]:
        pose = self._initial_pose
        trajectory = [pose]
        steps: list[SlamStep[S, C]] = []
        for control in controls:
            pose = self._motion_model.sample(pose, control, self._rng)
            trajectory.append(pose)
            steps.append(SlamStep(control, self._observe(pose)))
        truth = GroundTruth(tuple(trajectory), self._world.landmarks)
        return Dataset(self._initial_pose, tuple(steps), truth)

    def _observe(
        self, pose: Pose[S, WorldFrame, BodyFrame]
    ) -> tuple[Observation[S], ...]:
        observations: list[Observation[S]] = []
        for sensor in self._sensors:
            for landmark_id, landmark in self._world:
                tag = landmark_id if self._tag_observations else None
                observation = sensor.observe(pose, landmark, tag, self._rng)
                if observation is not None:
                    observations.append(observation)
        order = self._rng.permutation(
            len(observations)
        )  # sensors don't report in id order
        return tuple(observations[int(i)] for i in order)
