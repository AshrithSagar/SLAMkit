"""
Setting
=======
What every picture of a run has in common: the true path and landmarks, dead
reckoning, and the direction to look from.
"""
# src/slamkit/visualization/figures/setting.py

from dataclasses import dataclass

from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.pose import Pose
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.pipeline.dataset import Dataset, GroundTruth
from slamkit.visualization.belief import Belief
from slamkit.visualization.elements import Link, Links, Markers, Path, SceneElement
from slamkit.visualization.recording import DeadReckoning
from slamkit.visualization.role import Role
from slamkit.visualization.view import View

__all__ = [
    "Setting",
]


@dataclass(frozen=True, slots=True)
class Setting[S: Space]:
    truth: GroundTruth[S]
    odometry: tuple[Pose[S, WorldFrame, BodyFrame], ...]
    """Dead reckoning: the initial pose, then one pose per step."""
    view: View[S]
    confidence: float = 0.95
    """The share of probability every drawn region holds."""

    @staticmethod
    def of[T: Space, C: Control](
        dataset: Dataset[T, C],
        motion_model: MotionModel[T, C],
        view: View[T],
        confidence: float = 0.95,
    ) -> Setting[T]:
        if dataset.ground_truth is None:
            raise ValueError("these figures compare with ground truth, which is absent")
        odometry = DeadReckoning(motion_model).trajectory(dataset)
        return Setting(dataset.ground_truth, odometry, view, confidence)

    def world(self) -> tuple[SceneElement[S], ...]:
        """The truth, as a backdrop."""
        landmarks = self.truth.landmarks
        return (
            Path[S].through(Role.TRUTH, self.truth.trajectory),
            Markers(
                Role.TRUE_LANDMARK,
                tuple(landmarks.values()),
                tuple(f"true landmark {lid}" for lid in landmarks),
            ),
        )

    def drift(self, until: int | None = None) -> Path[S]:
        """Dead reckoning up to a step, or all of it."""
        end = None if until is None else until + 1
        return Path[S].through(Role.ODOMETRY, self.odometry[:end])

    def map_errors(self, belief: Belief[S]) -> Links[S]:
        """From each mapped landmark to the true one with the same id."""
        true = self.truth.landmarks
        return Links(
            Role.ASSOCIATION,
            tuple(
                Link(point, true[lid])
                for lid, point in belief.landmarks.items()
                if lid in true
            ),
        )
