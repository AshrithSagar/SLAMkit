"""
Signals
=======
Recordings are sampled at whatever times each device chose. These two classes
resample them onto the fixed step an estimator runs at.
"""
# src/slamkit/datasets/signals.py

import numpy as np
import numpy.typing as npt

from slamkit.core.arrays import Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.pose import Pose

__all__ = [
    "HeldSignal",
    "TimedPoses",
]


class HeldSignal:
    """A vector signal that keeps each sample's value until the next one, as a
    logged velocity command does."""

    def __init__(
        self, times: npt.NDArray[np.float64], values: npt.NDArray[np.float64]
    ) -> None:
        if len(times) == 0 or len(times) != len(values):
            raise ValueError("a signal needs one time per value, and at least one")
        if np.any(np.diff(times) < 0.0):
            raise ValueError("sample times must not decrease")
        self._times = times
        steps = values[:-1] * np.diff(times)[:, None]
        self._integral = np.concatenate(
            (np.zeros((1, values.shape[1])), np.cumsum(steps, axis=0))
        )

    def mean(self, start: float, end: float) -> Vector:
        """The time average over ``[start, end]``, which must be inside the samples.

        Averaging, unlike picking one sample, keeps the total turn and the total
        distance travelled whatever the step.
        """
        first, last = float(self._times[0]), float(self._times[-1])
        if not first - 1e-6 <= start < end <= last + 1e-6:
            raise ValueError(f"[{start}, {end}] is not inside [{first}, {last}]")
        width = end - start
        means = [
            (self._integral_at(end, axis) - self._integral_at(start, axis)) / width
            for axis in range(self._integral.shape[1])
        ]
        return Vector(means)

    def _integral_at(self, time: float, axis: int) -> float:
        """The integral from the first sample: piecewise linear, as values are held."""
        return float(np.interp(time, self._times, self._integral[:, axis]))


class TimedPoses[S: Space]:
    """Poses at known times, interpolated on the manifold in between."""

    def __init__(
        self,
        times: npt.NDArray[np.float64],
        poses: tuple[Pose[S, WorldFrame, BodyFrame], ...],
    ) -> None:
        if len(times) == 0 or len(times) != len(poses):
            raise ValueError("a trajectory needs one time per pose, and at least one")
        if np.any(np.diff(times) < 0.0):
            raise ValueError("pose times must not decrease")
        self._times = times
        self._poses = poses

    def at(self, time: float) -> Pose[S, WorldFrame, BodyFrame]:
        """``a ⊕ α (b ⊖ a)``: the constant-velocity motion between the samples
        around ``time``, so headings cross ``±π`` the short way."""
        first, last = float(self._times[0]), float(self._times[-1])
        if not first - 1e-6 <= time <= last + 1e-6:
            raise ValueError(f"time {time} is not inside [{first}, {last}]")
        after = int(np.searchsorted(self._times, time, side="right"))
        if after == 0:
            return self._poses[0]
        if after == len(self._poses):
            return self._poses[-1]
        start, end = self._poses[after - 1], self._poses[after]
        t0, t1 = float(self._times[after - 1]), float(self._times[after])
        fraction = (time - t0) / (t1 - t0)
        return start.oplus(Vector(fraction * end.ominus(start)))
