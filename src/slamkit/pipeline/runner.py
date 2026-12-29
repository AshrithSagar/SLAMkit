"""
Runner
======
Drives any estimator through any dataset and records what it produced.
"""
# src/slamkit/pipeline/runner.py

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass

from typingkit.core import RuntimeOptions

from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import (
    SlamEstimate,
    SlamEstimator,
    SmoothingSlamEstimator,
)
from slamkit.geometry.pose import Pose
from slamkit.motion.controls import Control
from slamkit.pipeline.dataset import Dataset, SlamStep

__all__ = [
    "RunObserver",
    "RunResult",
    "SlamRunner",
]


@dataclass(frozen=True, slots=True)
class RunResult[S: Space]:
    estimates: tuple[SlamEstimate[S], ...]
    """The estimate after each step (online / filtered)."""
    trajectory: tuple[Pose[S, WorldFrame, BodyFrame], ...]
    """Initial pose plus one pose per step: the smoothed trajectory for smoothing
    estimators, otherwise the sequence of filtered poses."""
    elapsed_seconds: float

    @property
    def final(self) -> SlamEstimate[S]:
        return self.estimates[-1]


class RunObserver[S: Space, C: Control](ABC):
    """Watches a run from outside: to record beliefs, show progress, stop to plot.

    The estimator does not know it is being watched, and the time an observer
    takes is not counted as the estimator's.
    """

    def on_start(self, estimate: SlamEstimate[S]) -> None:
        """Called once, with the estimate before the first step."""

    @abstractmethod
    def on_step(self, step: SlamStep[S, C], estimate: SlamEstimate[S]) -> None:
        """Called after each step, with what went in and what came out."""


class SlamRunner[S: Space, C: Control]:
    """Feeds a dataset step by step into an estimator.

    ``runtime_checks=False`` switches off typingkit's runtime shape/dtype
    validation for the duration of the run (static typing is unaffected).
    Validation is what catches a mis-shaped Jacobian the moment it is built,
    so leave it on while developing a new model; turn it off for speed once
    the model is trusted -- it dominates the cost of particle filters.

    ``observers`` are told about every step as it happens.
    """

    def __init__(
        self,
        estimator: SlamEstimator[S, C],
        runtime_checks: bool = True,
        observers: Sequence[RunObserver[S, C]] = (),
    ) -> None:
        self._estimator = estimator
        self._runtime_checks = runtime_checks
        self._observers = tuple(observers)

    @property
    def estimator(self) -> SlamEstimator[S, C]:
        return self._estimator

    def run(self, dataset: Dataset[S, C]) -> RunResult[S]:
        with (
            nullcontext()
            if self._runtime_checks
            else RuntimeOptions.scoped(validate=False)
        ):
            return self._run(dataset)

    def _run(self, dataset: Dataset[S, C]) -> RunResult[S]:
        initial = self._estimator.estimate()
        for observer in self._observers:
            observer.on_start(initial)
        estimates: list[SlamEstimate[S]] = []
        elapsed = 0.0
        for step in dataset:
            start = time.perf_counter()
            estimate = self._estimator.step(step.control, step.observations)
            elapsed += time.perf_counter() - start
            estimates.append(estimate)
            for observer in self._observers:
                observer.on_step(step, estimate)
        if isinstance(self._estimator, SmoothingSlamEstimator):
            trajectory = tuple(self._estimator.trajectory())
        else:
            trajectory = (initial.pose, *(estimate.pose for estimate in estimates))
        return RunResult(tuple(estimates) or (initial,), trajectory, elapsed)
