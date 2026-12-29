"""
Comparison
==========
Runs every estimator of a suite once through each of its scenarios and prints how
they did against ground truth. Shared by the 2D and the 3D example.
"""
# examples/comparison.py

from slamkit.core import Space
from slamkit.evaluation import BenchmarkSuite
from slamkit.motion import Control
from slamkit.pipeline import Dataset

__all__ = [
    "Comparison",
]


class Comparison[S: Space, C: Control]:
    """One seed of a suite, line by line."""

    def __init__(self, suite: BenchmarkSuite[S, C], seed: int) -> None:
        self._suite = suite
        self._seed = seed

    def run(self) -> None:
        for scenario in self._suite.scenarios():
            dataset = self._suite.record(scenario, self._seed)
            truth = dataset.ground_truth
            assert truth is not None
            print(
                f"\n── {scenario.title} ── "
                + f"({len(dataset)} steps, {len(truth.landmarks)} landmarks)"
            )
            print(
                f"{'odometry':<13} {'':>7} | final drift {self._drift(dataset):6.3f} m"
            )
            for experiment in self._suite.experiments():
                trial = self._suite.attempt(scenario, experiment, dataset, self._seed)
                print(
                    f"{trial.experiment:<13} {trial.seconds:6.2f}s | {trial.report}",
                    flush=True,
                )

    def _drift(self, dataset: Dataset[S, C]) -> float:
        """How far off dead reckoning ends up."""
        truth = dataset.ground_truth
        assert truth is not None
        pose = dataset.initial_pose
        for step in dataset:
            pose = self._suite.motion_model.predict(pose, step.control)
        return pose.position.distance_to(truth.trajectory[-1].position)
