"""
Benchmark on UTIAS MRCLAM
=========================
Runs the estimators over whole recordings of all five robots, with the default
settings and with calibrated ones::

    uv run --extra sparse python examples/benchmark_mrclam.py PATH --dataset-1

The odometry of each robot is calibrated on the ground truth of the *other* four,
so no robot is scored with numbers that its own ground truth went into. The delay
of the commands and the camera's noise are the same for all, and were read off the
ground truth of all five.

Landmark identities are known.
"""
# examples/benchmark_mrclam.py

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
from run_mrclam import RunMrclam
from typingkit.core import RuntimeOptions

from slamkit.association import KnownCorrespondence
from slamkit.core import Planar
from slamkit.datasets import MrclamLoader
from slamkit.estimation import GraphSlam
from slamkit.estimation.graph import LevenbergMarquardt
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.evaluation import BestFit, EvaluationReport, Evaluator
from slamkit.motion import UnicycleMotionModel, VelocityCommand
from slamkit.pipeline import Dataset, SlamRunner

ROBOTS = range(1, 6)


@dataclass(frozen=True, slots=True)
class Slip:
    """How much of a command a robot carries out."""

    linear: float
    angular: float

    WINDOW: ClassVar[int] = 10
    """Steps to compare over: long enough for the motion to stand out from the
    rounding of the logs, short enough to be an arc."""

    @classmethod
    def fit(cls, datasets: Sequence[Dataset[Planar, VelocityCommand]]) -> Self:
        """Least squares of the true motion on the commanded one."""
        rows = np.concatenate([cls._motions(dataset) for dataset in datasets])
        commanded, true = rows[:, :2], rows[:, 2:]
        linear, angular = np.sum(commanded * true, axis=0) / np.sum(
            commanded**2, axis=0
        )
        return cls(float(linear), float(angular))

    @classmethod
    def _motions(
        cls, dataset: Dataset[Planar, VelocityCommand]
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        assert dataset.ground_truth is not None
        trajectory = dataset.ground_truth.trajectory
        rows: list[tuple[float, float, float, float]] = []
        for start in range(0, len(dataset) - cls.WINDOW, cls.WINDOW):
            end = start + cls.WINDOW
            controls = [step.control for step in dataset.steps[start:end]]
            along, _, turned = trajectory[start].between(trajectory[end]).log()
            rows.append(
                (
                    sum(control.linear * control.dt for control in controls),
                    sum(control.angular * control.dt for control in controls),
                    float(along),
                    float(turned),
                )
            )
        return np.array(rows)


@dataclass(frozen=True, slots=True)
class Settings:
    name: str
    command_delay: float
    bearing_std: float
    motion_model: UnicycleMotionModel

    @classmethod
    def default(cls) -> Self:
        return cls("default", 0.0, 0.05, UnicycleMotionModel())

    @classmethod
    def calibrated(cls, slip: Slip, delay: float) -> Self:
        """The motion noise is what is left over after ``Slip.fit``: 0.01 m and
        0.03 rad in a second, at typical speeds."""
        model = UnicycleMotionModel(
            0.4, 0.4, linear_scale=slip.linear, angular_scale=slip.angular
        )
        return cls("calibrated", delay, 0.02, model)


@dataclass(frozen=True, slots=True)
class Trial:
    path: Path
    dataset_1: bool
    robot: int
    estimator: str
    settings: Settings

    def load(self) -> Dataset[Planar, VelocityCommand]:
        return MrclamLoader(
            self.path,
            robot=self.robot,
            bearing_std=self.settings.bearing_std,
            command_delay=self.settings.command_delay,
            corrections=(
                MrclamLoader.DATASET_1_CORRECTIONS if self.dataset_1 else None
            ),
        ).load()

    def run(self) -> tuple[EvaluationReport, EvaluationReport]:
        """Scored where it is, and aligned."""
        dataset = self.load()
        truth = dataset.ground_truth
        assert truth is not None
        model, start = self.settings.motion_model, dataset.initial_pose
        if self.estimator == "graph":
            # With known landmarks nothing depends on the estimate in between. But
            # after 100 s of dead reckoning the start is still good enough to
            # optimise from, and after the whole recording it is not.
            graph = GraphSlam(
                model,
                KnownCorrespondence(),
                LevenbergMarquardt(solver=SparseSolver()),
                initial_pose=start,
                optimize_every=1000,
            )
            result = SlamRunner(graph, runtime_checks=False).run(dataset)
            with RuntimeOptions.scoped(validate=False):
                graph.optimize()
            result = replace(
                result,
                estimates=(*result.estimates[:-1], graph.estimate()),
                trajectory=tuple(graph.trajectory()),
            )
        else:
            estimator = RunMrclam.ESTIMATORS[self.estimator](
                model, KnownCorrespondence(), start
            )
            result = SlamRunner(estimator, runtime_checks=False).run(dataset)
        return (
            Evaluator().evaluate(result, truth),
            Evaluator(alignment=BestFit()).evaluate(result, truth),
        )


class BenchmarkMrclam:
    def __init__(self) -> None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("path", type=Path, help="directory of the .dat files")
        parser.add_argument("--dataset-1", action="store_true")
        parser.add_argument("--command-delay", type=float, default=0.2)
        parser.add_argument(
            "--estimators", nargs="+", choices=RunMrclam.ESTIMATORS, default=["ekf"]
        )
        parser.add_argument("--workers", type=int, default=2)
        self._arguments = parser.parse_args()

    def run(self) -> None:
        arguments = self._arguments
        slips = self._slips()
        for robot, slip in slips.items():
            print(f"robot {robot}: {slip.linear:.3f} of v, {slip.angular:.3f} of ω")
        trials = [
            Trial(arguments.path, arguments.dataset_1, robot, estimator, settings)
            for estimator in arguments.estimators
            for calibrated in (False, True)
            for robot in ROBOTS
            for settings in [
                Settings.calibrated(slips[robot], arguments.command_delay)
                if calibrated
                else Settings.default()
            ]
        ]
        print("estimator settings   robot |   ATE  aligned |   map  aligned |   NEES")
        with ProcessPoolExecutor(arguments.workers) as pool:
            for trial, (raw, aligned) in zip(
                trials, pool.map(Trial.run, trials), strict=True
            ):
                print(
                    f"{trial.estimator:<9} {trial.settings.name:<10} {trial.robot:>5} | "
                    f"{raw.position_rmse:5.3f}    {aligned.position_rmse:5.3f} | "
                    f"{raw.landmark_rmse:5.3f}    {aligned.landmark_rmse:5.3f} | "
                    f"{raw.pose_nees:6.1f}",
                    flush=True,
                )

    def _slips(self) -> Mapping[int, Slip]:
        """For each robot, fitted on the others."""
        arguments = self._arguments
        settings = replace(Settings.default(), command_delay=arguments.command_delay)
        datasets = {
            robot: Trial(
                arguments.path, arguments.dataset_1, robot, "ekf", settings
            ).load()
            for robot in ROBOTS
        }
        return {
            robot: Slip.fit(
                [data for other, data in datasets.items() if other != robot]
            )
            for robot in ROBOTS
        }


if __name__ == "__main__":
    BenchmarkMrclam().run()
