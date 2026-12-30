"""
Benchmark on UTIAS MRCLAM
=========================
Runs the estimators over whole recordings of all five robots, with several
settings::

    uv run --extra sparse python examples/benchmark_mrclam.py \\
        data/mrclam/MRCLAM_Dataset[1-3] \\
        --calibrate data/mrclam/MRCLAM_Dataset6 data/mrclam/MRCLAM_Dataset7

The slip of each robot is fitted on its own drives in the recordings given to
``--calibrate``. Do not benchmark on those: the noise was chosen there too. With
``--across-robots`` it is fitted on the other four robots instead, which suits a
recording that is unlike the rest.

Landmark identities are known unless ``--association`` says otherwise.
"""
# examples/benchmark_mrclam.py

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
from run_mrclam import RunMrclam
from typingkit.core import RuntimeOptions

from slamkit.association import DataAssociator
from slamkit.core import BodyFrame, Planar, WorldFrame
from slamkit.datasets import MrclamLoader
from slamkit.estimation import (
    Confirmation,
    EkfSlam,
    GraphSlam,
    KeepEverything,
    MahalanobisMerging,
    ManagerSequence,
    MapManager,
    SlamEstimator,
    UkfSlam,
)
from slamkit.estimation.gaussian import (
    ErrorPersistence,
    IndependentErrors,
    LastingErrors,
)
from slamkit.estimation.graph import LevenbergMarquardt
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.evaluation import BestFit, EvaluationReport, Evaluator
from slamkit.geometry import Pose
from slamkit.motion import UnicycleMotionModel, VelocityCommand
from slamkit.pipeline import Dataset, SlamRunner
from slamkit.probability import CauchyLoss, HuberLoss, RobustLoss, SquaredLoss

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
    motion_model: UnicycleMotionModel = field(default_factory=UnicycleMotionModel)
    command_delay: float = 0.0
    range_std: float = 0.15
    bearing_std: float = 0.05
    sighting_interval: float = 0.0
    errors: ErrorPersistence = field(default_factory=IndependentErrors)
    """Only EKF and UKF use it."""

    @classmethod
    def calibrated(cls, slip: Slip, delay: float) -> Self:
        """Noise as large as the errors of single steps and single sightings."""
        model = UnicycleMotionModel(
            0.4, 0.4, linear_scale=slip.linear, angular_scale=slip.angular
        )
        return cls("calibrated", model, delay, bearing_std=0.02)

    @classmethod
    def cautious(cls, slip: Slip, delay: float) -> Self:
        """Allows for errors that last: few sightings, each with more noise, and a
        robot that also turns a little when it is told to drive straight."""
        model = UnicycleMotionModel(
            0.4, 0.4, 0.02, linear_scale=slip.linear, angular_scale=slip.angular
        )
        return cls("cautious", model, delay, 0.25, 0.05, 5.0)

    @classmethod
    def lasting(cls, slip: Slip, delay: float) -> Self:
        """As ``cautious``, but with every sighting, and an estimate of the error that
        they share. It fades over five seconds, or 50 steps."""
        errors = LastingErrors(share=0.9, duration=50.0)
        return replace(
            cls.cautious(slip, delay),
            name="lasting",
            sighting_interval=0.0,
            errors=errors,
        )


@dataclass(frozen=True, slots=True)
class Score:
    where_it_is: EvaluationReport
    aligned: EvaluationReport
    nees: tuple[float, ...]
    """Of the pose, every ten seconds."""


@dataclass(frozen=True, slots=True)
class Trial:
    path: Path
    robot: int
    estimator: str
    settings: Settings
    association: str = "known"
    loss: str = "squared"
    duration: float | None = None
    solve_every: int = 1000
    """Steps between two solutions of the graph, if landmarks are known."""

    LOSSES: ClassVar[dict[str, RobustLoss]] = {
        "squared": SquaredLoss(),
        "huber": HuberLoss(),
        "cauchy": CauchyLoss(),
    }

    def load(self) -> Dataset[Planar, VelocityCommand]:
        first = self.path.name == "MRCLAM_Dataset1"
        return MrclamLoader(
            self.path,
            robot=self.robot,
            range_std=self.settings.range_std,
            bearing_std=self.settings.bearing_std,
            command_delay=self.settings.command_delay,
            corrections=MrclamLoader.DATASET_1_CORRECTIONS if first else None,
            sighting_interval=self.settings.sighting_interval,
            tag_observations=self.association == "known",
            duration=self.duration,
        ).load()

    def run(self) -> Score:
        dataset = self.load()
        truth = dataset.ground_truth
        assert truth is not None
        model, start = self.settings.motion_model, dataset.initial_pose
        associator = RunMrclam.ASSOCIATORS[self.association]()
        loss = self.LOSSES[self.loss]
        if self.estimator == "graph":
            # With known landmarks nothing depends on the estimate in between. But
            # after some 100 s of dead reckoning the start is no longer good enough
            # to optimise from, and much sooner if the robot slips a lot.
            graph = GraphSlam(
                model,
                associator,
                LevenbergMarquardt(solver=SparseSolver()),
                initial_pose=start,
                optimize_every=self.solve_every if self.association == "known" else 50,
                interim_optimizer=(
                    None
                    if self.association == "known"
                    else LevenbergMarquardt(max_iterations=1, solver=SparseSolver())
                ),
                map_manager=self._map_manager(),
                loss=loss,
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
            estimator = self._filter(model, associator, start, loss)
            result = SlamRunner(estimator, runtime_checks=False).run(dataset)
        nees = [
            Evaluator.pose_nees(estimate.pose, estimate.pose_covariance, true)
            for estimate, true in zip(
                result.estimates[99::100], truth.trajectory[100::100], strict=True
            )
            if estimate.pose_covariance is not None
        ]
        radius = None if self.association == "known" else 1.0
        return Score(
            Evaluator(radius).evaluate(result, truth),
            Evaluator(radius, BestFit()).evaluate(result, truth),
            tuple(nees),
        )

    def _filter(
        self,
        model: UnicycleMotionModel,
        associator: DataAssociator,
        start: Pose[Planar, WorldFrame, BodyFrame],
        loss: RobustLoss,
    ) -> SlamEstimator[Planar, VelocityCommand]:
        match self.estimator:
            case "ekf":
                return EkfSlam(
                    model,
                    associator,
                    initial_pose=start,
                    map_manager=self._map_manager(),
                    loss=loss,
                    errors=self.settings.errors,
                )
            case "ukf":
                return UkfSlam(
                    model,
                    associator,
                    initial_pose=start,
                    map_manager=self._map_manager(),
                    loss=loss,
                    errors=self.settings.errors,
                )
            case other:
                return RunMrclam.ESTIMATORS[other](model, associator, start)

    def _map_manager(self) -> MapManager:
        if self.association == "known":
            return KeepEverything()
        return ManagerSequence(MahalanobisMerging(0.99), Confirmation(3))


class BenchmarkMrclam:
    SETTINGS: ClassVar[dict[str, Callable[[Slip, float], Settings]]] = {
        "default": lambda _slip, _delay: Settings("default"),
        "calibrated": Settings.calibrated,
        "cautious": Settings.cautious,
        "lasting": Settings.lasting,
    }

    def __init__(self) -> None:
        parser = argparse.ArgumentParser(
            description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
        )
        parser.add_argument("paths", type=Path, nargs="+", help="recordings to run")
        fitted_on = parser.add_mutually_exclusive_group(required=True)
        fitted_on.add_argument(
            "--calibrate", type=Path, nargs="+", default=[], help="other recordings"
        )
        fitted_on.add_argument("--across-robots", action="store_true")
        parser.add_argument("--command-delay", type=float, default=0.2)
        parser.add_argument(
            "--association", choices=RunMrclam.ASSOCIATORS, default="known"
        )
        parser.add_argument("--loss", choices=Trial.LOSSES, default="squared")
        parser.add_argument(
            "--estimators", nargs="+", choices=RunMrclam.ESTIMATORS, default=["ekf"]
        )
        parser.add_argument(
            "--settings", nargs="+", choices=self.SETTINGS, default=list(self.SETTINGS)
        )
        parser.add_argument("--duration", type=float, help="seconds; default: all")
        parser.add_argument("--solve-every", type=int, default=1000, help="steps")
        parser.add_argument("--workers", type=int, default=2)
        self._arguments = parser.parse_args()
        if shared := {*self._arguments.paths} & {*self._arguments.calibrate}:
            parser.error(f"in both sets: {', '.join(map(str, shared))}")

    def run(self) -> None:
        arguments = self._arguments
        slips = {robot: self._slip(robot) for robot in ROBOTS}
        for robot, slip in slips.items():
            print(f"robot {robot}: {slip.linear:.3f} of v, {slip.angular:.3f} of ω")
        trials = [
            Trial(
                path,
                robot,
                estimator,
                self.SETTINGS[name](slips[robot], arguments.command_delay),
                arguments.association,
                arguments.loss,
                arguments.duration,
                arguments.solve_every,
            )
            for estimator in arguments.estimators
            for name in arguments.settings
            for path in arguments.paths
            for robot in ROBOTS
        ]
        print(
            "estimator settings   recording       robot |   ATE  aligned |   map  "
            "aligned | NEES mean  median | landmarks right"
        )
        with ProcessPoolExecutor(arguments.workers) as pool:
            for trial, score in zip(trials, pool.map(Trial.run, trials), strict=True):
                raw, aligned = score.where_it_is, score.aligned
                nees = score.nees if score.nees else (float("nan"),)
                print(
                    f"{trial.estimator:<9} {trial.settings.name:<10} "
                    f"{trial.path.name:<15} {trial.robot:>5} | "
                    f"{raw.position_rmse:5.3f}    {aligned.position_rmse:5.3f} | "
                    f"{raw.landmark_rmse:5.3f}    {aligned.landmark_rmse:5.3f} | "
                    f"{np.mean(nees):9.1f} {np.median(nees):7.1f} | "
                    f"{aligned.landmarks_matched:>2} of {aligned.landmarks_estimated}",
                    flush=True,
                )

    def _slip(self, robot: int) -> Slip:
        arguments = self._arguments
        delayed = Settings("delayed", command_delay=arguments.command_delay)
        paths = arguments.paths if arguments.across_robots else arguments.calibrate
        robots = [r for r in ROBOTS if (r != robot) == arguments.across_robots]
        return Slip.fit(
            [
                Trial(path, other, "ekf", delayed).load()
                for path in paths
                for other in robots
            ]
        )


if __name__ == "__main__":
    BenchmarkMrclam().run()
