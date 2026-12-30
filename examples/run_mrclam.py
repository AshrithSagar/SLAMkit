"""
Run an estimator on UTIAS MRCLAM
================================
Loads one robot of one recording and compares the estimate with the motion
capture ground truth::

    uv run --extra sparse python examples/run_mrclam.py PATH [--estimator graph]

``PATH`` is a directory with ``Barcodes.dat``, ``Landmark_Groundtruth.dat`` and
the robot's three files.
"""
# examples/run_mrclam.py

import argparse
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import numpy as np

from slamkit.association import (
    DataAssociator,
    JointCompatibility,
    KnownCorrespondence,
    NearestNeighbor,
)
from slamkit.core import BodyFrame, Planar, WorldFrame
from slamkit.datasets import MrclamLoader
from slamkit.estimation import EkfSlam, FastSlam, GraphSlam, SlamEstimator, UkfSlam
from slamkit.estimation.graph import LevenbergMarquardt
from slamkit.estimation.graph.sparse import SparseSolver
from slamkit.estimation.particle import ObservationProposal
from slamkit.evaluation import BestFit, Evaluator, SharedStart
from slamkit.geometry import Pose
from slamkit.motion import UnicycleMotionModel, VelocityCommand
from slamkit.pipeline import SlamRunner

type Estimator = SlamEstimator[Planar, VelocityCommand]
type Factory = Callable[
    [UnicycleMotionModel, DataAssociator, Pose[Planar, WorldFrame, BodyFrame]],
    Estimator,
]


class RunMrclam:
    ASSOCIATORS: ClassVar[dict[str, type[DataAssociator]]] = {
        "known": KnownCorrespondence,
        "nn": NearestNeighbor,
        "jcbb": JointCompatibility,
    }
    ESTIMATORS: ClassVar[dict[str, Factory]] = {
        "ekf": lambda m, a, x: EkfSlam(m, a, initial_pose=x),
        "ukf": lambda m, a, x: UkfSlam(m, a, initial_pose=x),
        "fastslam": lambda m, a, x: FastSlam(
            m,
            a,
            np.random.default_rng(0),
            num_particles=20,
            initial_pose=x,
            proposal=ObservationProposal(),
        ),
        "graph": lambda m, a, x: GraphSlam(
            m,
            a,
            LevenbergMarquardt(solver=SparseSolver()),
            initial_pose=x,
            optimize_every=50,
        ),
    }

    def __init__(self) -> None:
        parser = argparse.ArgumentParser(
            description="Run SLAM on one robot of a UTIAS MRCLAM recording."
        )
        parser.add_argument("path", type=Path, help="directory of the .dat files")
        parser.add_argument("--robot", type=int, default=1, choices=range(1, 6))
        parser.add_argument("--estimator", choices=self.ESTIMATORS, default="ekf")
        parser.add_argument("--association", choices=self.ASSOCIATORS, default="known")
        parser.add_argument("--time-step", type=float, default=0.1, help="seconds")
        parser.add_argument(
            "--duration",
            type=float,
            default=120.0,
            help="seconds to run; 0 for the whole recording",
        )
        parser.add_argument("--range-std", type=float, default=0.15, help="metres")
        parser.add_argument("--bearing-std", type=float, default=0.05, help="radians")
        parser.add_argument(
            "--command-delay", type=float, default=0.0, help="seconds; try 0.2"
        )
        parser.add_argument(
            "--sighting-interval",
            type=float,
            default=0.0,
            help="least time between two sightings of a landmark, in seconds; try 5",
        )
        parser.add_argument("--linear-scale", type=float, default=1.0)
        parser.add_argument("--angular-scale", type=float, default=1.0)
        parser.add_argument(
            "--dataset-1",
            action="store_true",
            help="put right the two landmark labels exchanged in the first recording",
        )
        parser.add_argument(
            "--align",
            action="store_true",
            help="lay the estimate over the ground truth before scoring it",
        )
        parser.add_argument("--linear-noise", type=float, default=0.05)
        parser.add_argument("--angular-noise", type=float, default=0.05)
        parser.add_argument(
            "--noise-floor", type=float, default=1e-3, help="on speed and turn rate"
        )
        self._arguments = parser.parse_args()

    def run(self) -> None:
        arguments = self._arguments
        known = arguments.association == "known"
        dataset = MrclamLoader(
            arguments.path,
            robot=arguments.robot,
            time_step=arguments.time_step,
            range_std=arguments.range_std,
            bearing_std=arguments.bearing_std,
            tag_observations=known,
            duration=arguments.duration or None,
            command_delay=arguments.command_delay,
            sighting_interval=arguments.sighting_interval,
            corrections=(
                MrclamLoader.DATASET_1_CORRECTIONS if arguments.dataset_1 else None
            ),
        ).load()
        truth = dataset.ground_truth
        assert truth is not None
        sightings = sum(len(step.observations) for step in dataset)
        print(f"{len(dataset)} steps, {sightings} landmark sightings")

        estimator = self.ESTIMATORS[arguments.estimator](
            UnicycleMotionModel(
                arguments.linear_noise,
                arguments.angular_noise,
                arguments.noise_floor,
                linear_scale=arguments.linear_scale,
                angular_scale=arguments.angular_scale,
            ),
            self.ASSOCIATORS[arguments.association](),
            dataset.initial_pose,
        )
        result = SlamRunner(estimator, runtime_checks=False).run(dataset)
        if isinstance(estimator, GraphSlam):
            estimator.optimize()  # the last steps came after the last solve
            result = replace(
                result,
                estimates=(*result.estimates[:-1], estimator.estimate()),
                trajectory=tuple(estimator.trajectory()),
            )
        evaluator = Evaluator(
            match_radius=None if known else 1.0,
            alignment=BestFit() if arguments.align else SharedStart(),
        )
        print(f"{arguments.estimator} in {result.elapsed_seconds:.1f} s")
        print(evaluator.evaluate(result, truth))
        heading = math.degrees(result.final.pose.angle_to(truth.trajectory[-1]))
        print(f"final heading error {heading:.2f}°")


if __name__ == "__main__":
    RunMrclam().run()
