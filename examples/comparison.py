"""
Comparison
==========
Runs the same five estimators through a list of scenarios and prints how they did
against ground truth. Shared by the 2D and the 3D example, which only describe
their robot and their world.
"""
# examples/comparison.py

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from slamkit.association import DataAssociator
from slamkit.core import Space
from slamkit.estimation import EkfSlam, FastSlam, GraphSlam, SlamEstimator, UkfSlam
from slamkit.estimation.particle import ObservationProposal
from slamkit.evaluation import Evaluator
from slamkit.motion import Control, MotionModel
from slamkit.pipeline import Dataset, GroundTruth, SlamRunner
from slamkit.sensing import Sensor
from slamkit.simulation import LandmarkWorld, Simulator

__all__ = [
    "Comparison",
    "Experiment",
    "Scenario",
]


@dataclass(frozen=True, slots=True)
class Experiment[S: Space, C: Control]:
    """One estimator, run on a scenario's dataset with its associator."""

    name: str
    factory: Callable[[MotionModel[S, C], DataAssociator], SlamEstimator[S, C]]

    def run(
        self,
        dataset: Dataset[S, C],
        truth: GroundTruth[S],
        motion_model: MotionModel[S, C],
        associator: DataAssociator,
        evaluator: Evaluator,
    ) -> str:
        result = SlamRunner(
            self.factory(motion_model, associator), runtime_checks=False
        ).run(dataset)
        report = evaluator.evaluate(result, truth)
        return f"{self.name:<13} {result.elapsed_seconds:6.2f}s | {report}"


@dataclass(frozen=True, slots=True)
class Scenario[S: Space]:
    """Which sensors the robot carries, and how landmarks are identified."""

    title: str
    sensors: Sequence[Sensor[S]]
    tagged: bool
    associator: Callable[[], DataAssociator]
    evaluator: Evaluator


class Comparison[S: Space, C: Control]:
    """A robot driven once through a world per scenario, and every estimator run on
    what it recorded."""

    def __init__(
        self,
        world: LandmarkWorld[S],
        motion_model: MotionModel[S, C],
        controls: Sequence[C],
        seed: int,
    ) -> None:
        self._world = world
        self._motion_model = motion_model
        self._controls = controls
        self._seed = seed
        self._experiments: tuple[Experiment[S, C], ...] = (
            Experiment("EKF", lambda m, a: EkfSlam(m, a)),
            Experiment("UKF", lambda m, a: UkfSlam(m, a)),
            Experiment(
                "FastSLAM 1.0",
                lambda m, a: FastSlam(
                    m, a, np.random.default_rng(seed), num_particles=20
                ),
            ),
            Experiment(
                "FastSLAM 2.0",
                lambda m, a: FastSlam(
                    m,
                    a,
                    np.random.default_rng(seed),
                    num_particles=20,
                    proposal=ObservationProposal(),
                ),
            ),
            Experiment("GraphSLAM", lambda m, a: GraphSlam(m, a, optimize_every=20)),
        )

    def run(self, scenarios: Sequence[Scenario[S]]) -> None:
        for scenario in scenarios:
            dataset = Simulator(
                self._world,
                self._motion_model,
                scenario.sensors,
                np.random.default_rng(self._seed),
                tag_observations=scenario.tagged,
            ).run(self._controls)
            truth = dataset.ground_truth
            assert truth is not None
            print(
                f"\n── {scenario.title} ── "
                + f"({len(dataset)} steps, {len(self._world)} landmarks)"
            )
            print(
                f"{'odometry':<13} {'':>7} | "
                + f"final drift {self._drift(dataset, truth):6.3f} m"
            )
            for experiment in self._experiments:
                print(
                    experiment.run(
                        dataset,
                        truth,
                        self._motion_model,
                        scenario.associator(),
                        scenario.evaluator,
                    ),
                    flush=True,
                )

    def _drift(self, dataset: Dataset[S, C], truth: GroundTruth[S]) -> float:
        """How far off dead reckoning ends up."""
        pose = dataset.initial_pose
        for step in dataset:
            pose = self._motion_model.predict(pose, step.control)
        return pose.position.distance_to(truth.trajectory[-1].position)
