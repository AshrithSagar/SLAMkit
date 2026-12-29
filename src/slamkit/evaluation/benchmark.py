"""
Benchmark
=========
Scenarios × estimators × seeds, summarised as mean and spread.

One run of a randomised experiment says little: the ranking of two estimators
often changes with the seed. A ``BenchmarkSuite`` describes what to run, and a
``Benchmark`` runs it over many seeds, in parallel if asked to.

A seed fixes everything about a trial (the world, the drive through it, the
noise and the particle filters' own randomness), so every estimator sees the
same data and any single trial can be repeated on its own.
"""
# src/slamkit/evaluation/benchmark.py

import csv
import io
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
from rich.box import SIMPLE_HEAD
from rich.console import Console
from rich.progress import track
from rich.table import Table

from slamkit.association.base import DataAssociator
from slamkit.core.spaces import Space
from slamkit.estimation.estimator import SlamEstimator
from slamkit.estimation.management import KeepEverything, MapManager
from slamkit.evaluation.metrics import EvaluationReport, Evaluator
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionModel
from slamkit.pipeline.dataset import Dataset
from slamkit.pipeline.runner import SlamRunner
from slamkit.sensing.sensor import Sensor
from slamkit.simulation.simulator import Simulator
from slamkit.simulation.world import LandmarkWorld

__all__ = [
    "Assembly",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkSuite",
    "Experiment",
    "Scenario",
    "Statistic",
    "Summary",
    "TrialResult",
]


# ── What to run ───────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Assembly[S: Space, C: Control]:
    """The parts a scenario hands to whichever estimator is being tried."""

    motion_model: MotionModel[S, C]
    associator: DataAssociator
    map_manager: MapManager
    tagged: bool
    """Whether readings come with the identity of their landmark."""
    rng: np.random.Generator


@dataclass(frozen=True, slots=True)
class Experiment[S: Space, C: Control]:
    """One estimator under test."""

    name: str
    factory: Callable[[Assembly[S, C]], SlamEstimator[S, C]]


@dataclass(frozen=True, slots=True)
class Scenario[S: Space]:
    """Which sensors the robot carries, how landmarks are identified, and what is
    done about duplicates."""

    title: str
    sensors: Sequence[Sensor[S]]
    tagged: bool
    associator: Callable[[], DataAssociator]
    evaluator: Evaluator
    map_manager: Callable[[], MapManager] = KeepEverything


@dataclass(frozen=True, slots=True)
class TrialResult:
    """One estimator's accuracy on one scenario and seed."""

    scenario: str
    experiment: str
    seed: int
    seconds: float
    report: EvaluationReport


class BenchmarkSuite[S: Space, C: Control](ABC):
    """A robot, a world to drive it through, and what to try on the recordings.

    A suite holds no random state: whatever depends on chance is made from a seed.
    """

    @property
    @abstractmethod
    def motion_model(self) -> MotionModel[S, C]: ...

    @abstractmethod
    def world(self, rng: np.random.Generator) -> LandmarkWorld[S]: ...

    @abstractmethod
    def controls(self) -> Sequence[C]: ...

    @abstractmethod
    def scenarios(self) -> Sequence[Scenario[S]]: ...

    @abstractmethod
    def experiments(self) -> Sequence[Experiment[S, C]]: ...

    def record(self, scenario: Scenario[S], seed: int) -> Dataset[S, C]:
        """Drive the robot through the world of ``seed`` with the scenario's sensors."""
        return Simulator(
            self.world(np.random.default_rng(seed)),
            self.motion_model,
            scenario.sensors,
            np.random.default_rng(seed),
            tag_observations=scenario.tagged,
        ).run(self.controls())

    def attempt(
        self,
        scenario: Scenario[S],
        experiment: Experiment[S, C],
        dataset: Dataset[S, C],
        seed: int,
    ) -> TrialResult:
        """Run one estimator on what ``record`` returned for the same seed."""
        truth = dataset.ground_truth
        if truth is None:
            raise ValueError("a benchmark needs ground truth")
        estimator = experiment.factory(
            Assembly(
                self.motion_model,
                scenario.associator(),
                scenario.map_manager(),
                scenario.tagged,
                np.random.default_rng(seed),
            )
        )
        result = SlamRunner(estimator, runtime_checks=False).run(dataset)
        return TrialResult(
            scenario.title,
            experiment.name,
            seed,
            result.elapsed_seconds,
            scenario.evaluator.evaluate(result, truth),
        )


# ── What came out ─────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Statistic:
    """Mean and sample standard deviation of one quantity over the seeds."""

    mean: float
    std: float

    @classmethod
    def of(cls, values: Iterable[float]) -> Statistic:
        """``nan`` values (a quantity that a run does not have) are left out."""
        known = [value for value in values if not math.isnan(value)]
        return cls(
            float(np.mean(known)) if known else math.nan,
            float(np.std(known, ddof=1)) if len(known) > 1 else math.nan,
        )

    def format(self, decimals: int) -> str:
        if math.isnan(self.mean):
            return "-"
        spread = "" if math.isnan(self.std) else f"±{self.std:.{decimals}f}"
        return f"{self.mean:.{decimals}f}{spread}"


@dataclass(frozen=True, slots=True)
class Summary:
    """One estimator on one scenario, over all its seeds."""

    scenario: str
    experiment: str
    seeds: tuple[int, ...]
    position_rmse: Statistic
    heading_rmse: Statistic
    landmark_rmse: Statistic
    landmarks_matched: Statistic
    landmarks_estimated: Statistic
    landmarks_provisional: Statistic
    landmarks_true: Statistic
    pose_nees: Statistic
    seconds: Statistic

    @classmethod
    def of(cls, trials: Sequence[TrialResult]) -> Summary:
        """Summarise trials that differ only in their seed."""
        reports = [trial.report for trial in trials]
        return cls(
            scenario=trials[0].scenario,
            experiment=trials[0].experiment,
            seeds=tuple(trial.seed for trial in trials),
            position_rmse=Statistic.of(r.position_rmse for r in reports),
            heading_rmse=Statistic.of(r.heading_rmse for r in reports),
            landmark_rmse=Statistic.of(r.landmark_rmse for r in reports),
            landmarks_matched=Statistic.of(r.landmarks_matched for r in reports),
            landmarks_estimated=Statistic.of(r.landmarks_estimated for r in reports),
            landmarks_provisional=Statistic.of(
                r.landmarks_provisional for r in reports
            ),
            landmarks_true=Statistic.of(r.landmarks_true for r in reports),
            pose_nees=Statistic.of(r.pose_nees for r in reports),
            seconds=Statistic.of(trial.seconds for trial in trials),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    trials: tuple[TrialResult, ...]

    def summaries(self) -> Sequence[Summary]:
        """One per scenario and experiment, in the order they first ran."""
        groups: dict[tuple[str, str], list[TrialResult]] = {}
        for trial in self.trials:
            groups.setdefault((trial.scenario, trial.experiment), []).append(trial)
        return [Summary.of(trials) for trials in groups.values()]

    def tables(self) -> Sequence[Table]:
        """One per scenario, with a row for each estimator."""
        tables: dict[str, Table] = {}
        for summary in self.summaries():
            if summary.scenario not in tables:
                tables[summary.scenario] = self._empty_table(summary)
            degrees = Statistic(
                math.degrees(summary.heading_rmse.mean),
                math.degrees(summary.heading_rmse.std),
            )
            tables[summary.scenario].add_row(
                summary.experiment,
                summary.position_rmse.format(2),
                degrees.format(1),
                summary.landmark_rmse.format(2),
                summary.landmarks_matched.format(1),
                summary.landmarks_estimated.format(1),
                f"{summary.landmarks_provisional.mean:.1f}",
                summary.pose_nees.format(1),
                summary.seconds.format(1),
            )
        return list(tables.values())

    @staticmethod
    def _empty_table(summary: Summary) -> Table:
        table = Table(
            box=SIMPLE_HEAD,
            title=summary.scenario,
            caption=f"{summary.landmarks_true.mean:.0f} true landmarks; "
            f"mean ± standard deviation over {len(summary.seeds)} seeds",
        )
        table.add_column("estimator", no_wrap=True)
        for column in (
            "ATE (m)",
            "heading (°)",
            "map RMSE (m)",
            "matched",
            "estimated",
            "provisional",
            "pose NEES",
            "time (s)",
        ):
            table.add_column(column, justify="right", no_wrap=True)
        return table

    def to_json(self) -> str:
        """Every trial, as a JSON list of flat records (``nan`` becomes ``null``)."""
        return json.dumps(
            [
                {
                    key: None
                    if isinstance(value, float) and math.isnan(value)
                    else value
                    for key, value in record.items()
                }
                for record in self._records()
            ],
            indent=2,
        )

    def to_csv(self) -> str:
        """Every trial, one row each."""
        records = self._records()
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(records[0]) if records else [])
        writer.writeheader()
        writer.writerows(records)
        return text.getvalue()

    def _records(self) -> list[dict[str, str | int | float]]:
        return [
            {
                "scenario": trial.scenario,
                "experiment": trial.experiment,
                "seed": trial.seed,
                "seconds": trial.seconds,
                **asdict(trial.report),
            }
            for trial in self.trials
        ]


# ── Running it ────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class _Trial:
    """Which scenario and experiment of a suite to run, by position, and with
    which seed. Positions rather than the objects themselves, because a trial has
    to reach another process and factories are usually lambdas."""

    scenario: int
    experiment: int
    seed: int


class Benchmark[S: Space, C: Control]:
    """Runs a suite over many seeds.

    With more than one worker the suite is pickled, so its class has to be
    importable and its attributes picklable; what its methods return need not be.
    """

    def __init__(self, suite: BenchmarkSuite[S, C], workers: int = 1) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self._suite = suite
        self._workers = workers

    def run(
        self, seeds: Iterable[int], console: Console | None = None
    ) -> BenchmarkResult:
        """Every scenario and experiment with every seed; progress goes to ``console``."""
        chosen = tuple(seeds)
        trials = [
            _Trial(scenario, experiment, seed)
            for scenario in range(len(self._suite.scenarios()))
            for experiment in range(len(self._suite.experiments()))
            for seed in chosen
        ]
        if self._workers == 1:
            return self._collect(map(self._run_trial, trials), len(trials), console)
        with ProcessPoolExecutor(self._workers) as pool:
            return self._collect(
                pool.map(self._run_trial, trials), len(trials), console
            )

    @staticmethod
    def _collect(
        results: Iterable[TrialResult], total: int, console: Console | None
    ) -> BenchmarkResult:
        if console is None:
            return BenchmarkResult(tuple(results))
        return BenchmarkResult(
            tuple(track(results, "running", total=total, console=console))
        )

    def _run_trial(self, trial: _Trial) -> TrialResult:
        scenario = self._suite.scenarios()[trial.scenario]
        dataset = self._suite.record(scenario, trial.seed)
        experiment = self._suite.experiments()[trial.experiment]
        return self._suite.attempt(scenario, experiment, dataset, trial.seed)
