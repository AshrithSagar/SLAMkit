"""
Benchmark
=========
Runs a suite over several seeds and prints mean and spread::

    uv run python examples/benchmark.py --seeds 0-9 --workers 2
    uv run python examples/benchmark.py --suite 3d --seeds 0,1,5
    uv run python examples/benchmark.py --scenario nearest --estimator fast \\
        --json out.json --csv out.csv

The full 2D suite takes two to three minutes per seed, most of it for unknown
correspondence; ``--scenario`` and ``--estimator`` pick parts of it.
"""
# examples/benchmark.py

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from rich.console import Console
from suites import PlanarSuite, SpatialSuite

from slamkit.core import Space
from slamkit.evaluation import (
    Benchmark,
    BenchmarkResult,
    BenchmarkSuite,
    Experiment,
    Scenario,
)
from slamkit.motion import Control, MotionModel
from slamkit.simulation import LandmarkWorld


class Selection[S: Space, C: Control](BenchmarkSuite[S, C]):
    """The part of a suite whose scenario and estimator names contain some text."""

    def __init__(
        self, suite: BenchmarkSuite[S, C], scenario: str, experiment: str
    ) -> None:
        self._suite = suite
        self._scenario = scenario.lower()
        self._experiment = experiment.lower()

    @property
    def motion_model(self) -> MotionModel[S, C]:
        return self._suite.motion_model

    def world(self, rng: np.random.Generator) -> LandmarkWorld[S]:
        return self._suite.world(rng)

    def controls(self) -> Sequence[C]:
        return self._suite.controls()

    def scenarios(self) -> Sequence[Scenario[S]]:
        return [s for s in self._suite.scenarios() if self._scenario in s.title.lower()]

    def experiments(self) -> Sequence[Experiment[S, C]]:
        return [
            e for e in self._suite.experiments() if self._experiment in e.name.lower()
        ]


@dataclass(frozen=True, slots=True)
class Options:
    """The command line."""

    seeds: tuple[int, ...]
    suite: str
    scenario: str
    estimator: str
    baseline: bool
    workers: int
    json: Path | None
    csv: Path | None

    @classmethod
    def parse(cls) -> Self:
        parser = argparse.ArgumentParser(description="Benchmark every estimator.")
        parser.add_argument(
            "--seeds", type=cls._seeds, default=(7,), help="0-9 or 0,3,5"
        )
        parser.add_argument("--suite", choices=("2d", "3d"), default="2d")
        parser.add_argument("--scenario", default="", help="part of a scenario's title")
        parser.add_argument(
            "--estimator", default="", help="part of an estimator's name"
        )
        parser.add_argument(
            "--baseline",
            action="store_true",
            help="without the measures against duplicate landmarks",
        )
        parser.add_argument("--workers", type=int, default=1, help="processes")
        parser.add_argument("--json", type=Path, help="write every trial here")
        parser.add_argument("--csv", type=Path, help="write every trial here")
        return cls(**vars(parser.parse_args()))

    @staticmethod
    def _seeds(text: str) -> tuple[int, ...]:
        seeds: list[int] = []
        for part in text.split(","):
            first, _, last = part.partition("-")
            seeds.extend(range(int(first), int(last or first) + 1))
        return tuple(seeds)


class Main:
    def __init__(self, options: Options) -> None:
        self._options = options
        # Piped output has no width of its own, and the tables need some.
        self._console = Console(width=max(Console().width, 120))

    def run(self) -> None:
        options = self._options
        if options.suite == "3d":
            result = self._run(SpatialSuite(options.baseline))
        else:
            result = self._run(PlanarSuite(options.baseline))
        for table in result.tables():
            self._console.print(table)
        if options.json is not None:
            options.json.write_text(result.to_json())
        if options.csv is not None:
            options.csv.write_text(result.to_csv())

    def _run[S: Space, C: Control](
        self, suite: BenchmarkSuite[S, C]
    ) -> BenchmarkResult:
        options = self._options
        selection = Selection(suite, options.scenario, options.estimator)
        return Benchmark(selection, options.workers).run(options.seeds, self._console)


if __name__ == "__main__":
    Main(Options.parse()).run()
