"""The benchmark harness, on a suite small enough to run in a second."""

import csv
import io
import json
import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import BodyFrame, Matrix, Planar, Vector, WorldFrame
from slamkit.estimation import EkfSlam, GraphSlam, SlamEstimate
from slamkit.evaluation import (
    Benchmark,
    BenchmarkResult,
    BenchmarkSuite,
    Evaluator,
    Experiment,
    Scenario,
    Statistic,
)
from slamkit.geometry import SE2
from slamkit.motion import MotionModel, Odometry, OdometryMotionModel
from slamkit.pipeline import GroundTruth, RunResult
from slamkit.sensing import PointSensor, RangeBearingModel
from slamkit.simulation import CircularPath, LandmarkWorld


class SmallSuite(BenchmarkSuite[Planar, Odometry]):
    @property
    def motion_model(self) -> MotionModel[Planar, Odometry]:
        return OdometryMotionModel()

    def world(self, rng: np.random.Generator) -> LandmarkWorld[Planar]:
        return LandmarkWorld.uniform(4, rng)

    def controls(self) -> Sequence[Odometry]:
        return CircularPath(radius=3.0, steps_per_loop=6).odometry()

    def scenarios(self) -> Sequence[Scenario[Planar]]:
        lidar = PointSensor("lidar", RangeBearingModel(0.1, 0.02))
        return [Scenario("lidar", (lidar,), True, KnownCorrespondence, Evaluator())]

    def experiments(self) -> Sequence[Experiment[Planar, Odometry]]:
        return [
            Experiment("ekf", lambda a: EkfSlam(a.motion_model, a.associator)),
            Experiment("graph", lambda a: GraphSlam(a.motion_model, a.associator)),
        ]


def without_time(result: BenchmarkResult) -> str:
    return BenchmarkResult(
        tuple(replace(trial, seconds=0.0) for trial in result.trials)
    ).to_json()


def test_runs_every_combination_and_summarises_it() -> None:
    result = Benchmark(SmallSuite()).run(range(3))
    assert [(t.experiment, t.seed) for t in result.trials] == [
        (name, seed) for name in ("ekf", "graph") for seed in range(3)
    ]
    ekf, graph = result.summaries()
    errors = [t.report.position_rmse for t in result.trials[:3]]
    assert ekf.seeds == (0, 1, 2)
    assert ekf.position_rmse.mean == pytest.approx(np.mean(errors))
    assert ekf.position_rmse.std == pytest.approx(np.std(errors, ddof=1))
    assert ekf.landmarks_estimated.mean == 4.0
    assert not math.isnan(ekf.pose_nees.mean)
    assert math.isnan(graph.pose_nees.mean)  # covariance is opt-in there
    assert [table.row_count for table in result.tables()] == [2]


def test_result_does_not_depend_on_the_number_of_workers() -> None:
    serial = Benchmark(SmallSuite()).run([5, 6])
    parallel = Benchmark(SmallSuite(), workers=2).run([5, 6])
    assert without_time(serial) == without_time(parallel)


def test_exports_every_trial() -> None:
    result = Benchmark(SmallSuite()).run([0])
    records = json.loads(result.to_json())
    assert [r["experiment"] for r in records] == ["ekf", "graph"]
    assert records[1]["pose_nees"] is None
    rows = list(csv.DictReader(io.StringIO(result.to_csv())))
    assert float(rows[0]["position_rmse"]) == result.trials[0].report.position_rmse


def test_statistic_leaves_out_missing_values() -> None:
    assert Statistic.of([1.0, math.nan, 3.0]) == Statistic(2.0, math.sqrt(2.0))
    assert math.isnan(Statistic.of([math.nan]).mean)
    assert Statistic.of([2.0]).format(1) == "2.0"


def test_pose_nees_measures_the_error_in_standard_deviations() -> None:
    true = SE2[WorldFrame, BodyFrame](1.0, 2.0, 0.5)
    covariance = Matrix(np.diag([0.04, 0.01, 0.25]))
    offset = np.array([0.4, -0.1, 0.0])  # 2 σ and 1 σ
    estimate = SlamEstimate(true.oplus(Vector(-offset)), {}, covariance)
    result = RunResult((estimate,), (true, estimate.pose), 0.0)
    report = Evaluator().evaluate(result, GroundTruth[Planar]((true, true), {}))
    assert report.pose_nees == pytest.approx(5.0)


def test_graph_reports_a_covariance_only_when_optimal() -> None:
    suite = SmallSuite()
    dataset = suite.record(suite.scenarios()[0], 0)
    slam = GraphSlam(
        suite.motion_model,
        KnownCorrespondence(),
        optimize_every=2,
        report_covariance=True,
    )
    reported = [
        slam.step(step.control, step.observations).pose_covariance is not None
        for step in dataset
    ]
    assert reported == [False, True] * 3
