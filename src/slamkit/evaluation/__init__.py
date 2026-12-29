"""
Evaluation
==========
Accuracy of one run, and benchmarks over many.
"""
# src/slamkit/evaluation/__init__.py

from slamkit.evaluation.benchmark import (
    Assembly,
    Benchmark,
    BenchmarkResult,
    BenchmarkSuite,
    Experiment,
    Scenario,
    Statistic,
    Summary,
    TrialResult,
)
from slamkit.evaluation.metrics import EvaluationReport, Evaluator

__all__ = [
    "Assembly",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkSuite",
    "EvaluationReport",
    "Evaluator",
    "Experiment",
    "Scenario",
    "Statistic",
    "Summary",
    "TrialResult",
]
