"""
Evaluation
==========
Accuracy of one run, and benchmarks over many.
"""
# src/slamkit/evaluation/__init__.py

from slamkit.evaluation.alignment import Alignment, BestFit, SharedStart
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
    "Alignment",
    "Assembly",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkSuite",
    "BestFit",
    "EvaluationReport",
    "Evaluator",
    "Experiment",
    "Scenario",
    "SharedStart",
    "Statistic",
    "Summary",
    "TrialResult",
]
