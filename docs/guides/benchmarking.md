# Benchmarking

One run says little about which estimator is better: the order often changes with the seed. A benchmark runs every estimator on the same data over many seeds and reports mean and spread.

## From the command line

```sh
uv run python examples/benchmark.py --seeds 0-9 --scenario known
uv run python examples/benchmark.py --suite 3d --seeds 0,1,5 --workers 4
uv run python examples/benchmark.py --scenario nearest --estimator fast --json out.json
```

| Option          | Meaning                                                                               |
| --------------- | ------------------------------------------------------------------------------------- |
| `--seeds`       | `0-9`, `0,3,5` or a mix. Default: 7                                                   |
| `--suite`       | `2d` or `3d`                                                                          |
| `--scenario`    | Part of a scenario's title: `known`, `nearest`, `joint`, `association`, `bearing`… |
| `--estimator`   | Part of an estimator's name: `ekf`, `fast`, `graph`…                                  |
| `--baseline`    | Without the measures against duplicate landmarks                                      |
| `--workers`     | Number of processes                                                                   |
| `--json`, `--csv` | Write every single trial to a file                                                  |

The whole 2D suite takes two to three minutes per seed, most of it for the scenarios without tags. With known correspondence it is a few seconds.

## Reading the table

| Column                 | Meaning                                                                                                      |
| ---------------------- | ------------------------------------------------------------------------------------------------------------ |
| ATE                    | RMS position error over the trajectory                                                                       |
| heading                | RMS orientation error                                                                                        |
| map RMSE               | RMS error of the landmarks that could be matched to a true one. Those that could not are not in it           |
| matched, estimated     | How many true landmarks were found, and how many landmarks the estimator reports                             |
| provisional            | How many more it is not sure of yet                                                                          |
| pose NEES              | Whether the estimator knows its error; see below                                                             |

By default an estimate is scored where it is, because every estimator starts at the true pose. `Evaluator(alignment=BestFit())` lays it over the truth first, and then scores its shape only. Most papers report that number.

Three things to keep in mind:

- **NEES has a heavy tail.** A single overconfident run can reach thousands and carry the mean with it. Write the trials to a file and look at the median too. For a consistent estimator the mean is 3 in the plane and 6 in space, the median about 2.4 and 5.3.
- **Filters and smoothers are not scored alike.** The trajectory of a filter is made of its estimates at the time. GraphSLAM's is the final one, with hindsight.
- **Compare seed by seed.** All estimators get the same data for a seed, so look at the differences between them. The spread over the seeds is mostly that some seeds are harder.

## Tuning and reporting

Do not tune on the seeds you report. We tuned on seeds from 100 upwards and report 0 to 9. Published numbers are in [Results](../results/index.md), each with its command.

## Your own suite

A suite describes a robot, its world, the scenarios and the estimators. It must not hold any random state: what depends on chance is made from the seed.

```python
from collections.abc import Sequence

import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.core import Planar
from slamkit.estimation import EkfSlam, UkfSlam
from slamkit.evaluation import (
    Benchmark,
    BenchmarkSuite,
    Evaluator,
    Experiment,
    Scenario,
)
from slamkit.motion import MotionModel, Odometry, OdometryMotionModel
from slamkit.sensing import PointSensor, RangeBearingModel
from slamkit.simulation import CircularPath, LandmarkWorld


class NoisyTurns(BenchmarkSuite[Planar, Odometry]):
    """One lap with an odometer that is bad at measuring turns."""

    @property
    def motion_model(self) -> MotionModel[Planar, Odometry]:
        return OdometryMotionModel(rotation_noise=0.3)

    def world(self, rng: np.random.Generator) -> LandmarkWorld[Planar]:
        return LandmarkWorld.uniform(10, rng)

    def controls(self) -> Sequence[Odometry]:
        return CircularPath(radius=5.0, steps_per_loop=30).odometry()

    def scenarios(self) -> Sequence[Scenario[Planar]]:
        lidar = PointSensor("lidar", RangeBearingModel(0.1, 0.02))
        return [
            Scenario("noisy turns", [lidar], True, KnownCorrespondence, Evaluator())
        ]

    def experiments(self) -> Sequence[Experiment[Planar, Odometry]]:
        return [
            Experiment("EKF", lambda a: EkfSlam(a.motion_model, a.associator)),
            Experiment("UKF", lambda a: UkfSlam(a.motion_model, a.associator)),
        ]


result = Benchmark(NoisyTurns()).run(range(5))
for summary in result.summaries():
    print(summary.experiment, "ATE", summary.position_rmse.format(3), "m")
```

```text
EKF ATE 0.438±0.297 m
UKF ATE 0.426±0.309 m
```

`result.tables()` gives the tables that the example prints, for `rich`, and `result.to_json()` or `to_csv()` every trial. With `Benchmark(suite, workers=4)` the suite's class has to be importable from a module, because it is sent to other processes.
