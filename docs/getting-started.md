# Getting started

Install SLAMkit, simulate a robot, and let an estimator work out where it went.

## Install

SLAMkit needs Python 3.14 or newer. It is not on PyPI; install it from GitHub with [uv](https://docs.astral.sh/uv/):

```sh
uv add "slamkit @ git+https://github.com/AshrithSagar/SLAMkit.git"
```

Or clone the repository, to run the examples and change the code:

```sh
git clone https://github.com/AshrithSagar/SLAMkit.git
cd SLAMkit
uv sync --all-groups --all-extras
```

There are two optional extras. `viz` draws figures, with Matplotlib and Plotly. `sparse` adds SciPy's sparse solver, for graphs with thousands of poses.

## A first run

A robot drives one lap of a circle among 15 landmarks. It has an odometer and a lidar that measures the range and bearing of what is within 8 m.

```python
import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam
from slamkit.evaluation import Evaluator
from slamkit.motion import OdometryMotionModel
from slamkit.pipeline import SlamRunner
from slamkit.sensing import PointSensor, RangeBearingModel, SensingRange
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

rng = np.random.default_rng(0)

# The robot and its world.
motion = OdometryMotionModel()
lidar = PointSensor(
    "lidar",
    RangeBearingModel(range_std=0.1, bearing_std=0.02),
    sensing_range=SensingRange(max_range=8.0),
)
world = LandmarkWorld.uniform(15, rng, x_range=(-10.0, 10.0), y_range=(-4.0, 16.0))
path = CircularPath(radius=6.0, steps_per_loop=40)
dataset = Simulator(world, motion, [lidar], rng).run(path.odometry())

# The estimator. It gets the readings and the odometry, not the truth.
associator = KnownCorrespondence()
slam = EkfSlam(motion, associator)
result = SlamRunner(slam).run(dataset)

truth = dataset.ground_truth
assert truth is not None  # a simulator always knows it; a recording may not
print(Evaluator().evaluate(result, truth))
```

```text
ATE  0.165 m | heading  0.63° | final  0.152 m | map RMSE  0.162 m (15/15 matched, 15 estimated) | NEES    3.1
```

## Reading the output

| Part       | Meaning                                                                                                              |
| ---------- | -------------------------------------------------------------------------------------------------------------------- |
| `ATE`      | Absolute trajectory error: the root mean square distance between the estimated and the true positions               |
| `heading`  | The same for the orientation                                                                                         |
| `final`    | How far off the last position is                                                                                     |
| `map RMSE` | The same for the landmarks. In brackets, how many could be matched to a true one, and how many the estimator reports |
| `NEES`     | The squared error of the last pose, in units of the covariance the estimator claims for it                           |

NEES tells you whether the estimator knows how wrong it is. Over many runs it should average the number of degrees of freedom of a pose: 3 in the plane, 6 in space. Far above that, the estimator is too sure of itself. It is `nan` if the estimate has no covariance.

One run proves little. To compare estimators, [run a benchmark](guides/benchmarking.md) over several seeds.

## Looking at the estimate

`result.estimates` has the estimate after every step, `result.final` the last one, and `result.trajectory` one pose per step.

```python
from slamkit.core import LandmarkId
from slamkit.geometry import SE2

pose = SE2.of(result.final.pose)
print(f"robot at x={pose.x:.2f} m, y={pose.y:.2f} m, heading {pose.theta:.3f} rad")

landmark = LandmarkId(3)
error = result.final.landmarks[landmark].distance_to(truth.landmarks[landmark])
print(f"landmark 3 is off by {error:.2f} m")
```

```text
robot at x=-1.23 m, y=0.33 m, heading -0.219 rad
landmark 3 is off by 0.21 m
```

Estimators work in 2D and 3D alike, so they return a general `Pose`. `SE2.of` gives access to `x`, `y` and `theta`; [Frames and spaces](concepts/frames-and-spaces.md) explains why.

## Another estimator

Only one line changes. Motion model, sensor, associator and data stay the same.

```python
from slamkit.estimation import FastSlam, GraphSlam, UkfSlam
from slamkit.estimation.particle import ObservationProposal

estimators = {
    "UKF": UkfSlam(motion, associator),
    "FastSLAM 2.0": FastSlam(
        motion, associator, rng, num_particles=30, proposal=ObservationProposal()
    ),
    "GraphSLAM": GraphSlam(
        motion, associator, optimize_every=10, report_covariance=True
    ),
}
for name, estimator in estimators.items():
    result = SlamRunner(estimator, runtime_checks=False).run(dataset)
    print(f"{name:<13}{Evaluator().evaluate(result, truth)}")
```

```text
UKF          ATE  0.166 m | heading  0.64° | final  0.154 m | map RMSE  0.160 m (15/15 matched, 15 estimated) | NEES    3.2
FastSLAM 2.0 ATE  0.375 m | heading  2.35° | final  0.054 m | map RMSE  0.463 m (15/15 matched, 15 estimated) | NEES    4.7
GraphSLAM    ATE  0.263 m | heading  1.20° | final  0.214 m | map RMSE  0.291 m (15/15 matched, 15 estimated) | NEES    4.6
```

`runtime_checks=False` skips checking the shape of every array while the program runs. The run takes about half as long then. Leave the checks on while you write a new model.

## Without landmark identities

So far every reading said which landmark it was of, as with a barcode. Usually nobody tells the robot. Then an associator has to find out, and a map manager clears up its mistakes:

```python
from slamkit.association import NearestNeighbor
from slamkit.estimation import (
    Confirmation,
    MahalanobisMerging,
    ManagerSequence,
    UnseenPruning,
)

rng = np.random.default_rng(0)
anonymous = Simulator(world, motion, [lidar], rng, tag_observations=False).run(
    path.odometry()
)
truth = anonymous.ground_truth
assert truth is not None

slam = EkfSlam(
    motion,
    NearestNeighbor(),
    map_manager=ManagerSequence(
        MahalanobisMerging(confidence=0.99), Confirmation(), UnseenPruning()
    ),
)
result = SlamRunner(slam, runtime_checks=False).run(anonymous)
print(Evaluator(match_radius=1.5).evaluate(result, truth))
```

```text
ATE  0.189 m | heading  1.56° | final  0.120 m | map RMSE  0.245 m (15/15 matched, 15 estimated) | NEES    1.7
```

The ids are now the estimator's own, so the evaluator matches landmarks by distance instead.

## The examples

```sh
uv run python examples/compare_estimators.py      # five estimators in the plane, one seed
uv run python examples/compare_estimators_3d.py   # the same five in space
uv run python examples/benchmark.py --seeds 0-9   # mean and spread over seeds
uv run --extra viz python examples/visualize.py   # every figure in this documentation
```

Each comparison takes one to three minutes. The full benchmark takes a few minutes per seed.

## Next

- [What SLAM is](concepts/slam.md), and the ideas behind each part.
- [Visualization](guides/visualization.md): draw the run you have just made.
- [Extending](guides/extending.md): your own sensor, motion model or estimator.
