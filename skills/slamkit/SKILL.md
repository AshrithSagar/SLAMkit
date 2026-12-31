---
name: slamkit
description: Build and run landmark-based SLAM in Python with the SLAMkit library (EKF, UKF, FastSLAM, GraphSLAM, 2D and 3D). Use when code imports slamkit, or when the task is to simulate a robot among landmarks, estimate its trajectory and a landmark map from odometry and range, bearing or position readings, compare SLAM estimators, optimise a g2o pose graph, or plot such a run. Not for dense mapping, scan matching or image processing.
---

# Using SLAMkit

A pipeline is a motion model, one or more sensors, an associator and an estimator. All of them combine freely, in 2D and in 3D. Needs Python 3.14.

```sh
uv add "slamkit @ git+https://github.com/AshrithSagar/SLAMkit.git"
```

Extras: `viz` (figures), `sparse` (large graphs).

## Recipe: simulate, estimate, score

```python
import math

import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam
from slamkit.evaluation import Evaluator
from slamkit.motion import OdometryMotionModel
from slamkit.pipeline import SlamRunner
from slamkit.sensing import PointSensor, RangeBearingModel, SensingRange
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

motion = OdometryMotionModel(translation_noise=0.05, rotation_noise=0.05)
lidar = PointSensor(
    "lidar",
    RangeBearingModel(range_std=0.1, bearing_std=math.radians(1.0)),
    sensing_range=SensingRange(max_range=8.0),
)
world = LandmarkWorld.ring(10, radius=9.0)
controls = CircularPath(radius=6.0, steps_per_loop=40).odometry()
dataset = Simulator(world, motion, [lidar], np.random.default_rng(0)).run(controls)

slam = EkfSlam(motion, KnownCorrespondence(), initial_pose=dataset.initial_pose)
result = SlamRunner(slam, runtime_checks=False).run(dataset)

truth = dataset.ground_truth
assert truth is not None
print(Evaluator().evaluate(result, truth))
```

## Recipe: your own readings

Create a `PointObservation` from a sensor and a reading. Call `step` once per time step, with the motion since the last one and everything seen after it.

```python
from slamkit.core import LandmarkId
from slamkit.geometry import SE2
from slamkit.motion import Odometry
from slamkit.sensing import PointObservation, RangeBearing

slam = EkfSlam(motion, KnownCorrespondence())
estimate = slam.step(
    Odometry(dx=0.5, dy=0.0, dtheta=0.1),
    [
        PointObservation(lidar, RangeBearing(3.0, 0.4), tag=LandmarkId(12)),
        PointObservation(lidar, RangeBearing(5.1, -0.2), tag=LandmarkId(4)),
    ],
)
pose = SE2.of(estimate.pose)
print(f"{pose.x:.2f} {pose.y:.2f} {pose.theta:.2f}", sorted(estimate.landmarks))
```

```text
0.50 0.00 0.10 [4, 12]
```

## Recipe: no landmark identities

```python
from slamkit.association import NearestNeighbor
from slamkit.estimation import (
    Confirmation,
    GraphSlam,
    MahalanobisMerging,
    ManagerSequence,
    UnseenPruning,
)
from slamkit.estimation.graph import LevenbergMarquardt

graph = GraphSlam(
    motion,
    NearestNeighbor(),
    optimize_every=20,
    interim_optimizer=LevenbergMarquardt(max_iterations=1),
    map_manager=ManagerSequence(
        MahalanobisMerging(confidence=0.99), Confirmation(), UnseenPruning()
    ),
)
result = SlamRunner(graph, runtime_checks=False).run(dataset)
print(Evaluator(match_radius=1.5).evaluate(result, truth))
```

For FastSLAM, pass `gating=SharedDrift()` and, for version 1.0, `proposal=LateMotionProposal()`, both from `slamkit.estimation.particle`.

## Choosing

**Estimator**

| Choose        | When                                                                                             |
| ------------- | ------------------------------------------------------------------------------------------------ |
| `EkfSlam`     | First try, and whenever speed matters                                                            |
| `GraphSlam`   | The whole trajectory is wanted, or accuracy matters more than time, or there are no identities   |
| `GraphSlam(..., Isam2())` | The same, and every step counts: it updates the last solution instead of solving again. From `slamkit.estimation.graph` |
| `IteratedEkfSlam` | A reading is precise and the prediction is not. Otherwise it is close to the EKF, and with range-only sensors worse |
| `UkfSlam`     | A model has no Jacobians yet. Otherwise it is slower than the EKF and rarely better              |
| `FastSlam`    | Several hypotheses about the correspondence are wanted. Pass `ObservationProposal()` for 2.0     |

**Associator**

| Choose                  | When                                                                                  |
| ----------------------- | ------------------------------------------------------------------------------------- |
| `KnownCorrespondence()` | Readings carry a `tag`: barcodes, fiducials, simulation                               |
| `NearestNeighbor()`     | No tags, and landmarks are far apart compared with the uncertainty of the pose        |
| `JointCompatibility()`  | No tags, and landmarks are close together. Slower with many readings per step         |

**Map manager:** none with tags. Without tags, the sequence in the recipe above.

**In 3D** use `OdometryMotionModel3`, and `RangeBearingElevationModel`, `CartesianModel3`, `DirectionModel` or `RangeModel3`. The estimators and associators are the same.

## Common mistakes

- **Reading `estimate.pose.x`.** Estimates are general poses. Use `SE2.of(pose)`, `SE3.of(pose)`, `Point2.of(point)`. `pose.position.distance_to(...)` works without.
- **Reusing an estimator for a second run.** It keeps its belief. Make a new one.
- **Variances instead of standard deviations, or degrees instead of radians.** Models take standard deviations; all angles are radians.
- **`KnownCorrespondence` with untagged readings.** They are all dropped, and the map stays empty.
- **Scoring without identities by id.** Use `Evaluator(match_radius=...)` when the estimator made up its own ids.
- **`GraphSlam` with `optimize_every` above 1, no tags and no `interim_optimizer`.** It then creates many duplicate landmarks.
- **`optimize_every=0` without calling `slam.optimize()`.** The result is dead reckoning.
- **`optimize_every=0` with a merging map manager.** The graph is then not solved between merges, and the manager works with outdated positions.
- **Expecting a covariance from `GraphSlam`.** Set `report_covariance=True`; only estimates made right after an optimisation have it. The same goes for `GraphSource(slam, covariances=True)` in figures.
- **Range-only sensors with the default initialiser.** Their landmarks never get in. Pass `initializer=TrilateratingInitializer()`.
- **Bearing-only or range-only sensors without tags.** A landmark that is not in the map yet cannot be recognised, so it never gets in.
- **A pruner without `Confirmation`.** No landmark is ever confirmed, and good ones get removed.
- **Judging by one seed.** Use the [benchmark](../../docs/guides/benchmarking.md).

## More

- [Getting started](../../docs/getting-started.md): how to read the output
- [Concepts](../../docs/index.md#concepts): the ideas, with code
- [Extending](../../docs/guides/extending.md): your own sensor, motion model, associator or estimator
- [Visualization](../../docs/guides/visualization.md) and [Datasets](../../docs/guides/datasets.md)
- [Results](../../docs/results/index.md) and [Roadmap](../../docs/roadmap.md): what works badly, and what is missing
