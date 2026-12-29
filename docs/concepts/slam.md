# What SLAM is

**In short.** A robot moves through a place it has no map of. It has to find out where it is and what is around it, both at once, from odometry that drifts and readings that are noisy. The variants of SLAM ask the same question and use the same models of the robot and its sensors. They differ in how they store the answer.

## The problem

Two things are unknown: the robot's poses $x_0, x_1, \dots, x_t$, and the map $m$, here a set of landmarks $l_1, l_2, \dots$ that do not move. Two things are known: the controls $u$ (what the robot was told to do, or what its odometry says it did) and the readings $z$.

Each depends on the other. To place a landmark you need to know where you saw it from, and to know where you are you need landmarks. So their errors are linked, and SLAM is about keeping track of that link.

In terms of probability, we want

$$
p(x_{0:t}, m \mid u, z) \propto p(x_0) \prod_t p(x_t \mid x_{t-1}, u_t) \prod_i p(z_i \mid x_{t_i}, l_{j_i})
$$

Every factor is a part of the library:

| Factor                        | Question                                | In SLAMkit                                                       |
| ----------------------------- | --------------------------------------- | ---------------------------------------------------------------- |
| $p(x_t \mid x_{t-1}, u_t)$    | How does the robot move?                | [`MotionModel`](motion.md)                                       |
| $p(z_i \mid x_{t_i}, l_{j_i})$ | What does a sensor measure?             | [`PointMeasurementModel`, `PointSensor`](sensing.md)             |
| the index $j_i$               | Which landmark was that?                | [`DataAssociator`](data-association.md)                          |
| a new $l_j$                   | Where does a new landmark go?           | [`LandmarkInitializer`](landmark-initialisation.md)              |
| the set of landmarks          | Which of them stay in the map?          | [`MapManager`](map-management.md)                                |
| the left-hand side            | What do we believe, given all of it?    | [`SlamEstimator`](beliefs.md)                                    |

## One step

A step starts with a control and ends with an estimate:

```mermaid
flowchart LR
    U[control] --> P[predict]
    P --> A{associate}
    Z[readings] --> A
    A -- known landmark --> C[correct pose and map]
    A -- new landmark --> I[initialise it]
    A -- unclear --> D[drop the reading]
    C --> M[tidy the map]
    I --> M
    M --> E[estimate]
```

`SlamRunner` does this for a whole dataset. Without it, the loop is short:

```python
import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam
from slamkit.motion import OdometryMotionModel
from slamkit.sensing import PointSensor, RangeBearingModel
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

rng = np.random.default_rng(4)
motion = OdometryMotionModel()
lidar = PointSensor("lidar", RangeBearingModel(range_std=0.1, bearing_std=0.02))
path = CircularPath(radius=6.0, steps_per_loop=40)
dataset = Simulator(LandmarkWorld.ring(8, radius=9.0), motion, [lidar], rng).run(
    path.odometry()
)

slam = EkfSlam(motion, KnownCorrespondence())
for step in dataset:
    slam.predict(step.control)  # the pose moves, and gets less certain
    slam.update(step.observations)  # the readings pull it back

print(f"{len(slam.estimate().landmarks)} landmarks")
```

```text
8 landmarks
```

On a real robot, the two calls go wherever the data arrives.

## Closing a loop

With odometry alone the error only grows. New landmarks do not stop that, because they are placed from a pose that is already off. What helps is seeing an _old_ landmark again: it was placed when the error was small.

![An EKF one step before and five steps after closing a loop](../assets/loop-closure-light.png)

The pose is corrected, and so is every landmark whose error is correlated with it, whether it is in view or not. An estimator that did not keep track of the correlations, in one form or another, could not do this.

## What differs between variants

Only how the belief $p(x_{0:t}, m \mid u, z)$ is represented:

| Variant                    | Belief                                               | Past poses                           |
| -------------------------- | ---------------------------------------------------- | ------------------------------------ |
| EKF-SLAM, UKF-SLAM         | One Gaussian over the current pose and all landmarks | Forgotten                            |
| FastSLAM 1.0, FastSLAM 2.0 | Many guesses at the trajectory, each with its own map | Fixed once sampled                   |
| GraphSLAM                  | All poses, landmarks and readings, as a graph        | Kept, and corrected again and again  |

The first two are used as _filters_ here (online SLAM): they estimate where the robot is now. The last is a _smoother_ (full SLAM): it estimates where the robot has been all along. [The three beliefs](beliefs.md) has the details.

SLAMkit is built on this. Everything in the first table except the last row is written once and shared by all variants; [decision 1](../decisions/0001-cut-along-concepts-not-algorithms.md) says why.

**Next:** [Manifolds](manifolds.md), the arithmetic that all of this uses.
