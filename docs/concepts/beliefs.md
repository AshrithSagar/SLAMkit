# The three beliefs

**In short.** An estimator is a way of storing what is known about the robot and the map. A Kalman filter stores one Gaussian, a particle filter many guesses, and a graph everything that ever happened. This choice decides what an estimator is good at, what it costs and how it fails.

## Overview

|                                 | EKF, UKF                          | FastSLAM 1.0, 2.0                                | GraphSLAM                                  |
| ------------------------------- | --------------------------------- | ------------------------------------------------ | ------------------------------------------ |
| Stores                          | Current pose, landmarks, one covariance | Particles: a pose, a weight and a map each | Every pose, landmark and reading           |
| Corrects past poses             | no                                | no                                               | yes                                        |
| Revises its linearisation       | no (iterated EKF: within a reading) | no                                               | at every optimisation                      |
| Holds several explanations      | no                                | yes, one per particle                            | no                                         |
| Cost of an update               | Grows with landmarks², whatever the length of the run | Particles × what one costs   | Grows with the length of the run; with iSAM2, with how much changes |
| Pose covariance in the estimate | yes                               | From the spread of the particles                 | With `report_covariance=True`, after an optimisation |

Let us give all three the same data:

```python
import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam, FastSlam, GraphSlam
from slamkit.motion import OdometryMotionModel
from slamkit.pipeline import SlamRunner
from slamkit.sensing import PointSensor, RangeBearingModel, SensingRange
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

rng = np.random.default_rng(1)
motion = OdometryMotionModel()
lidar = PointSensor(
    "lidar", RangeBearingModel(0.1, 0.02), sensing_range=SensingRange(max_range=6.0)
)
path = CircularPath(radius=6.0, steps_per_loop=40)
dataset = Simulator(LandmarkWorld.ring(8, radius=9.0), motion, [lidar], rng).run(
    path.odometry()
)
associator = KnownCorrespondence()
```

## One Gaussian: EKF and UKF

The state is the pose and all landmarks, $s = (x, l_1, \dots, l_n)$, with a mean and one joint covariance $\Sigma$. The blocks off the diagonal of $\Sigma$ say how errors go together. They are what lets one reading correct everything:

$$
K = \Sigma H^\top (H \Sigma H^\top + R)^{-1}, \qquad s \leftarrow s \oplus K\nu, \qquad \Sigma \leftarrow (I - KH) \Sigma (I - KH)^\top + K R K^\top
$$

```python
ekf = EkfSlam(motion, associator)
SlamRunner(ekf, runtime_checks=False).run(dataset)

covariance = ekf.state.covariance
deviations = np.sqrt(np.diag(covariance))
correlation = covariance / np.outer(deviations, deviations)
print(covariance.shape)  # 3 for the pose, 2 for each landmark
print(f"strongest pose-landmark correlation: {abs(correlation[:3, 3:]).max():.2f}")
```

```text
(13, 13)
strongest pose-landmark correlation: 0.96
```

The equations need linear models. **The EKF** takes the derivative at the mean. **The UKF** sends a few points spread over the current uncertainty through the model and fits a line to what comes out. What the line misses is added to the noise. **The iterated EKF** takes the derivative at the mean, looks where the reading would move it, and takes the derivative again there, until the two agree. This one choice is the `Linearizer`; the rest of the filters is the same code.

A filter linearises each reading at the estimate it had at the time. If that was off, the mistake stays, and the filter is surer than it should be. Iterating repairs what the reading itself reveals, but nothing that only later readings do:

```python
from slamkit.estimation import IteratedEkfSlam

iterated = IteratedEkfSlam(motion, associator)
SlamRunner(iterated, runtime_checks=False).run(dataset)
apart = ekf.state.pose.position.distance_to(iterated.state.pose.position)
print(f"the two filters end {100 * apart:.0f} cm apart")
```

```text
the two filters end 12 cm apart
```

## Many guesses: FastSLAM

If the trajectory were known, the landmarks would be independent of each other, and each could have its own small Kalman filter. So FastSLAM guesses trajectories. Every particle is one guess, with a map that takes its guess for granted. Particles that explain the readings well get more weight, and now and then the bad ones are replaced by copies of the good ones.

```python
fast = FastSlam(motion, associator, np.random.default_rng(1), num_particles=30)
SlamRunner(fast, runtime_checks=False).run(dataset)

print(len(fast.particles), "particles, worth", round(fast.effective_sample_size()))
print(len(fast.particles[0].landmarks), "landmarks in the first one")
```

```text
30 particles, worth 30
5 landmarks in the first one
```

**FastSLAM 1.0** guesses the next pose from the motion model alone. If the sensor is much better than the odometry, nearly all guesses are bad. **FastSLAM 2.0** looks at the readings first. The `PoseProposal` is the only difference: `MotionProposal()` or `ObservationProposal()`.

The weakness is _depletion_. After enough copying, all particles descend from one ancestor. They then agree about the past, right or wrong, and their spread says little about the real error. The very large NEES values in the [results](../results/index.md) are typical of that. The estimate is the pose and map of the heaviest particle, so it can jump when another takes over.

Which particles are copied is up to the `Resampler`. All of them copy a particle in proportion to its weight on average, and differ in how much is left to chance:

| Resampler              | Draws                                                                   |
| ---------------------- | ----------------------------------------------------------------------- |
| `MultinomialResampler` | Each particle on its own. The most chance of all                        |
| `StratifiedResampler`  | One from each of N equal parts of the total weight                      |
| `SystematicResampler`  | N evenly spaced positions with one random offset. The default           |
| `ResidualResampler`    | The whole copies for certain, and only what is left over at random      |

Less chance means that fewer good particles are lost for no reason. It does not cure depletion: a particle with a low weight still goes.

## Everything: GraphSLAM

The graph has a node for each pose and each landmark. Each control and each reading is a _factor_ between two nodes, which says where they should be relative to each other. The estimate is the arrangement that violates all of them least:

$$
\min_{x_{0:t}, m}  \tfrac12 \sum_f \lVert r_f(x, m) \rVert^2_{\Sigma_f}
$$

```python
graph = GraphSlam(motion, associator, optimize_every=0)  # optimise by hand
SlamRunner(graph, runtime_checks=False).run(dataset)

outcome = graph.optimize()
print(len(graph.trajectory()), "poses")
print(f"error {outcome.initial_error:.0f} -> {outcome.final_error:.0f}")
print("iterations:", outcome.iterations)
```

```text
41 poses
error 192 -> 36
iterations: 5
```

Every iteration takes new derivatives at the current estimate, so early mistakes in linearising are repaired. The price is that the problem grows with time. By default the whole graph is solved again each time, and `optimize_every` says how often.

**iSAM2** reuses the last solution. When a reading comes in, only the variables it concerns are worked out again, and a factor gets new derivatives only when its variables have moved:

```python
from slamkit.estimation.graph import Isam2

incremental = GraphSlam(motion, associator, Isam2())
SlamRunner(incremental, runtime_checks=False).run(dataset)

print(f"error {incremental.graph.error(incremental.values):.1f}")
print(f"solved as a whole: {outcome.final_error:.1f}")
```

```text
error 36.0
solved as a whole: 36.0
```

It holds the linearised graph as a _Bayes tree_. Exploring changes only the top of the tree. Closing a loop changes much of it, and then an update costs as much as a whole solution. On a simulated path of 460 steps past 250 landmarks the median update took 4 ms and the longest 0.4 s, where solving the final graph once took 2 s. The tree also answers what an associator asks about uncertainty, without inverting the whole system. [Decision 19](../decisions/0019-a-smoother-remembers-an-optimizer-does-not.md) has more.

Without iSAM2, the `Optimizer` is the strategy. The derivatives are only right nearby, and the optimisers differ in how they keep a step from going too far:

| Optimiser            | A step                                                                                                     |
| -------------------- | ---------------------------------------------------------------------------------------------------------- |
| `GaussNewton`        | Goes straight to where the linearised problem is solved. Can overshoot                                     |
| `LevenbergMarquardt` | Adds damping until the error falls. The default. `Damping` says how it is spread over the variables        |
| `Dogleg`             | Is as long as the linearisation has earned trust for. Solves once per iteration, however often it tries again |

So is the `LinearSolver` in it. All of them find the same step:

| Solver         | How                                                  | For                                                        |
| -------------- | ---------------------------------------------------- | ---------------------------------------------------------- |
| `DenseSolver`  | Everything at once. The default                      | A few hundred variables                                    |
| `SparseSolver` | Only the entries that are not zero. Needs SciPy      | Graphs with thousands of poses                             |
| `SchurSolver`  | The poses first, then each landmark on its own       | Many landmarks and few poses, as in bundle adjustment      |

Choose by memory and by the size of the map, not for speed on a small one: nearly all the time goes into derivatives, whatever the solver.

## Is it sure of the right thing?

An estimate is _consistent_ if its errors are as large as its covariance says. The measure is the NEES, $e^\top P^{-1} e$, with the error $e$ of the pose and its covariance $P$. Over many runs it should average 3 in the plane and 6 in space. Above that, the estimator is over-confident, which is worse than being inaccurate: association relies on the covariance, so it goes wrong next.

## Which one?

- **Start with the EKF.** It is the fastest here and does well when landmarks can be told apart.
- **GraphSLAM** when you need the whole trajectory, when linearisation errors matter, or when association is hard. In our 2D benchmark it had the lowest average error in every scenario, with a lidar and with a bearing-only camera.
- **The iterated EKF** ends each update at the most likely state, which pays when a reading is precise and the prediction is not. Otherwise it is close to the EKF: over ten short simulated runs with tags the median path error was 0.31 m instead of 0.37 m in the plane, and 0.47 m instead of 0.44 m in space. With range-only sensors it did worse, at 0.51 m instead of 0.40 m over twenty runs.
- **The UKF** needs no Jacobians. In our benchmarks it was as accurate as the EKF with tags and several times slower. Without tags it diverged on one 2D seed of ten.
- **FastSLAM** can hold several explanations at once, one per particle. In our benchmarks, with 20 particles, it was less accurate than the EKF and GraphSLAM, with and without tags.

The benchmarks are small simulated worlds. [Run your own](../guides/benchmarking.md) before you decide.

**See also:** decisions [1](../decisions/0001-cut-along-concepts-not-algorithms.md) and [13](../decisions/0013-the-linearizer-separates-ekf-and-ukf.md).
