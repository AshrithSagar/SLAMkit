# Data association

**In short.** A lidar reports "something, 4 m away, to the left". Which landmark was that, or is it a new one? The associator decides by comparing how far each reading is from what each landmark would have given, measured in units of the uncertainty. A wrong answer is the most common way for SLAM to fail, and no estimator here can take a match back later.

## Three answers

For every reading an associator returns one of these:

- `Matched(id)`: it is this landmark.
- `NewLandmark(id)`: it is one we have not seen; call it this.
- `Unassociated(reason)`: do not use it.

The third is for readings too close to a landmark to be a new one, and too far to be sure of. Losing a reading costs little. A wrong match costs a lot.

## Distance in units of uncertainty

A reading 50 cm off is a bad match if the robot knows where it is to 5 cm, and a good one if it knows to 1 m. So the innovation $\nu = z \ominus \hat z$ is weighed by its covariance:

$$
d^2 = \nu^\top S^{-1} \nu, \qquad S = H \Sigma H^\top + R
$$

$\Sigma$ is the joint covariance of pose and landmark, $H$ the Jacobian of the reading, $R$ the sensor's noise. If the match is right, $d^2$ follows a χ² distribution with as many degrees of freedom as the reading has components.

```python
import numpy as np

from slamkit.association import KnownCorrespondence, NearestNeighbor
from slamkit.estimation import EkfSlam
from slamkit.motion import OdometryMotionModel
from slamkit.probability import ChiSquare
from slamkit.sensing import PointSensor, RangeBearingModel
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

motion = OdometryMotionModel()
lidar = PointSensor("lidar", RangeBearingModel(range_std=0.1, bearing_std=0.02))
world = LandmarkWorld.ring(8, radius=9.0)
path = CircularPath(radius=6.0, steps_per_loop=40)
dataset = Simulator(world, motion, [lidar], np.random.default_rng(1)).run(
    path.odometry()
)

slam = EkfSlam(motion, KnownCorrespondence())
*before, last = dataset
for step in before:
    slam.step(step.control, step.observations)
slam.predict(last.control)

reading = last.observations[0]
print("reading of landmark", reading.tag)
for landmark in sorted(slam.landmark_ids()):
    print(landmark, f"{slam.innovation(reading, landmark).mahalanobis_squared():.1f}")
print(f"gate: {ChiSquare.quantile(0.99, dof=2):.1f}")
```

```text
reading of landmark 7
0 609.2
1 2429.3
2 5713.2
3 10919.6
4 7339.1
5 3065.9
6 674.8
7 0.6
gate: 9.2
```

`GatingAssociator`, the base of the two associators below, has two gates. Both are given as probabilities, because the same distance means something else for a bearing than for a 3D point. A right match falls inside the `confidence` gate (99% by default) with that probability. A reading outside the `new_landmark_confidence` gate (99.99%) of _every_ landmark starts a new one. In between, it is dropped.

## The associators

| Associator            | Decides                                                                                                | Cost                                       |
| --------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------ |
| `KnownCorrespondence` | By the reading's `tag`. Untagged readings are dropped                                                  | None                                       |
| `NearestNeighbor`     | The closest pair first, then the next, each landmark once per batch                                    | Readings × landmarks                       |
| `JointCompatibility`  | The largest set of pairs that fit _together_ (JCBB, Neira and Tardós, 2001)                            | Exponential at worst, usually far less     |

Nearest neighbour looks at one pair at a time. If the robot is half a metre off, every reading may match the landmark next to the right one, and each match looks fine by itself. Joint compatibility also asks whether one pose error could explain all of them.

## The same associator for every estimator

An associator does not get the estimator, only an `AssociationContext`. It has two questions to answer: what does this reading say about that landmark (`linearize`), and how uncertain are the pose and these landmarks together (`covariance`)? Each backend answers from what it has:

| Backend   | `covariance` comes from                                                          |
| --------- | -------------------------------------------------------------------------------- |
| EKF, UKF  | The joint covariance, cut to size                                                |
| FastSLAM  | One small covariance per landmark. Each particle associates with its own map     |
| GraphSLAM | The inverse of the information matrix, at the current values                     |

## Without tags, some settings matter

Gates are only as good as the uncertainty they are made from. Two estimators can leave some of it out, which does no harm with tags, and a lot without:

- **GraphSLAM** with `optimize_every` above 1 associates from a stale pose. Give it an `interim_optimizer`.
- **FastSLAM 1.0** samples its pose before it associates. Use `LateMotionProposal()`, which does it the other way round.
- **Either FastSLAM** can count the spread of its particles as well, with `gating=SharedDrift()`.

```python
from slamkit.estimation import FastSlam, GraphSlam
from slamkit.estimation.graph import LevenbergMarquardt
from slamkit.estimation.particle import LateMotionProposal, SharedDrift

graph = GraphSlam(
    motion,
    NearestNeighbor(),
    optimize_every=20,
    interim_optimizer=LevenbergMarquardt(max_iterations=1),
)
particles = FastSlam(
    motion,
    NearestNeighbor(),
    np.random.default_rng(0),
    proposal=LateMotionProposal(),
    gating=SharedDrift(),
)
```

This helps GraphSLAM a lot. It gives FastSLAM fewer duplicate landmarks, but not a better trajectory. [The results](../results/data-association.md) have the numbers.

**See also:** decisions [7](../decisions/0007-associate-with-the-uncertainty-there-is.md) and [12](../decisions/0012-one-association-context-for-every-backend.md). **Next:** [Landmark initialisation](landmark-initialisation.md).
