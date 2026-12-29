# Manifolds, ⊕ and ⊖

**In short.** Poses, headings and bearings are not vectors: 179° and −179° are two degrees apart, not 358. SLAMkit gives every value two operations, "move a little" (⊕) and "how far apart" (⊖), and writes all estimators in terms of them. Nothing outside the value types has to know about angles.

## The two operations

Close to any point, a curved space looks flat. A step in that flat space is an ordinary vector $\delta$, the _tangent vector_. For values $x$ and $y$ of the same type,

$$
y = x \oplus \delta \quad\Longleftrightarrow\quad \delta = y \ominus x
$$

In the library they are the two methods of `Manifold`, together with the number of components of $\delta$:

```python
import math

from slamkit.core import BodyFrame, Vector, WorldFrame
from slamkit.geometry import SE2
from slamkit.sensing import Bearing

almost_pi, just_past = Bearing(math.radians(179.0)), Bearing(math.radians(-179.0))
difference = just_past.ominus(almost_pi)[0]
print(f"{math.degrees(difference):.1f}°")

pose = SE2[WorldFrame, BodyFrame](1.0, 2.0, math.pi / 2)
moved = pose.oplus(Vector([1.0, 0.0, 0.0]))  # one metre forward
print(moved.x, moved.y, pose.DOF)
print(moved.ominus(pose).round(6))
```

```text
2.0°
1.0 3.0 3
[1. 0. 0.]
```

The robot faces along the y axis, so one metre "forward" changes y. That is a convention: a step is expressed in the robot's own frame. For a pose $T$,

$$
T \oplus \delta = T \cdot \mathrm{Exp}(\delta), \qquad \delta = (\rho, \varphi)
$$

with translation first, then rotation. The covariance of a pose is in the same frame and order. `SE2` and `SE3` follow [Solà et al., "A micro Lie theory"](https://arxiv.org/abs/1812.01537).

## What is a manifold here

| Value                                           | `DOF`     | What is curved about it                          |
| ----------------------------------------------- | --------- | ------------------------------------------------ |
| `Point2`, `Point3`                              | 2, 3      | Nothing                                          |
| `SE2`, `SE3`                                    | 3, 6      | Rotation, and how it couples with translation    |
| `SO3`                                           | 3         | Rotation                                         |
| `RelativePosition`, `RelativePosition3`         | 2, 3      | Nothing                                          |
| `Bearing`, `RangeBearing`, `RangeBearingElevation` | 1, 2, 3 | The bearing wraps around                         |
| `Direction`                                     | 2         | It is a point on a sphere                        |

Measurements are on the list too. The difference between a reading and its prediction, the _innovation_, is `z.ominus(predicted)`, and the wrap-around is dealt with there.

## What it saves

These are all the same code for a pose, a point or a reading, in 2D and in 3D:

- **Kalman correction:** `pose.oplus(K @ innovation)`
- **Gauss-Newton step:** `value.oplus(solution)`
- **Noise:** `pose.oplus(sample)`
- **Averages:** `ManifoldMean` moves a guess until the steps to all values cancel out.
- **Derivatives:** a Jacobian says how the output's tangent vector changes with the input's.

The last one can be written once for any pair of types. `NumericalJacobian` nudges the input along each axis and measures the output:

```python
from slamkit.geometry import NumericalJacobian

extrinsic = SE2[BodyFrame, BodyFrame](0.5, 0.0, 0.3)
numerical = NumericalJacobian()(lambda x: x @ extrinsic, pose)
analytic = extrinsic.inverse().adjoint()
print(abs(numerical - analytic).max() < 1e-8)
```

```text
True
```

The tests check every analytic Jacobian in the library this way. It is also the quickest way to try a new model before working out its derivative.

## One subtlety

In the plane, all tangent spaces of a measurement have the same axes, so differences can be averaged. On a sphere they do not. A UKF averages many differences, so `Measurement` has a second method, `residual`, which expresses them all in the axes of the reading. Only `Direction` needs its own version.

**See also:** [decision 9](../decisions/0009-everything-is-a-manifold.md) for the reasons. **Next:** [Frames and spaces](frames-and-spaces.md).
