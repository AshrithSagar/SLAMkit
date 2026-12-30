# Motion

**In short.** A motion model says how far the robot moved in one step, seen from where it was, and how uncertain that is. That is two methods. Everything else that estimators need, such as the EKF's Jacobian or a random draw for a particle, follows from them and is written once.

## The model

$$
x_t = x_{t-1} \cdot \Delta(u_t) \cdot \mathrm{Exp}(w), \qquad w \sim \mathcal N(0, Q(u_t))
$$

$\Delta(u)$ is the _increment_: a small pose, from the robot's new frame to its old one. The noise $w$ is added on the right, so $Q$ is in the robot's new frame, like the pose covariance everywhere else.

```python
import numpy as np

from slamkit.core import BodyFrame, WorldFrame
from slamkit.geometry import SE2
from slamkit.motion import Odometry, OdometryMotionModel

motion = OdometryMotionModel(translation_noise=0.05, drift_per_meter=0.01)
control = Odometry(dx=1.0, dy=0.0, dtheta=0.2)

print(motion.increment(control).to_vector().round(3))  # Δ(u)
print(np.sqrt(np.diag(motion.increment_covariance(control))).round(3))  # from Q(u)
```

```text
[1.  0.  0.2]
[0.051 0.051 0.021]
```

## What follows from it

| Method      | Result                                                      | Used by              |
| ----------- | ----------------------------------------------------------- | -------------------- |
| `predict`   | $x \cdot \Delta$                                            | UKF, dead reckoning  |
| `linearize` | $F = \partial x_t / \partial x_{t-1} = \mathrm{Ad}(\Delta^{-1})$, and $Q$ | EKF, FastSLAM 2.0    |
| `sample`    | a random draw of $x_t$                                      | FastSLAM 1.0, simulator |
| `increment` | the measured relative pose between two graph nodes          | GraphSLAM            |

The Jacobian needs no derivation for a new model. If the old pose is off by $\delta$, the new one is off by

$$
\Delta^{-1} \cdot \mathrm{Exp}(\delta) \cdot \Delta = \mathrm{Exp}(\mathrm{Ad}(\Delta^{-1}) \delta)
$$

whatever $\Delta$ is. In code:

```python
from slamkit.geometry import NumericalJacobian

pose = SE2[WorldFrame, BodyFrame](3.0, -1.0, 0.7)
step = motion.linearize(pose, control)
numerical = NumericalJacobian()(lambda x: motion.predict(x, control), pose)
print(abs(step.wrt_pose - numerical).max() < 1e-8)
```

```text
True
```

## The models there are

| Model                  | Control                                  | Space  | Noise                                                                 |
| ---------------------- | ---------------------------------------- | ------ | --------------------------------------------------------------------- |
| `OdometryMotionModel`  | `Odometry`: forward, left, turn          | plane  | Grows with distance and turning angle                                 |
| `OdometryMotionModel3` | `Odometry3`: a relative `SE3`            | space  | The same, equal on all translation axes and on all rotation axes      |
| `UnicycleMotionModel`  | `VelocityCommand`: speed, turn rate, time | plane | Grows with speed and turn rate; the motion is an exact arc            |

The odometry models take four numbers. For a step of length $d$ that turns by $\Delta\theta$:

```text
σ_xy = translation_noise · d + floor
σ_θ  = rotation_noise · |Δθ| + drift_per_meter · d + floor
```

`drift_per_meter` matters most over long distances: a small error in heading moves everything that comes after. `floor` keeps $Q$ invertible when the robot stands still. The unicycle has one too, on speed and turn rate. The default is tiny; a real robot also turns a little when told to drive straight, and then it has to be larger.

`UnicycleMotionModel` can also carry out only a part of each command: `linear_scale` and `angular_scale`. Use them if the wheels always slip the same way. Noise cannot stand for that, because it averages out over many steps and a constant error does not.

The deviations apply per step and add up as independent errors. Cutting the same drive into more steps therefore makes the total error smaller, so tune the values for your step length.

## Your own

Subclass `MotionModel`, mix in `InPlane` or `InSpace`, and implement the two methods. [Extending](../guides/extending.md#a-motion-model) has a differential drive as an example.

**See also:** [decision 10](../decisions/0010-motion-models-are-body-frame-increments.md). **Next:** [Sensing](sensing.md).
