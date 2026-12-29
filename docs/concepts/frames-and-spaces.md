# Frames and spaces as types

**In short.** The same landmark has different coordinates seen from the world, the robot and a sensor. SLAMkit puts the frame into the type of every point and pose, so that mixing them up is an error in your editor and not a wrong map. A second tag says whether a value lives in the plane or in space, so that one estimator serves both.

## Frames

There are three: `WorldFrame` is fixed, `BodyFrame` moves with the robot, `SensorFrame` is where a sensor is mounted. A point is in one frame. A pose leads from one to another: `SE2[To, From]` turns coordinates in `From` into coordinates in `To`.

```python
import math

from slamkit.core import BodyFrame, SensorFrame, WorldFrame
from slamkit.geometry import SE2, Point2

robot = SE2[WorldFrame, BodyFrame](4.0, 1.0, math.pi / 2)
mounting = SE2[BodyFrame, SensorFrame](0.3, 0.0, 0.0)
seen = Point2[SensorFrame](2.0, 0.0)

sensor = robot @ mounting  # SE2[WorldFrame, SensorFrame]
landmark = sensor.transform(seen)  # Point2[WorldFrame]
print(f"{landmark.x:.1f}, {landmark.y:.1f}")

# mounting @ robot        type error: the inner frames do not match
# robot.transform(seen)   type error: `seen` is not in the body frame
```

```text
4.0, 3.3
```

Read `A ← B` for `[A, B]`: in `[World, Body] @ [Body, Sensor]` the inner names must be equal, and they cancel.

The tags are empty classes. They exist for the type checker only and cost nothing at run time, but nothing stops you at run time either: run mypy or pyright on your code.

## Spaces

`Planar` and `Spatial` work the same way. The general types carry a space, and the concrete ones fill it in:

| General          | In the plane      | In space          |
| ---------------- | ----------------- | ----------------- |
| `Pose[S, To, From]` | `SE2[To, From]` | `SE3[To, From]`   |
| `Point[S, F]`    | `Point2[F]`       | `Point3[F]`       |

An estimator is written for any `S`. It takes its space from the motion model:

```python
from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam
from slamkit.motion import OdometryMotionModel, OdometryMotionModel3

planar = EkfSlam(OdometryMotionModel(), KnownCorrespondence())
spatial = EkfSlam(OdometryMotionModel3(), KnownCorrespondence())
print(planar.estimate().pose)
print(spatial.estimate().pose.DOF)
```

```text
SE2(x=0.0, y=0.0, theta=0.0)
6
```

Giving `planar` a reading from a 3D sensor is a type error.

Since the estimator only knows that its pose is planar, not that it is an `SE2`, its estimate is a `Pose[Planar, ...]`. That is enough for `position`, `distance_to` and `angle_to`. For the coordinates by name, use `of`. It always works, with no cast:

```python
pose = SE2.of(planar.estimate().pose)
print(pose.x, pose.y, pose.theta)
```

```text
0.0 0.0 0.0
```

## Arrays

Bare arrays carry no frame. They have a shape instead: `Vec3`, `Mat6` and so on, from [typingkit](https://github.com/AshrithSagar/typingkit). `Vec3(values)` tells the type checker the shape and also checks it at run time. `Vector` and `Matrix` are for sizes known only at run time, such as a covariance that grows with the map; only their number of dimensions is checked.

**See also:** decisions [2](../decisions/0002-frames-live-on-geometry-not-arrays.md) and [3](../decisions/0003-one-space-tag-for-2d-and-3d.md). **Next:** [Motion](motion.md).
