# Sensing

**In short.** A sensor is split into three parts: how it measures (the model), where it is mounted (the extrinsic) and what it can see (the range). Only the first differs from sensor to sensor. Estimators never see which kind of reading they get, so a robot can carry any mix of sensors.

## From landmark to reading

A landmark is in the world frame, a reading is made in the sensor's frame. Two poses lead from one to the other, then the model takes over:

$$
\hat z = h\left(T_{BS}^{-1} T_{WB}^{-1} l\right)
$$

$T_{WB}$ is the robot's pose, $T_{BS}$ the mounting, and $h$ the measurement model.

```python
import math

import numpy as np

from slamkit.core import BodyFrame, LandmarkId, SensorFrame, WorldFrame
from slamkit.geometry import SE2, Point2
from slamkit.sensing import PointSensor, RangeBearingModel, SensingRange

lidar = PointSensor(
    "lidar",
    RangeBearingModel(range_std=0.1, bearing_std=math.radians(1.0)),
    extrinsic=SE2[BodyFrame, SensorFrame](0.3, 0.0, 0.0),  # 30 cm ahead of the centre
    sensing_range=SensingRange(max_range=8.0, field_of_view=math.radians(180.0)),
)

pose = SE2[WorldFrame, BodyFrame](1.0, 1.0, math.pi / 2)
landmark = Point2[WorldFrame](1.0, 5.3)

predicted = lidar.predict(pose, landmark)
print(predicted.measurement)  # ẑ = h(…)
print(predicted.wrt_pose.shape, predicted.wrt_landmark.shape)  # its Jacobians
```

```text
RangeBearing(range=4.0, bearing=0.0)
(2, 3) (2, 2)
```

`PointSensor` chains the Jacobians through both poses. A model only knows its own: how the reading changes when a point moves in the sensor's frame.

## The models there are

| Model                        | Reading                 | Space | One reading fixes the landmark |
| ---------------------------- | ----------------------- | ----- | ------------------------------ |
| `RangeBearingModel`          | `RangeBearing`          | plane | yes                            |
| `CartesianModel`             | `RelativePosition`      | plane | yes                            |
| `BearingModel`               | `Bearing`               | plane | no                             |
| `RangeModel`                 | `Range`                 | plane | no                             |
| `RangeBearingElevationModel` | `RangeBearingElevation` | space | yes                            |
| `CartesianModel3`            | `RelativePosition3`     | space | yes                            |
| `DirectionModel`             | `Direction`             | space | no                             |
| `RangeModel3`                | `Range`                 | space | no                             |

Where one reading is enough, the model is an `InvertiblePointMeasurementModel` and can run backwards, from reading to point. A camera cannot: it sees a direction and no distance. Nor can a radio beacon, which gives a distance and no direction. Landmarks seen only by one of these [have to wait](landmark-initialisation.md).

A bearing with an elevation is undefined straight up and down. If your sensor looks there, use a `Direction` or a `RelativePosition3`.

## Observations

A reading paired with its sensor is an `Observation`. This is what estimators get:

```python
rng = np.random.default_rng(0)
observation = lidar.observe(pose, landmark, tag=LandmarkId(7), rng=rng)
assert observation is not None  # None if the landmark is out of view

start = observation.initialize_landmark(pose)
assert start is not None  # None for a reading that does not fix the landmark
print(start.position)
print(observation.tag, observation.covers(pose, Point2[WorldFrame](1.0, 20.0)))
```

```text
Point2(x=1.0092516402670118, y=5.312562356513857)
7 False
```

| Method                | Answers                                                             | Asked by                         |
| --------------------- | ------------------------------------------------------------------- | -------------------------------- |
| `residual`            | How far is the reading from its prediction?                         | UKF                              |
| `linearize`           | The same, with Jacobians and noise                                  | EKF, FastSLAM, GraphSLAM         |
| `initialize_landmark` | Where would a new landmark be?                                      | Initialisers                     |
| `ray`                 | On which half-line is the landmark? `None` without a direction      | Triangulation                    |
| `sphere`              | On which sphere (or circle)? `None` without a distance              | Trilateration                    |
| `covers`              | Would the sensor have seen a landmark there?                        | `UnseenPruning`                  |

None of them mentions the type of the reading. An estimator that takes a list of `Observation[Planar]` therefore takes a lidar's and a camera's readings in one batch, without `Any` and without asking which is which.

`tag` is the identity of the landmark, if something outside the estimator knows it, such as a barcode. It is not part of the reading. Whether to use it is up to the [associator](data-association.md).

## Your own

A new model is a few small methods and works with every estimator. [Extending](../guides/extending.md#a-sensor) builds one step by step.

**See also:** [decision 11](../decisions/0011-observations-hide-their-measurement-type.md). **Next:** [Data association](data-association.md).
