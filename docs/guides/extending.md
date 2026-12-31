# Extending

Every part that can vary is an abstract class. Write a subclass and pass it in; nothing else has to change.

| To add…                   | Implement                                                                                                                                                               | Then these work with it                                          |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| a point sensor            | `InvertiblePointMeasurementModel[S, M]`, or `PointMeasurementModel[S, M]` if one reading does not fix the landmark; and a `Measurement` for the reading                  | every estimator, association, initialisation, simulation         |
| a motion model            | `MotionModel[S, C]`: `increment`, `increment_covariance`                                                                                                                | every estimator, simulation                                      |
| an associator             | `DataAssociator.associate`                                                                                                                                              | every estimator                                                  |
| a map manager             | `MapManager.manage`                                                                                                                                                     | every estimator                                                  |
| a landmark initialiser    | `LandmarkInitializer.initialize`                                                                                                                                        | every estimator                                                  |
| a Gaussian filter variant | `Linearizer`, for a cubature filter, say                                                                                                                                | `GaussianSlam`                                                   |
| a particle filter variant | `PoseProposal`, `ParticleGating`, `Resampler` (or `PositionalResampler`, if it only picks positions)                                                                    | `FastSlam`                                                       |
| an optimiser or solver    | `Optimizer`, `LinearSolver`, `Damping`                                                                                                                                  | `GraphSlam`                                                      |
| a robust loss             | `RobustLoss`: cost and weight                                                                                                                                           | the filters and `GraphSlam`                                      |
| a start for pose graphs   | `PoseInitializer.initialize`                                                                                                                                            | optimisers, the g2o reader                                       |
| a factor                  | `Factor.evaluate`: residual and Jacobians, before weighting                                                                                                             | whitening, optimisers, `GraphSlam`                               |
| an estimator              | `SlamEstimator[S, C]`, usually with `MapHypothesis[S, A]`                                                                                                               | sensors, motion, association, initialisation, runner, evaluation |
| a dataset                 | `DatasetLoader[S, C].load`                                                                                                                                              | every estimator, evaluation                                      |
| a figure                  | see [Visualization](visualization.md#your-own)                                                                                                                          |                                                                  |

Sensors and motion models also mix in `InPlane` or `InSpace`, which says where they live.

## A sensor

Take a stereo camera in the plane. It reports the column in which it sees a point, and the disparity between its two images. A point $(x, y)$ in the sensor's frame, x pointing forward, gives

$$
u = f \frac{y}{x}, \qquad d = f \frac{b}{x}
$$

with the focal length $f$ in pixels and the distance $b$ between the lenses.

**First the reading.** Both numbers are ordinary, so `Measurement` provides ⊕ and ⊖. Were one of them an angle, `ominus` would have to wrap it.

```python
from dataclasses import dataclass
from typing import ClassVar, Self

from slamkit.core import Matrix, Planar, SensorFrame, Vector
from slamkit.geometry import InPlane, NumericalJacobian, Point, Point2
from slamkit.probability import Covariance
from slamkit.sensing import InvertiblePointMeasurementModel, Measurement


@dataclass(frozen=True, slots=True)
class Disparity(Measurement["Disparity"]):
    column: float
    disparity: float

    DOF: ClassVar[int] = 2

    def to_vector(self) -> Vector:
        return Vector([self.column, self.disparity])

    @classmethod
    def from_vector(cls, vector: Vector) -> Self:
        return cls(float(vector[0]), float(vector[1]))
```

**Then the model.** It works in the sensor's frame only. Where the camera is mounted and where the robot is do not concern it.

```python
class StereoModel(InPlane, InvertiblePointMeasurementModel[Planar, Disparity]):
    def __init__(self, focal: float, baseline: float, pixel_std: float) -> None:
        super().__init__(Covariance.diagonal(pixel_std, pixel_std))
        self._focal = focal
        self._baseline = baseline

    def project(self, point: Point[Planar, SensorFrame]) -> Disparity:
        p = Point2.of(point)
        return Disparity(self._focal * p.y / p.x, self._focal * self._baseline / p.x)

    def project_jacobian(self, point: Point[Planar, SensorFrame]) -> Matrix:
        p, f = Point2.of(point), self._focal
        return Matrix(
            [[-f * p.y / p.x**2, f / p.x], [-f * self._baseline / p.x**2, 0.0]]
        )

    def unproject(self, measurement: Disparity) -> Point2[SensorFrame]:
        scale = self._baseline / measurement.disparity
        return Point2[SensorFrame](self._focal * scale, measurement.column * scale)

    def unproject_jacobian(self, measurement: Disparity) -> Matrix:
        d = measurement.disparity
        scale = self._baseline / d
        return Matrix(
            [
                [0.0, -self._focal * scale / d],
                [scale, -measurement.column * scale / d],
            ]
        )
```

**Check the Jacobians** against numerical ones. The mistake you find here would otherwise look like a badly tuned filter.

```python
model = StereoModel(focal=400.0, baseline=0.2, pixel_std=0.5)
point = Point2[SensorFrame](5.0, 1.5)
reading = model.project(point)
numerical = NumericalJacobian()

assert abs(numerical(model.project, point) - model.project_jacobian(point)).max() < 1e-5
assert (
    abs(numerical(model.unproject, reading) - model.unproject_jacobian(reading)).max()
    < 1e-5
)
assert model.unproject(reading).distance_to(point) < 1e-9
```

**Use it.** A point behind the camera has no column, so the field of view has to stay below 180°.

```python
import math

import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam
from slamkit.evaluation import Evaluator
from slamkit.motion import OdometryMotionModel
from slamkit.pipeline import SlamRunner
from slamkit.sensing import PointSensor, SensingRange
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

camera = PointSensor(
    "stereo",
    model,
    sensing_range=SensingRange(max_range=12.0, field_of_view=math.radians(120.0)),
)
world = LandmarkWorld.ring(10, radius=9.0)
path = CircularPath(radius=6.0, steps_per_loop=40)
dataset = Simulator(
    world, OdometryMotionModel(), [camera], np.random.default_rng(0)
).run(path.odometry())

result = SlamRunner(EkfSlam(OdometryMotionModel(), KnownCorrespondence())).run(dataset)
truth = dataset.ground_truth
assert truth is not None
print(Evaluator().evaluate(result, truth))
```

```text
ATE  0.200 m | heading  2.05° | final  0.053 m | map RMSE  0.252 m (10/10 matched, 10 estimated) | NEES    2.6
```

A sensor that gives no distance, only a direction, derives from `PointMeasurementModel`. It leaves out the two `unproject` methods and implements `direction` instead. A sensor that gives a distance but no direction does not fit yet: `direction` is required, because delayed initialisation needs a ray.

## A motion model

A robot with two driven wheels that counts how far each has turned. It moves along an arc:

```python
from slamkit.core import BodyFrame
from slamkit.geometry import SE2
from slamkit.motion import Control, MotionModel


@dataclass(frozen=True, slots=True)
class WheelTravel(Control):
    left: float
    right: float


class DifferentialDrive(InPlane, MotionModel[Planar, WheelTravel]):
    def __init__(self, axle: float, slip: float = 0.03, floor: float = 1e-3) -> None:
        self._slip = slip
        self._floor = floor
        # From (left, right) to (forward, sideways, turn).
        self._wheels = Matrix([[0.5, 0.5], [0.0, 0.0], [-1.0 / axle, 1.0 / axle]])

    def increment(self, control: WheelTravel) -> SE2[BodyFrame, BodyFrame]:
        return SE2[BodyFrame, BodyFrame].exp(self._tangent(control))

    def increment_covariance(self, control: WheelTravel) -> Matrix:
        slip = Covariance.diagonal(
            self._slip * abs(control.left), self._slip * abs(control.right)
        )
        # The noise acts in the frame the robot arrives in; J_r takes it there.
        jacobian = SE2.right_jacobian(self._tangent(control)) @ self._wheels
        covariance = Covariance.propagate(Matrix(jacobian), slip)
        return Matrix(covariance + self._floor**2 * np.eye(3))

    def _tangent(self, control: WheelTravel) -> Vector:
        return Vector(self._wheels @ np.array([control.left, control.right]))


drive = DifferentialDrive(axle=0.4)
print(drive.increment(WheelTravel(left=0.9, right=1.1)).to_vector().round(3))
```

```text
[0.959 0.245 0.5  ]
```

The `floor` matters: a covariance with a zero in it cannot be inverted, and GraphSLAM has to.

## An associator

An associator gets a batch of readings and an `AssociationContext`, and returns one answer per reading. It can also wrap another one. This one keeps the map as it is, so that the robot only finds its place in it:

```python
from collections.abc import Sequence

from slamkit.association import (
    Association,
    AssociationContext,
    DataAssociator,
    Matched,
    NearestNeighbor,
    Unassociated,
)
from slamkit.core import Space
from slamkit.estimation import PriorMap
from slamkit.sensing import Observation


class OnlyKnown(DataAssociator):
    """Uses readings of landmarks that are in the map, and drops all others."""

    def __init__(self, associator: DataAssociator) -> None:
        self._associator = associator

    def associate[S: Space](
        self, observations: Sequence[Observation[S]], context: AssociationContext[S]
    ) -> list[Association]:
        mapped = set(context.landmark_ids())
        return [
            association
            if isinstance(association, Matched) and association.landmark_id in mapped
            else Unassociated("not in the map")
            for association in self._associator.associate(observations, context)
        ]


localizer = EkfSlam(
    OdometryMotionModel(),
    OnlyKnown(NearestNeighbor()),
    prior_map=PriorMap.surveyed(world.landmarks, Covariance.diagonal(0.02, 0.02)),
)
print(Evaluator().evaluate(SlamRunner(localizer).run(dataset), truth))
```

```text
ATE  0.088 m | heading  0.65° | final  0.013 m | map RMSE  0.018 m (10/10 matched, 10 estimated) | NEES    0.7
```

Do not store anything about the map in an associator. One instance serves all particles of a particle filter.

## An estimator

The smallest one ignores its sensors:

```python
from slamkit.estimation import SlamEstimate, SlamEstimator


class DeadReckoning[S: Space, C: Control](SlamEstimator[S, C]):
    def __init__(self, motion_model: MotionModel[S, C]) -> None:
        self._motion_model = motion_model
        self._estimate = SlamEstimate[S](motion_model.geometry.identity())

    def predict(self, control: C) -> None:
        pose = self._motion_model.predict(self._estimate.pose, control)
        self._estimate = SlamEstimate(pose)

    def update(self, observations: Sequence[Observation[S]]) -> None:
        pass

    def estimate(self) -> SlamEstimate[S]:
        return self._estimate


result = SlamRunner(DeadReckoning(OdometryMotionModel())).run(dataset)
print(Evaluator().evaluate(result, truth))
```

```text
ATE  0.614 m | heading  2.83° | final  1.323 m | map RMSE    nan m (0/10 matched, 0 estimated) | NEES    nan
```

One that keeps a map should also be a `MapHypothesis`, or own several. Then `update` starts with `self.assimilate(observations, associator)`, which associates the readings, waits with landmarks that cannot be placed yet, and calls you for the rest. You provide:

| Group         | Members                                                                                                      |
| ------------- | ------------------------------------------------------------------------------------------------------------ |
| Association   | `landmark_ids`, `linearize`, `covariance`                                                                    |
| The pose      | `current_pose`, and `anchor`: how to refer back to this moment                                               |
| The map       | `landmark`, `update_landmark`, `add_landmark`, `add_known_landmark`                                          |
| Map managers  | `_unite` (merge two landmarks), `_drop` (remove one)                                                         |

An estimator that corrects past poses derives from `SmoothingSlamEstimator` and has a `trajectory`. The evaluator then scores that instead of the poses as first estimated. `GaussianSlam` in `src/slamkit/estimation/gaussian/gaussian_slam.py` is the shortest complete example.

## Before you send a change

The house rules, the checks and the commit style are in [AGENTS.md](https://github.com/AshrithSagar/SLAMkit/blob/main/AGENTS.md). They apply to people too.
