# 1. Cut along concepts, not algorithms

**Status:** accepted

## Context

The obvious way to write a SLAM library is one class per algorithm: an EKF-SLAM, a FastSLAM, a GraphSLAM. Each would then carry its own odometry model, its own range-bearing Jacobian and its own association step. The same derivative gets worked out three times, in three classes that can't share it, and comparing the algorithms means comparing three sets of unrelated details.

## Decision

The library is cut along the things every SLAM variant has in common: how the robot moves, what a sensor measures, which landmark was seen, how a new landmark enters the map. Each is written once. A named algorithm is a _composition_ of those parts, and the only thing it adds is how it represents its belief.

The first draft of SLAMkit already had this idea: a `MotionModel`, an `ObservationModel` and a `BeliefUpdate`, with an `EKFSlam` class that contained no maths of its own.

## What changed since that draft

| First draft                                                        | Now                                                                    | Why                                                                                                                                    |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `Protocol` interfaces, matched by shape                            | Abstract base classes                                                  | The bases carry shared behaviour: `MotionModel` derives prediction, sampling and Jacobians from one increment. A protocol can't do that. |
| `BeliefUpdate.correct(belief, model, observation)` with `Any` in it | `Observation` hides its own measurement type                           | One batch can mix a lidar and a camera, with no `Any` in the estimator.                                                                |
| Observations fixed at two dimensions                               | Any dimension                                                          | A bearing is one number, a 3D point is three.                                                                                          |
| Landmark ids stored in the measurement                             | A separate, optional `tag`                                             | Deciding which landmark was seen is a problem of its own, not part of the reading.                                                     |
| Landmarks had to be known up front                                 | `LandmarkInitializer`                                                  | Real robots don't start with a map.                                                                                                    |
| Sensor assumed to sit at the robot's origin                        | `PointSensor` takes an extrinsic                                       | Mounting a sensor off-centre is only one more transform.                                                                               |

## Consequences

- A new sensor or motion model works with every estimator straight away.
- Estimators can be compared fairly, because everything around them is identical.
- The interfaces have to suit all backends at once, so changing one is a bigger decision than it would be in a single-algorithm library.
