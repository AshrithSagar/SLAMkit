# Roadmap

What does not work well, what is missing, and what could come next. Nothing here is promised, and there are no dates.

## What does not work well

- **FastSLAM closes loops poorly without known correspondence.** Map managers get the number of landmarks right, but only because old landmarks are pruned once their duplicates have replaced them. The trajectory is no better than with the duplicates, and FastSLAM 1.0 has fewer true landmarks in the right place than before. Going from 20 to 100 particles did not help. See the [results](results/data-association.md).
- **The UKF diverged on one of ten seeds** of the 2D benchmark without tags, with and without map managers. Its average error there is more than twice the EKF's because of that. The cause is still open.
- **Filters are over-confident after a wrong match.** Nothing can undo one: map managers merge and remove landmarks, but do not split them. EKF and UKF are also over-confident in 3D when the rotation noise is high. GraphSLAM is not. The NEES in the benchmark shows it.
- **GraphSLAM needs an `interim_optimizer`** without tags if `optimize_every` is above 1. Otherwise it associates from a stale pose and creates duplicates.
- **A wrong match can pull a landmark onto the robot, or straight above its lidar.** A bearing is undefined there. GraphSLAM no longer stops with an error, but the landmark is still in the wrong place.
- **Bearing-only filters are over-confident when the noise is high.** The median pose NEES of the EKF is 9 in 2D and 16 in 3D, where about 2.4 and 5.3 would be expected. It is linearisation error and vanishes with the noise. GraphSLAM does better, at 4 and 7. See the [results](results/bearing-only.md).
- **A landmark straight ahead of a camera has to wait.** Driving towards it gives no parallax, and neither does having it between two viewpoints.
- **Bearing-only landmarks need tags.** A pending landmark is not in the map yet, so untagged sightings of it cannot be grouped, and it never gets in.
- **EKF, UKF and FastSLAM are far too sure of themselves on real logs.** The pose NEES is around 50 at best and in the thousands for FastSLAM, where 3 would be right. See the [results](results/mrclam.md).
- **A pose graph with a poor start can end in the wrong optimum.** `SpanningTree` helps, but nothing here warns of it. See MIT and `torus3D` in the [results](results/pose-graphs.md).
- **It is slow.** Poses, landmarks and factors are Python objects. Nearly all the time of a large graph goes into Jacobians, not into solving. A few thousand poses take ten seconds to a minute.

## What has not been tried

- **More real logs.** Only the first MRCLAM recording has been used, and only with known landmark identities. See the [results](results/mrclam.md).
- **Large maps.** The benchmark worlds have 15 and 20 landmarks.
- **Wrong models.** The simulator draws its noise from the very models that the estimators use. Real sensors have outliers and biases. A constant slip can be calibrated away, but nothing here estimates it, and there is nothing against outliers yet.

## What is missing

- **Sensors that measure only a distance.** Every observation has to provide a ray.
- **Anything but point landmarks:** lines, planes, scans, images. There is no front end that finds landmarks in raw data.
- **A state beyond the pose,** such as velocities and sensor biases, which inertial sensors need.
- **Incremental smoothing.** The graph is solved from scratch each time.
- **Several robots,** and maps that change.

## What could come next

In rough order of use. Most have a place prepared for them:

| Step                                                                     | Where it goes                         |
| ------------------------------------------------------------------------ | ------------------------------------- |
| Run all MRCLAM recordings, and without known landmark identities         | `slamkit.datasets`                    |
| Find out why the UKF diverges                                            | `UnscentedLinearizer`                 |
| Robust noise models, so that a wrong match pulls less                    | `Factor`                              |
| Splitting a landmark, or taking back a match in a graph                  | `MapManager`, `MapHypothesis`         |
| Multi-hypothesis association, or delaying unclear matches                | `DataAssociator`                      |
| A start for pose graphs that solves for the rotations first              | `PoseInitializer`                     |
| Estimate the slip of the wheels along with the pose                      | `MotionModel`, the state              |
| Range noise that grows with the distance                                 | `RangeBearingModel`                   |
| Iterated EKF                                                             | `Linearizer`                          |
| Better resampling for FastSLAM, against depletion                        | `Resampler`                           |
| A Schur-complement or incremental solver                                 | `LinearSolver`, `Optimizer`           |
| Range-only sensors, with an initialiser that needs no ray                | `Observation`, `LandmarkInitializer`  |

## Stability

This is version 0.1.0. Interfaces change without notice, and breaking commits are marked with `!`. It needs Python 3.14 and typingkit from GitHub.
