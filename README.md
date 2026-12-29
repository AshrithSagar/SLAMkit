# SLAMkit

A composable SLAM toolkit for Python.

SLAMkit writes down the concepts SLAM variants have in common _once_ (motion models, sensors, observations, data association), and expresses each SLAM algorithm as a different _belief representation_ plugged into those same parts. EKF-, UKF-, FastSLAM (1.0 and 2.0) and GraphSLAM in this repository share every motion model, sensor, associator and landmark initialiser unchanged, in 2D and in 3D.

```python
motion = OdometryMotionModel()
lidar = PointSensor("lidar", RangeBearingModel(range_std=0.1, bearing_std=0.02))
associator = JointCompatibility()

for estimator in (
    EkfSlam(motion, associator),
    UkfSlam(motion, associator),
    FastSlam(motion, associator, rng, proposal=ObservationProposal()),
    GraphSlam(motion, associator),
):
    result = SlamRunner(estimator).run(dataset)
```

## Design

### Layers

Each layer depends only on the layers above it in this table:

| Package                                | Responsibility                                        | Key abstractions                                                                                                                     |
| -------------------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `core`                                 | Typed arrays, frame and space tags, ids               | `Vec3`, `Matrix`, `WorldFrame`/`BodyFrame`/`SensorFrame`, `Planar`/`Spatial`, `LandmarkId`                                           |
| `geometry`                             | Manifold-valued, frame-typed values                   | `Manifold`, `Pose[S, To, From]` (`SE2`, `SE3`), `Point[S, F]` (`Point2`, `Point3`), `Ray[S, F]`, `ManifoldMean`, `NumericalJacobian` |
| `probability`                          | Gaussians in their SLAM roles                         | `Gaussian`, `Innovation`, `GaussianNoise`, `UnscentedTransform`, `ChiSquare`                                                         |
| `sensing`                              | What a sensor measures and how                        | `Measurement`, `PointMeasurementModel[S, M]`, `InvertiblePointMeasurementModel[S, M]`, `PointSensor[S, M]`, `Observation[S]`         |
| `motion`                               | How the robot moves                                   | `MotionModel[S, C]`, `OdometryMotionModel`, `OdometryMotionModel3`, `UnicycleMotionModel`                                            |
| `association`                          | Which landmark was seen                               | `DataAssociator`, `AssociationContext`, `KnownCorrespondence`, `NearestNeighbor`, `JointCompatibility`                               |
| `initialization`                       | When and where new landmarks enter the map            | `LandmarkInitializer`, `LandmarkPlacement`, `SingleShotInitializer`, `TriangulatingInitializer`, `FallbackInitializer`               |
| `estimation`                           | **The only thing that differs between SLAM variants** | `SlamEstimator[S, C]`, `MapHypothesis[S, A]`, `MapManager`, `PriorMap`, `GaussianSlam` + `Linearizer`, `FastSlam` + `PoseProposal`, `GraphSlam` |
| `simulation`, `pipeline`, `evaluation` | Datasets, running, scoring                            | `Simulator`, `SlamRunner`, `Evaluator`, `Benchmark`                                                                                  |

### Composability

- **Everything is a manifold.** Poses, landmarks _and measurements_ implement `⊕`/`⊖`. EKF corrections, Gauss-Newton steps, particle noise, innovations and numerical Jacobians are written once against those two operators. Bearing wrap-around lives in the measurement types and nowhere else.
- **Frames are types.** `SE2[WorldFrame, BodyFrame] @ SE2[BodyFrame, SensorFrame]` is an `SE2[WorldFrame, SensorFrame]`. Composing in the wrong order, or transforming a sensor-frame point with a body-to-world transform, is a type error rather than a silent bug.
- **2D and 3D are one tag.** Generic code is written against `Pose[S, To, From]` and `Point[S, F]`, with `S` either `Planar` or `Spatial`. Giving a 3D sensor to a 2D estimator is a type error too. See [decision 3](docs/decisions/0003-one-space-tag-for-2d-and-3d.md).
- **Motion models are body-frame increments.** A model supplies `Δ(u)` and `Q(u)` and nothing else. Prediction, the EKF Jacobian `Ad(Δ⁻¹)`, particle sampling and graph between-factors are all derived from them in `MotionModel`.
- **Sensors split model from mounting.** A `PointMeasurementModel` only maps a sensor-frame point to a reading (and, if it is an `InvertiblePointMeasurementModel`, back). `PointSensor` does the world→body→sensor bookkeeping and chains the Jacobians through any extrinsic, so a new sensor is a few small methods.
- **Observations hide their measurement type.** `Observation` exposes `residual`, `linearize`, `initialize_landmark` (the inverse model, or `None` for a bearing) and `ray`. That lets an estimator consume a lidar, a stereo rig and a bearing-only camera in one batch without `Any`.
- **Association is backend-agnostic.** Associators see only an `AssociationContext`: two primitives (`linearize` a pairing, and the joint `covariance` of the pose and some landmarks) from which single _and joint_ innovations are derived once. EKF answers them from its joint covariance, a FastSLAM particle from its per-landmark EKFs, and GraphSLAM from its marginals, so JCBB works with every backend.
- **`MapHypothesis` captures single versus multi-hypothesis SLAM.** The associate-then-apply loop, and buffering sightings of landmarks that cannot be initialised yet, are written once. EKF and GraphSLAM each _are_ one hypothesis, and in FastSLAM each particle is one.
- **What stays in the map is a strategy too.** A `MapManager` merges duplicates, confirms landmarks that were seen often enough and removes those that are missed in plain view. It works on any `MapHypothesis`, and each backend merges in its own exact way: a Kalman update, re-keyed factors, or a product of Gaussians. See [decision 6](docs/decisions/0006-map-managers-judge-a-hypothesis.md).
- **Any estimator can start from a known map.** Pass a `PriorMap` of surveyed landmarks as `prior_map`.
- **Landmark initialisation is its own strategy.** Range-bearing readings initialise immediately; bearing-only readings wait for parallax and are triangulated. The initialiser says how the landmark depends on the pose of each sighting, and each backend makes of that what it needs. The typed `anchor` of `MapHypothesis[S, A]` names these poses: GraphSLAM adds a factor for _every_ buffered sighting, and the Kalman filters keep a clone of the pose until the landmark is placed. See [decision 8](docs/decisions/0008-clone-the-poses-pending-landmarks-were-seen-from.md).
- **Variants differ in one decision each.** EKF vs UKF is the `Linearizer` (analytic Jacobians vs unscented statistical regression, fed to the same Kalman equations). FastSLAM 1.0 vs 2.0 is the `PoseProposal` (motion model vs observation-conditioned).

### Typing details

- Shapes are checked statically _and_ at runtime through [typingkit](https://github.com/AshrithSagar/typingkit): `Vec3(expr)` narrows the type and validates the shape. Pass `SlamRunner(..., runtime_checks=False)` to switch runtime validation off once a model is trusted, which matters most for particle filters.
- `Manifold[T]` is F-bounded rather than `Self`-typed, so that `ominus` can require exactly the same type, frames included.
- Pyright strict and mypy `--strict` pass with no `type: ignore` in `src/`.

<details>
<summary><strong>Extending</strong></summary>

| To add…                   | Implement                                                                                                                                                                                 | Everything else works unchanged                                  |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| a point sensor            | `PointMeasurementModel[S, M]` (`project`, `project_jacobian`, `direction`), or `InvertiblePointMeasurementModel[S, M]` (plus `unproject`, `unproject_jacobian`), and a `Measurement` type | every estimator, association, initialisation, simulation         |
| a motion model            | `MotionModel[S, C]`: `increment`, `increment_covariance`                                                                                                                                  | every estimator, simulation                                      |
| an associator             | `DataAssociator.associate` against an `AssociationContext`                                                                                                                                | every estimator                                                  |
| a map manager             | `MapManager.manage` on a `MapHypothesis`                                                                                                                                                  | every estimator                                                  |
| a landmark initialiser    | `LandmarkInitializer.initialize` over a landmark's sightings                                                                                                                              | every estimator                                                  |
| a Gaussian-filter variant | `Linearizer` (e.g. iterated EKF, cubature)                                                                                                                                                | `GaussianSlam`, everything around it                             |
| a particle-filter variant | `PoseProposal`, `Resampler`                                                                                                                                                               | `FastSlam`, everything around it                                 |
| a backend (iSAM, …)       | `SlamEstimator[S, C]`, usually plus `MapHypothesis[S, A]`                                                                                                                                 | sensors, motion, association, initialisation, runner, evaluation |
| a factor type             | `Factor.evaluate` (raw residual and Jacobians)                                                                                                                                            | whitening, optimisers, GraphSLAM                                 |

Sensors and motion models also mix in `InPlane` or `InSpace`, which says where they live.

Check new Jacobians with `NumericalJacobian`; the tests do this for every analytic Jacobian in the library.

</details>

## Usage

```sh
uv sync --all-groups
uv run python examples/compare_estimators.py      # 2D: 5 estimators × known / NN / JCBB / bearing-only
uv run python examples/compare_estimators_3d.py   # 3D: 5 estimators × lidar / NN / direction-only camera
uv run python examples/benchmark.py --seeds 0-9   # mean and spread over seeds; see --help
```

One seed says little about which estimator is better. Results for ten: [data association](docs/results/data-association.md), [bearing-only](docs/results/bearing-only.md).

## Known limitations

- **Bearing-only filters are still over-confident when noise is high.** The median pose NEES of the EKF is 9 in 2D and 16 in 3D, where about 2.4 and 5.3 would be expected. This is linearisation error, which vanishes with the noise. GraphSLAM linearises again and again, and stays consistent. See the [results](docs/results/bearing-only.md).
- **A landmark straight ahead has to wait.** Driving towards it gives no parallax, and neither does having it between two viewpoints.
- **FastSLAM closes loops poorly without known correspondence.** The number of landmarks comes out right, but only because old landmarks are pruned once their duplicates have replaced them. The trajectory is no better than with the duplicates. See the [results](docs/results/data-association.md).
- **Filters stay over-confident after a wrong match.** No map manager can undo one. The benchmark reports the pose NEES, which shows it. EKF and UKF are also over-confident in 3D when rotation noise is high; GraphSLAM is not.
- **GraphSLAM with unknown correspondence needs an `interim_optimizer`** if `optimize_every` is above 1. Otherwise it associates against a stale pose and creates duplicates.
- **Delayed initialisation needs landmark tags.** A pending landmark is not in the map yet, so untagged sightings of it cannot be grouped.

## License

This project falls under the [MIT License](LICENSE).
