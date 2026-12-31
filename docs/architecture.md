# Architecture

SLAMkit writes down what SLAM variants have in common once, and expresses each variant as a different representation of the belief, plugged into the same parts. This page shows the packages. The [concepts](index.md#concepts) explain the ideas in them.

## Layers

An arrow means "is used by". Nothing depends the other way round.

```mermaid
flowchart BT
    core --> geometry & probability
    geometry & probability --> sensing & motion
    sensing --> association & initialization
    motion & association & initialization --> estimation
    estimation --> pipeline
    pipeline --> simulation & datasets
    simulation --> evaluation --> visualization
```

| Package          | Responsibility                               | Main types                                                                                                                       |
| ---------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `core`           | Typed arrays, frame and space tags, ids      | `Vec3`, `Matrix`, `WorldFrame`, `BodyFrame`, `SensorFrame`, `Planar`, `Spatial`, `LandmarkId`                                    |
| `geometry`       | Values on manifolds, typed by frame          | `Manifold`, `Pose[S, To, From]` (`SE2`, `SE3`), `Point[S, F]` (`Point2`, `Point3`), `Ray`, `Sphere`, `ManifoldMean`, `NumericalJacobian`   |
| `probability`    | Gaussians in their roles in SLAM             | `Gaussian`, `Innovation`, `GaussianNoise`, `UnscentedTransform`, `ChiSquare`                                                     |
| `sensing`        | What a sensor measures, and how              | `Measurement`, `PointMeasurementModel[S, M]`, `InvertiblePointMeasurementModel[S, M]`, `PointSensor[S, M]`, `Observation[S]`     |
| `motion`         | How the robot moves                          | `MotionModel[S, C]`, `OdometryMotionModel`, `OdometryMotionModel3`, `UnicycleMotionModel`                                        |
| `association`    | Which landmark was seen                      | `DataAssociator`, `AssociationContext`, `KnownCorrespondence`, `NearestNeighbor`, `JointCompatibility`                           |
| `initialization` | When and where new landmarks enter the map   | `LandmarkInitializer`, `LandmarkPlacement`, `SingleShotInitializer`, `TriangulatingInitializer`, `TrilateratingInitializer`, `FallbackInitializer`           |
| `estimation`     | What differs between SLAM variants           | `SlamEstimator[S, C]`, `MapHypothesis[S, A]`, `MapManager`, `PriorMap`, `GaussianSlam`, `FastSlam`, `GraphSlam`                  |
| `pipeline`       | A run as data, and what drives it            | `Dataset`, `SlamRunner`, `RunResult`, `RunObserver`                                                                              |
| `simulation`     | Made-up worlds with ground truth             | `LandmarkWorld`, `CircularPath`, `HelixPath`, `Simulator`                                                                        |
| `evaluation`     | Scoring one run, or many                     | `Evaluator`, `Alignment`, `EvaluationReport`, `Benchmark`, `BenchmarkSuite`                                                                   |
| `datasets`       | Recordings and pose graphs from files        | `DatasetLoader`, `MrclamLoader`, `G2oFile`                                                                                       |
| `visualization`  | Figures and films                            | `BeliefRecorder`, `Figure`, `Theme`, `Renderer`                                                                                  |

## Where the variants meet

```mermaid
flowchart TD
    E[SlamEstimator] --> G[GaussianSlam]
    E --> F[FastSlam]
    E --> S[GraphSlam]
    H[MapHypothesis] --> G
    H --> P[Particle]
    H --> S
    F -- owns many --> P
    G -. Linearizer .-> K[EKF, iterated EKF or UKF]
    F -. PoseProposal .-> Q[FastSLAM 1.0 or 2.0]
    S -. SmoothingStrategy .-> I[batch or iSAM2]
```

A `MapHypothesis` is one consistent account of the map. It has everything that happens between a batch of readings and a changed belief: asking the associator, holding back landmarks that cannot be placed yet, and keeping the history that map managers judge by. A Gaussian filter _is_ one hypothesis, and so is a graph. A particle filter has one per particle.

Some variants differ in one strategy only:

- **EKF, iterated EKF and UKF** in the `Linearizer`: analytic Jacobians at the prediction, the same at the corrected estimate, or a line fitted through sigma points.
- **Batch GraphSLAM and iSAM2** in the `SmoothingStrategy`: solve everything again, or only what has changed.
- **FastSLAM 1.0 and 2.0** in the `PoseProposal`: from the motion model alone, or conditioned on the readings.

## Conventions

- **Tangent vectors** have translation first, then rotation. Steps are taken on the right: `T ⊕ δ = T · Exp(δ)`.
- **Type parameters:** `S` is the space, `C` the control, `M` the measurement, `F`, `To` and `From` are frames.
- **Units** are metres and radians.
- **Randomness** comes from a `numpy.random.Generator` that you pass in. Nothing uses a global one.
- **Behaviour lives on classes.** There are no free functions in `src/`; what belongs to no object is a static method on a `Namespace`.
- **Values are frozen dataclasses.** Estimators, allocators and the tracks of a map have state. Strategies such as associators and map managers hold none about the map, so one instance can serve many particles.

## Typing

The library passes mypy `--strict` and basedpyright in strict mode, without a `type: ignore` in `src/`.

- **Shapes** are checked by the type checker and at run time, through [typingkit](https://github.com/AshrithSagar/typingkit). `Vec3(expression)` narrows the type and validates the array. `SlamRunner(..., runtime_checks=False)` switches the run-time part off, which matters most for particle filters.
- **Frames and spaces** are checked statically only.
- `Manifold[T]` takes the implementing type as a parameter instead of using `Self`, so that `ominus` can demand exactly the same type, frames included.
- `tests/test_typing.py` pins what the checkers must infer, and what they must reject.
