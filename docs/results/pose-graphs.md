# Published pose graphs

The simulator draws its noise from the models that the estimators use. These graphs do not come from it: they are the usual benchmarks, some recorded by robots and some simulated by others.

## In short

- **The optimiser finds the same optimum as GTSAM** on twelve of thirteen graphs, to all digits shown or to about one part in 10⁵. On the thirteenth, neither had converged when it was stopped.
- **The start matters more than the optimiser.** MIT and `torus3D` end in a much worse optimum from the poses in their files than from poses chained along the edges. GTSAM does too.
- **It is slow.** On `intel` GTSAM takes about 0.01 s, and SLAMkit 4 s.
- **Two files cannot be read,** because about 30% of their edges have an invalid information matrix.

## The graphs

_Start_ says where the first poses come from: the file, or the edges, chained by `SpanningTree`. The error is `½ Σ ‖r‖²`. Both programs start from the same poses, weight the edges alike and hold the first pose with a standard deviation of 10⁻³. Times are from one run on a shared machine with two cores, so take them as rough.

| Graph            | Space |  Poses |  Edges | Start | Error before |  SLAMkit | Iterations | Time (s) |    GTSAM |
| ---------------- | ----- | -----: | -----: | ----- | -----------: | -------: | ---------: | -------: | -------: |
| `CSAIL`          | 2D    |  1,045 |  1,172 | edges |        6,010 |  20.2754 |          4 |        2 |  20.2754 |
| `intel`          | 2D    |  1,728 |  2,512 | file  |          277 |  22.5021 |          4 |        4 |  22.5021 |
| `MIT`            | 2D    |    808 |    827 | file  |    3.5 × 10⁹ |  385.119 |         26 |       14 |  385.119 |
| `MIT`            | 2D    |    808 |    827 | edges |    3.2 × 10⁶ |  20.6035 |          7 |        4 |  20.6035 |
| `kitti_00`       | 2D    |  4,541 |  4,677 | edges |      260,276 |  49.1611 |          5 |       15 |  49.1611 |
| `kitti_02`       | 2D    |  4,661 |  4,703 | edges |      675,411 |  39.3823 |          6 |       16 |  39.3823 |
| `kitti_05`       | 2D    |  2,761 |  2,826 | edges |       61,032 |  78.5519 |          4 |        7 |  78.5519 |
| `manhattan`      | 2D    |  3,500 |  5,453 | edges |    5.6 × 10⁸ |  1774.52 |          4 |       10 |  1774.52 |
| `city10000`      | 2D    | 10,000 | 20,687 | file  |    3.6 × 10⁸ |  255.994 |          7 |       68 |  255.994 |
| `city10000`      | 2D    | 10,000 | 20,687 | edges |       76,566 |  255.994 |          5 |       53 |  255.994 |
| `smallGrid3D`    | 3D    |    125 |    297 | file  |       80,559 |  232.073 |         10 |        2 |  232.073 |
| `sphere2500`     | 3D    |  2,500 |  4,949 | file  |    1.3 × 10⁶ |  363.643 |          7 |       42 |  363.642 |
| `parking-garage` | 3D    |  1,661 |  6,275 | file  |        8,361 | 0.619346 |          9 |       53 | 0.619342 |
| `torus3D`        | 3D    |  5,000 |  9,048 | file  |    1.9 × 10⁶ |  12005.1 |         50 |      412 |  12005.1 |
| `torus3D`        | 3D    |  5,000 |  9,048 | edges |      778,498 |  7289.66 |          6 |       49 |  7289.66 |

`sphere_bignoise_vertex3` is the thirteenth: a sphere with a lot of noise. From the edges SLAMkit was at 622,677 after 50 iterations, and GTSAM at 621,856 after 100. From the file they were at 910,982 and 910,901. Neither had converged. This graph needs a better start than either, and `ChordalRelaxation` is one, as [shown below](#solving-for-the-rotations-first).

On `torus3D` from the file, SLAMkit had reached that error but not converged after 50 iterations. GTSAM took 76.

## Solving for the rotations first

`ChordalRelaxation` instead of `SpanningTree`, with everything else the same and at most 30 iterations. The times are for the start alone.

| Graph                     | Start by  | Time (s) | Error before |     After | Iterations |
| ------------------------- | --------- | -------: | -----------: | --------: | ---------: |
| `CSAIL`                   | tree      |      0.0 |        6,010 |   20.2754 |          4 |
|                           | rotations |      0.4 |       10,246 |   20.2754 |          4 |
| `MIT`                     | tree      |      0.0 |    3.2 × 10⁶ |   20.6035 |          7 |
|                           | rotations |      0.5 |        2,171 |   20.6035 |          7 |
| `manhattan`               | tree      |      0.1 |    5.6 × 10⁸ |   1774.52 |          4 |
|                           | rotations |      1.9 |      135,501 |   1774.52 |          4 |
| `smallGrid3D`             | tree      |      0.0 |       27,360 |   232.073 |          8 |
|                           | rotations |      0.1 |          595 |   232.073 |          7 |
| `sphere2500`              | tree      |      0.1 |    1.7 × 10⁶ |   363.643 |          6 |
|                           | rotations |      2.2 |          617 |   363.643 |          5 |
| `sphere_bignoise_vertex3` | tree      |      0.2 |    5.8 × 10⁷ | 630,210 † |         30 |
|                           | rotations |      3.6 |      399,017 |   376,550 |          5 |

† not converged

- **It solves the graph that nothing else here did.** `sphere_bignoise_vertex3` converges in five iterations, to little more than half the error.
- **Elsewhere it saves an iteration or none.** The first error is mostly far lower, but the first steps from the tree make up for that.
- **It is not always the better start.** On `CSAIL` its first error is higher.

On `smallGrid3D` the rotations agree with those of GTSAM's chordal initialisation to 0.001 rad. The rest is GTSAM holding the first pose only softly.

## What was not run

- `cubicle` and `rim` are refused. An information matrix must be positive definite, and those of 5,021 of 16,869 and 8,815 of 29,743 edges have a large negative eigenvalue.
- `ais2klinik` and `grid3D` were read, but not optimised to the end. They have 15,115 and 8,000 poses and would take long.

## Commands

The files are those in the `data` directory of [SE-Sync](https://github.com/david-m-rosen/SE-Sync).

```sh
uv run --extra sparse python examples/optimize_g2o.py sesync/data/intel.g2o
uv run --extra sparse python examples/optimize_g2o.py sesync/data/MIT.g2o --start edges
uv run --extra sparse python examples/optimize_g2o.py sesync/data/sphere_bignoise_vertex3.g2o --start chordal
```

GTSAM was run from its Python package, with its Levenberg-Marquardt optimiser and up to 100 iterations (300 for the smaller planar graphs).
