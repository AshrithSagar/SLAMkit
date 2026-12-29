# Duplicate landmarks, before and after

Without known correspondence, an estimator has to tell landmarks apart itself. This compares each estimator before and after the measures of decisions [6](../decisions/0006-map-managers-judge-a-hypothesis.md) and [7](../decisions/0007-associate-with-the-uncertainty-there-is.md).

## In short

- **Every backend now reports about as many landmarks as there are**, down from up to twice as many in 2D and more in 3D.
- **GraphSLAM's trajectory improves clearly**: its error falls by about 0.4 m in 2D, on 9 of 10 seeds with either associator.
- **FastSLAM's trajectory does not improve reliably.** The differences are within the noise, in both directions. FastSLAM 1.0 also ends up with _fewer_ true landmarks in the right place than before.
- **EKF and UKF hardly change.** They made few duplicates to begin with. The UKF diverges on one 2D seed, before and after.

## Two dimensions

15 landmarks, 80 steps, seeds 0 to 9. On some seeds a landmark never comes into view: with known correspondence the estimators find 14.7 on average.

_Estimated_ counts the landmarks an estimator reports. After the change these are the confirmed ones, and the number in brackets is how many more were still provisional. _Matched_ counts true landmarks with an estimate within 1.5 m. ATE is the absolute trajectory error. NEES is that of the final pose, as a median because a few runs reach thousands; a consistent estimator is at about 2.4. Entries are mean ± standard deviation over the seeds, unless stated otherwise.

**Nearest neighbour**

| Estimator    | Estimated, before | after              | Matched, before | after | ATE (m), before | after       | NEES, before | after |
| ------------ | ----------------: | -----------------: | --------------: | ----: | --------------: | ----------: | -----------: | ----: |
| EKF          |        17.7 ± 3.2 |  14.5 ± 1.0 (+0.8) |            11.7 |  10.7 |     1.39 ± 0.68 | 1.26 ± 0.61 |           17 |    14 |
| UKF          |        18.8 ± 4.9 |  16.0 ± 3.1 (+1.0) |            10.7 |   9.7 |     3.26 ± 4.89 | 3.24 ± 4.90 |           28 |    28 |
| FastSLAM 1.0 |        28.0 ± 7.0 |  15.9 ± 1.4 (+1.4) |             9.5 |   5.9 |     2.07 ± 0.52 | 2.39 ± 0.95 |           99 |   701 |
| FastSLAM 2.0 |        21.0 ± 7.1 |  15.9 ± 2.1 (+1.2) |             9.3 |   7.1 |     2.03 ± 0.86 | 2.55 ± 1.33 |           35 |   348 |
| GraphSLAM    |        25.0 ± 4.6 |  14.3 ± 0.5 (+0.8) |            11.9 |  11.3 |     1.34 ± 0.86 | 0.98 ± 0.63 |           28 |     9 |

**Joint compatibility**

| Estimator    | Estimated, before | after              | Matched, before | after | ATE (m), before | after       | NEES, before | after |
| ------------ | ----------------: | -----------------: | --------------: | ----: | --------------: | ----------: | -----------: | ----: |
| EKF          |        16.1 ± 2.8 |  14.3 ± 0.5 (+0.5) |            11.8 |  11.4 |     1.33 ± 0.68 | 1.20 ± 0.59 |            9 |     7 |
| UKF          |        16.5 ± 4.9 |  14.9 ± 2.2 (+0.6) |            11.3 |  10.6 |     2.82 ± 5.15 | 2.82 ± 5.15 |            7 |     7 |
| FastSLAM 1.0 |        25.7 ± 7.1 |  15.2 ± 2.2 (+1.7) |             9.4 |   6.3 |     2.00 ± 0.82 | 2.21 ± 0.97 |          339 |   113 |
| FastSLAM 2.0 |        20.9 ± 5.9 |  13.8 ± 0.9 (+1.4) |             8.5 |   9.6 |     2.10 ± 0.49 | 1.63 ± 0.83 |          131 |    54 |
| GraphSLAM    |        23.8 ± 4.0 |  14.3 ± 0.5 (+0.5) |            11.9 |  11.9 |     1.38 ± 0.99 | 0.92 ± 0.65 |           41 |     5 |

The same data with **known correspondence** shows how much could be gained at best. None of the measures apply there.

| Estimator    |     ATE (m) | NEES, median |
| ------------ | ----------: | -----------: |
| EKF          | 0.99 ± 0.37 |            5 |
| UKF          | 1.00 ± 0.36 |            5 |
| FastSLAM 1.0 | 1.28 ± 0.75 |           98 |
| FastSLAM 2.0 | 1.51 ± 0.65 |           65 |
| GraphSLAM    | 0.70 ± 0.47 |            3 |

The change in ATE, seed by seed (mean ± standard error; negative is better):

| Estimator    | Nearest neighbour | Joint compatibility |
| ------------ | ----------------: | ------------------: |
| EKF          |      -0.13 ± 0.12 |        -0.12 ± 0.12 |
| UKF          |      -0.02 ± 0.01 |         0.00 ± 0.00 |
| FastSLAM 1.0 |      +0.32 ± 0.28 |        +0.21 ± 0.20 |
| FastSLAM 2.0 |      +0.52 ± 0.47 |        -0.46 ± 0.34 |
| GraphSLAM    |      -0.36 ± 0.12 |        -0.46 ± 0.17 |

## Three dimensions

A helix through 20 landmarks with a lidar that sees 8 m, nearest neighbour, 60 steps, seeds 0 to 4. A consistent NEES is about 5.3 here.

| Estimator    | Estimated, before | after              | Matched, before | after | ATE (m), before | after       | NEES, before | after |
| ------------ | ----------------: | -----------------: | --------------: | ----: | --------------: | ----------: | -----------: | ----: |
| EKF          |        16.6 ± 1.1 |  15.8 ± 1.3 (+0.6) |            16.4 |  15.8 |     0.43 ± 0.14 | 0.43 ± 0.14 |           10 |    10 |
| UKF          |        16.6 ± 1.1 |  15.8 ± 1.3 (+0.6) |            16.4 |  15.8 |     0.44 ± 0.15 | 0.43 ± 0.15 |           10 |    10 |
| FastSLAM 1.0 |        42.8 ± 6.9 |  16.8 ± 1.3 (+2.4) |            12.6 |   7.8 |     1.30 ± 0.41 | 1.45 ± 0.11 |        26153 |     - |
| FastSLAM 2.0 |        23.6 ± 5.9 |  16.0 ± 1.6 (+1.2) |            13.0 |  13.2 |     1.02 ± 0.38 | 0.82 ± 0.51 |         2228 |   677 |
| GraphSLAM    |        32.4 ± 3.1 |  15.8 ± 1.3 (+0.6) |            16.0 |  15.8 |     0.51 ± 0.27 | 0.33 ± 0.15 |            9 |     7 |

FastSLAM 1.0 has no NEES afterwards because its particles had all collapsed onto too few poses for a covariance.

## Why FastSLAM falls short

Its count is right for the wrong reason. When the loop closes, a particle has drifted from its own early map, starts new landmarks, and the old ones are then missed until they are pruned. The old ones were often the better placed, which is why fewer estimates match.

Merging does not help, because it rarely happens. A particle takes its trajectory for granted, so a copy from before the loop looks certain to be elsewhere. In 28 of the 40 runs in 2D no particle merged anything, and in 8 of the others all particles merged alike, which leaves their relative weights as they were.

More particles don't cure this. With 100 instead of 20, FastSLAM 2.0 without the measures creates 7.4 duplicates per particle instead of 6.6 (nearest neighbour, seeds 100 to 104). Even with known correspondence its error is well above GraphSLAM's.

## Settings and commands

20 particles; GraphSLAM fully optimised every 20 updates; gates at 99% (match) and 99.99% (new landmark). The measures are `MahalanobisMerging(0.99)`, `Confirmation(3)` and `UnseenPruning(3, confirmed_patience=5)` for all, `LateMotionProposal` for FastSLAM 1.0, `SharedDrift` gating for both FastSLAMs, and one Levenberg-Marquardt iteration between GraphSLAM's optimisations. They were chosen on seeds from 100 upwards. Seeds 1, 2 and 7 were looked at earlier, while searching for the causes.

```sh
uv run python examples/benchmark.py --seeds 0-9 --scenario association --baseline    # before
uv run python examples/benchmark.py --seeds 0-9 --scenario association               # after
uv run python examples/benchmark.py --seeds 0-9 --scenario known
uv run python examples/benchmark.py --seeds 0-4 --scenario association --suite 3d --baseline
uv run python examples/benchmark.py --seeds 0-4 --scenario association --suite 3d
```

Each 2D command with unknown correspondence takes about 15 minutes on one core. `--workers` runs trials in parallel, and `--seeds 0` or `--estimator graph` runs a part. The runs shown were made one seed and one estimator at a time, which gives the same numbers. All numbers, "before" included, come from the current code; `--baseline` leaves the measures out. In 2D that gives the same "before" as the code from before the measures.

## Corrections since the first version

A review found mistakes in the code behind these tables, and they were run again. Little moved:

- A particle's **weight** ignored how well two landmarks fit when it merged them. Correcting that changed no FastSLAM average in 2D by more than 0.01 m, since particles rarely merge.
- **GraphSLAM** judged a second merge by positions from before the first. Solving after each one removed a leftover duplicate on seed 9 with nearest neighbour (error 1.65 m, now 1.48 m). The other 19 runs in 2D are the same.
- **GraphSLAM failed on seed 2 in 3D** in the code just before the review. A landmark had ended up straight above the lidar, where a bearing is undefined. It now runs through.
- The **gates** for three and more dimensions were approximate: 0.2% too wide at 99% and three dimensions, 3.5% at 99.99%. The 2D averages "before" stayed the same; in 3D they moved for GraphSLAM and FastSLAM 1.0.
- A landmark that two sensors took for two in one update counted as **seen twice**. The UKF confirms one landmark fewer on seed 3 for that reason.
- **Round-off** alone moved FastSLAM 2.0 in 3D. The Jacobian of the lidar was rewritten with the same formula, and on seed 1 the error "before" went from 0.76 m to 1.34 m. Resampling magnifies the last digit, so differences of this size over five seeds mean nothing.
