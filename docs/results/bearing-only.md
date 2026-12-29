# Bearing-only filtering, before and after

A camera measures directions only, so landmarks have to be triangulated from several poses. This compares the estimators before and after [decision 8](../decisions/0008-clone-the-poses-pending-landmarks-were-seen-from.md).

## In short

- **EKF and UKF are far less over-confident.** The median pose NEES falls from 36 to 9 (EKF) and from 52 to 12 (UKF) in 2D, and from about 200 to about 16 in 3D.
- **They are not consistent at the noise of the benchmark yet**, where 2.4 in 2D and 5.3 in 3D would be expected. With less noise they are.
- **Their errors are smaller on average, but not reliably.** The gain is about as large as its standard error in 2D and somewhat larger in 3D.
- **GraphSLAM no longer diverges on seed 6.** The refinement, not damped then, had placed one landmark 10¹⁷ m away. It now has to wait. Everywhere else its numbers are the same.

## The benchmark

ATE is the absolute trajectory error, and entries are mean ± standard deviation over the seeds. NEES is that of the final pose, as a median.

**Two dimensions:** 15 landmarks, 80 steps, seeds 0 to 9. All landmarks were found in every run.

| Estimator    | ATE (m), before | after       | Heading (°), before | after     | Map RMSE (m), before | after       | NEES, before | after |
| ------------ | --------------: | ----------: | ------------------: | --------: | -------------------: | ----------: | -----------: | ----: |
| EKF          |     0.83 ± 0.50 | 0.71 ± 0.29 |           4.1 ± 2.9 | 3.3 ± 1.5 |          0.85 ± 0.55 | 0.75 ± 0.37 |           36 |     9 |
| UKF          |     0.89 ± 0.56 | 0.72 ± 0.27 |           4.7 ± 3.5 | 3.4 ± 1.4 |          0.91 ± 0.57 | 0.80 ± 0.38 |           52 |    12 |
| FastSLAM 1.0 |     1.31 ± 0.68 | 1.28 ± 0.69 |           6.5 ± 4.2 | 6.5 ± 4.2 |          1.35 ± 0.66 | 1.33 ± 0.67 |            - |     - |
| FastSLAM 2.0 |     0.86 ± 0.30 | 0.87 ± 0.30 |           4.6 ± 1.7 | 4.6 ± 1.5 |          0.97 ± 0.39 | 0.96 ± 0.43 |          174 |   174 |
| GraphSLAM    |     0.88 ± 1.48 | 0.50 ± 0.35 |           4.9 ± 9.2 | 2.4 ± 1.6 |             diverged | 0.57 ± 0.38 |            4 |     4 |

**Three dimensions:** 20 landmarks, 60 steps, seeds 0 to 4. All landmarks were found in every run.

| Estimator    | ATE (m), before | after       | Heading (°), before | after     | Map RMSE (m), before | after       | NEES, before | after |
| ------------ | --------------: | ----------: | ------------------: | --------: | -------------------: | ----------: | -----------: | ----: |
| EKF          |     0.61 ± 0.29 | 0.43 ± 0.10 |           4.9 ± 2.1 | 3.2 ± 0.5 |          0.93 ± 0.47 | 0.57 ± 0.13 |          200 |    16 |
| UKF          |     0.60 ± 0.24 | 0.43 ± 0.09 |           4.6 ± 1.8 | 3.2 ± 0.5 |          0.90 ± 0.39 | 0.56 ± 0.13 |          189 |    15 |
| FastSLAM 1.0 |     1.36 ± 0.55 | 1.36 ± 0.55 |           9.7 ± 5.1 | 9.7 ± 5.1 |          1.85 ± 0.86 | 1.85 ± 0.86 |            - |     - |
| FastSLAM 2.0 |     1.26 ± 0.53 | 0.98 ± 0.31 |           7.7 ± 1.7 | 6.1 ± 1.9 |          1.74 ± 0.60 | 1.42 ± 0.43 |         3811 |  4786 |
| GraphSLAM    |     0.35 ± 0.15 | 0.35 ± 0.15 |           2.4 ± 1.3 | 2.4 ± 1.3 |          0.50 ± 0.25 | 0.50 ± 0.25 |            7 |     7 |

FastSLAM 1.0 has no entry for NEES because on most seeds its particles had collapsed onto too few poses for a covariance.

The change in ATE, seed by seed (mean ± standard error; negative is better), is -0.12 ± 0.12 m for the EKF and -0.17 ± 0.13 m for the UKF in 2D, and -0.19 ± 0.14 m and -0.17 ± 0.12 m in 3D.

**FastSLAM's differences are not an improvement.** In 2D, three of its 20 runs changed because triangulation now refuses some landmarks at first. In 3D, FastSLAM 2.0 changed on seeds 0, 2 and 4 through round-off alone: moving a triangulated landmark by 10⁻¹⁵ m in the old code changes the same three runs as much. Rewriting the camera's Jacobian later, with the same formula, moved seeds 0 and 2 again (the average was 1.14 m before that).

With range-bearing sensors and known correspondence nothing changed. All 50 runs of the 2D scenario give the same numbers to the last digit, as do EKF and UKF with the 3D lidar on seeds 0 and 1.

## With less noise

Two smaller worlds with 12 landmarks and 36 steps, in which all noise is scaled together. At scale 1 the camera is off by 1°. _Gap_ is how far the final pose covariance of the EKF is from the graph's, relative to the latter (median). _At insertion_ is the NEES of a landmark at the moment it enters the map. A consistent filter averages 3 and 2 in the plane, 6 and 3 in space.

| Space | Noise | Pose NEES, before | after | GraphSLAM | Gap, before | after | At insertion, before | after |
| ----- | ----: | ----------------: | ----: | --------: | ----------: | ----: | -------------------: | ----: |
| 2D    |     1 |              18.7 |   6.1 |       3.6 |         56% |   23% |                  8.3 |   2.1 |
| 2D    |  0.25 |              12.0 |   2.6 |       3.1 |         50% |    2% |                  4.4 |   1.9 |
| 2D    |  0.05 |              13.5 |   2.8 |       3.0 |         47% |  0.3% |                  4.9 |   2.0 |
| 3D    |     1 |              58.6 |  15.3 |       6.8 |         86% |   50% |                 12.7 |   3.6 |
| 3D    |  0.25 |              69.1 |   6.4 |       6.3 |         82% |    7% |                 11.1 |   3.2 |
| 3D    |  0.05 |              55.6 |   5.5 |       5.4 |         81% |  0.4% |                 11.0 |   3.2 |

Before, the filter stayed over-confident however good the sensors were. Now what is left disappears with the noise, as errors of linearisation do. Pose NEES and gap are over 8 seeds, NEES at insertion over all landmarks of 20 seeds. `tests/test_stochastic_cloning.py` checks both claims.

## Commands

```sh
uv run python examples/benchmark.py --seeds 0-9 --scenario bearing-only
uv run python examples/benchmark.py --seeds 0-4 --scenario direction --suite 3d
```

Each takes three to four minutes on one core. The "before" numbers come from commit e95d7b8.
