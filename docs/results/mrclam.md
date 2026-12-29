# A real recording: UTIAS MRCLAM

Five wheeled robots drove around 15 barcoded posts for 25 minutes, watched by motion capture. This is the first recording of the set, and the first real robot log that SLAMkit was run on. Landmark identities are known.

## In short

- **The path comes out right to about 10 cm** with GraphSLAM, and to about 15 cm with the filters, once the estimate is laid over the ground truth. The map is right to about as much.
- **The whole map is turned or shifted by more than that.** Without aligning, the errors are 0.3 to 0.5 m.
- **Calibrating the odometry helps everyone on average, and FastSLAM most.** On robot 5 it made EKF, UKF and GraphSLAM worse.
- **All filters are far too sure of themselves.** The best single NEES is 47, and 3 would be right.
- **Two landmarks are exchanged in the dataset.**

## What the log looks like

Measured against the ground truth, before any estimator ran:

| What                                    | Found                                                                 |
| --------------------------------------- | --------------------------------------------------------------------- |
| Landmarks 11 and 17                     | All 3,660 sightings are off by more than 1 m, nearly all of them because they fit the other one's place |
| The other 13 landmarks                  | 1 of 23,765 sightings is off by more than 1 m                          |
| Range error                             | About 4% of the distance, with up to 4% of the errors above 0.5 m      |
| Bearing error                           | 0.01 to 0.03 rad                                                      |
| Delay between a command and the motion  | 0.20 to 0.25 s                                                        |
| Part of a command that is carried out   | About 0.91 of the speed and 0.92 of the turn rate                      |

The files do not say whether the barcodes or the positions of 11 and 17 are exchanged. It makes no difference to the estimate, only to its score, and here the ground truth is corrected.

## Results

Means over the five robots, each over the whole recording of about 14,900 steps. _Aligned_ means that trajectory and map were moved together by the rigid transform that fits the trajectory best (`BestFit`). GraphSLAM reports no covariance here, so it has no NEES.

| Estimator    | Settings   | ATE (m) | ATE, aligned | Map RMSE (m) | Map, aligned | NEES, median |
| ------------ | ---------- | ------: | -----------: | -----------: | -----------: | -----------: |
| EKF          | default    |    0.45 |         0.20 |         0.47 |         0.15 |          144 |
| EKF          | calibrated |    0.33 |         0.15 |         0.38 |         0.13 |           61 |
| UKF          | default    |    0.45 |         0.20 |         0.47 |         0.15 |          145 |
| UKF          | calibrated |    0.33 |         0.15 |         0.39 |         0.13 |           50 |
| FastSLAM 2.0 | default    |    1.65 |         0.74 |         1.88 |         0.52 |       54,258 |
| FastSLAM 2.0 | calibrated |    0.45 |         0.16 |         0.55 |         0.15 |        3,199 |
| GraphSLAM    | default    |    0.45 |         0.12 |         0.54 |         0.11 |            - |
| GraphSLAM    | calibrated |    0.31 |         0.09 |         0.40 |         0.11 |            - |

_Default_ is what the library comes with. _Calibrated_ has the delay of 0.2 s, the slip, a bearing noise of 0.02 rad instead of 0.05, and motion noise of the size that is left over after calibrating. The slip of each robot is fitted on the ground truth of the other four. The delay and the noise were read off all five, so they are not independent of the scores.

Robot by robot, aligned, ATE / map RMSE in metres:

| Estimator    | Settings   |     Robot 1 |     Robot 2 |     Robot 3 |     Robot 4 |     Robot 5 |
| ------------ | ---------- | ----------: | ----------: | ----------: | ----------: | ----------: |
| EKF          | default    | 0.20 / 0.14 | 0.19 / 0.09 | 0.16 / 0.19 | 0.27 / 0.13 | 0.20 / 0.19 |
| EKF          | calibrated | 0.12 / 0.10 | 0.10 / 0.09 | 0.12 / 0.14 | 0.18 / 0.09 | 0.23 / 0.24 |
| UKF          | default    | 0.20 / 0.14 | 0.19 / 0.09 | 0.16 / 0.19 | 0.27 / 0.13 | 0.20 / 0.19 |
| UKF          | calibrated | 0.12 / 0.10 | 0.10 / 0.09 | 0.12 / 0.14 | 0.17 / 0.09 | 0.23 / 0.24 |
| FastSLAM 2.0 | default    | 0.97 / 0.42 | 0.87 / 0.69 | 0.68 / 0.64 | 0.72 / 0.50 | 0.44 / 0.35 |
| FastSLAM 2.0 | calibrated | 0.20 / 0.16 | 0.13 / 0.07 | 0.11 / 0.15 | 0.22 / 0.24 | 0.15 / 0.15 |
| GraphSLAM    | default    | 0.11 / 0.10 | 0.11 / 0.09 | 0.13 / 0.15 | 0.14 / 0.08 | 0.12 / 0.13 |
| GraphSLAM    | calibrated | 0.07 / 0.09 | 0.05 / 0.04 | 0.08 / 0.13 | 0.09 / 0.06 | 0.15 / 0.25 |

A filter's trajectory is made of its estimates at the time, and GraphSLAM's is the final one, with hindsight. So the two are not on equal terms.

## What we make of it

- **Why the map is turned.** Robots 1 and 5 drive for 37 s without a landmark within the first three minutes. Their heading is a few degrees off by then, and all that is mapped later is turned with it. No reading contradicts that.
- **Why robot 5 gets worse.** It slips more in turns than the others, so their calibration does not fit it. This is a likely reason, not a tested one. Estimating the slip along with the pose would answer it.
- **Why the filters are too sure.** Not known yet. The error of a range depends on the distance, and the errors of a slipping wheel are not independent from step to step. The models assume otherwise in both cases.

## Commands

```sh
uv run --extra sparse python examples/benchmark_mrclam.py data/mrclam/MRCLAM_Dataset1 \
    --dataset-1 --estimators ekf ukf graph fastslam
```

That takes about an hour on two cores, nearly all of it for GraphSLAM and FastSLAM. FastSLAM ran with 20 particles and one seed.
