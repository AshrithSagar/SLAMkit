# Real recordings: UTIAS MRCLAM

Five wheeled robots drove around 15 barcoded posts, watched by motion capture. There are nine recordings of 15 to 70 minutes. Landmark identities are known in everything on this page.

## In short

- **The filters were far too sure of themselves, and we know why.** The errors of the camera last for seconds, and the robots turn a little when told to drive straight. With settings that allow for both, the NEES of the EKF falls from hundreds to about 4 in the median run, where 3 would be right.
- **Being right about the error does not make it smaller.** With the same settings the aligned path error is a third larger than by default, 0.33 instead of 0.24 m, and the map error twice as large, 0.30 instead of 0.14 m.
- **Calibrating the odometry does not help on average.** It did on the first recording, which was the only one we had at first.
- **GraphSLAM is the most accurate,** at about 0.1 m on the first recording.
- **Without known landmark identities it is much harder.** The aligned path error of the EKF is about 1 m instead of 0.27 m.
- **It is not solved.** Six of 30 runs still have a NEES above 9, and FastSLAM is too sure of itself with every setting.

## What the logs look like

Measured against the ground truth, before any estimator ran:

| What                                    | Recordings 1 to 8                                | Recording 9              |
| --------------------------------------- | ------------------------------------------------ | ------------------------ |
| Sightings off by more than 1 m          | At most 0.2% (without landmarks 11 and 17 in the first) | Up to 7.6% for one robot, see below |
| Range error                             | 0.04 to 0.14 m near by, 0.07 to 0.3 m beyond 3.5 m | The same                 |
| Bearing error                           | 0.01 to 0.03 rad                                 | 0.02 to 0.03 rad         |
| Delay between a command and the motion  | 0.20 to 0.25 s                                   | 0 to 0.1 s               |
| Part of the turn that is carried out    | 0.83 to 0.94                                     | 0.61 to 0.69             |
| Part of the speed that is carried out   | 0.86 to 0.95                                     | 0.95 to 1.00             |

**Landmarks 11 and 17 are exchanged in the first recording,** and only there. All 3,657 sightings of them lie at the place of the other one. The files do not say whether the barcodes or the positions are wrong. It makes no difference to the estimate, only to its score, and here the ground truth is corrected.

**The ground truth of the ninth recording is wrong at times.** Its bad sightings come in bursts of minutes and concern many landmarks at once. For robots 3 and 4, which have most of them, 96% and 100% of the bad scans with several landmarks fit together perfectly if the robot was in one other pose, typically turned by 2 rad. The recorded heading of robots 4 and 5 jumps by more than 0.5 rad between two samples over a hundred times. So these are failures of the motion capture and not of the camera. The recording is not in the results, and scores on it should be taken with care.

**Errors last.** If a range is too long, so is the next one to the same landmark:

| Time between two sightings | Correlation of their range errors | Of their bearing errors |
| -------------------------- | --------------------------------: | ----------------------: |
| up to 0.3 s                |                      0.95 to 0.98 |            0.37 to 0.89 |
| 0.5 to 1.5 s               |                      0.81 to 0.93 |            0.32 to 0.82 |
| 3 to 6 s                   |                      0.37 to 0.73 |            0.02 to 0.65 |

That is for recordings 1 to 8. An estimator takes each sighting for new evidence. Here a hundred of them say hardly more than a few.

## The settings

| Setting                       | default  | calibrated        | cautious          |
| ----------------------------- | -------- | ----------------- | ----------------- |
| Delay of the commands         | none     | 0.2 s             | 0.2 s             |
| Slip                          | none     | fitted, per robot | fitted, per robot |
| Noise of speed and turn rate  | 5%       | 40%               | 40%               |
| Floor of that noise           | 0.001    | 0.001             | 0.02              |
| Noise of range and bearing    | 0.15 m, 0.05 rad | 0.15 m, 0.02 rad | 0.25 m, 0.05 rad |
| Sightings of a landmark       | all      | all               | one in 5 s        |

The slip was fitted, and the cautious settings chosen, on recordings 6 and 7. They are not in the results.

## The EKF on six recordings

Recordings 1 to 5 and 8, five robots each. The NEES is that of the pose, averaged over a run at every ten seconds. _Aligned_ means that trajectory and map were moved together by the rigid transform that fits the trajectory best (`BestFit`).

| Settings   | ATE (m) | ATE, aligned | Map RMSE (m) | Map, aligned | NEES, median run | best run | worst run |
| ---------- | ------: | -----------: | -----------: | -----------: | ---------------: | -------: | --------: |
| default    |    0.67 |         0.24 |         0.74 |         0.14 |              288 |     74.2 |     8,496 |
| calibrated |    0.72 |         0.25 |         0.83 |         0.20 |              171 |     15.2 |     6,899 |
| cautious   |    0.61 |         0.33 |         0.75 |         0.30 |                4 |      0.4 |        74 |

Run by run, _cautious_ has a larger aligned path error than _calibrated_ in 27 of 30, by 0.08 ± 0.02 m on average (standard error). Not aligned, the differences between the settings are no larger than about one standard error.

By recording, mean aligned ATE in metres / NEES of the median run:

| Recording |    default | calibrated | cautious |
| --------- | ---------: | ---------: | -------: |
| 1         | 0.20 / 191 |  0.15 / 23 | 0.26 / 4 |
| 2         | 0.21 / 481 | 0.21 / 171 | 0.31 / 4 |
| 3         | 0.16 / 182 |  0.14 / 86 | 0.25 / 1 |
| 4         | 0.16 / 260 | 0.16 / 170 | 0.25 / 4 |
| 5         | 0.42 / 372 | 0.35 / 143 | 0.38 / 4 |
| 8         | 0.31 / 364 | 0.47 / 739 | 0.51 / 8 |

## All estimators on the first recording

| Estimator    | Settings   | ATE (m) | ATE, aligned | Map RMSE (m) | Map, aligned |
| ------------ | ---------- | ------: | -----------: | -----------: | -----------: |
| EKF          | default    |    0.45 |         0.20 |         0.47 |         0.15 |
| EKF          | calibrated |    0.32 |         0.15 |         0.37 |         0.13 |
| EKF          | cautious   |    0.53 |         0.26 |         0.65 |         0.25 |
| UKF          | default    |    0.45 |         0.20 |         0.47 |         0.15 |
| UKF          | calibrated |    0.33 |         0.15 |         0.38 |         0.13 |
| UKF          | cautious   |    0.48 |         0.25 |         0.59 |         0.27 |
| FastSLAM 2.0 | default    |    1.65 |         0.74 |         1.88 |         0.52 |
| FastSLAM 2.0 | calibrated |    0.47 |         0.16 |         0.58 |         0.14 |
| FastSLAM 2.0 | cautious   |    1.06 |         0.46 |         1.23 |         0.39 |
| GraphSLAM    | default    |    0.45 |         0.12 |         0.54 |         0.11 |
| GraphSLAM    | calibrated |    0.32 |         0.09 |         0.41 |         0.11 |
| GraphSLAM    | cautious   |    0.37 |         0.17 |         0.46 |         0.22 |

A filter's trajectory is made of its estimates at the time, and GraphSLAM's is the final one, with hindsight. So the two are not on equal terms. FastSLAM ran with 20 particles and one seed. Its NEES is above 20 in all runs with the cautious settings, and in the thousands with the others.

## Keeping every sighting

EKF and UKF can also estimate the error that successive sightings share, instead of dropping most of them ([decision 17](../decisions/0017-estimate-errors-that-last.md)). The settings _lasting_ are the cautious ones with all sightings, `LastingErrors(share=0.9, duration=50)`. They were chosen on recordings 6 and 7. EKF, recordings 1 to 5, 25 runs:

| Settings   | ATE (m) | ATE, aligned | Map RMSE (m) | Map, aligned | NEES, median run | runs below 9 |
| ---------- | ------: | -----------: | -----------: | -----------: | ---------------: | -----------: |
| default    |    0.68 |         0.23 |         0.76 |         0.14 |              269 |            0 |
| calibrated |    0.54 |         0.20 |         0.61 |         0.16 |              143 |            0 |
| cautious   |    0.60 |         0.29 |         0.72 |         0.27 |                4 |           21 |
| lasting    |    0.65 |         0.26 |         0.79 |         0.24 |               11 |           12 |

It is a compromise and no more. Aligned, _lasting_ is better than _cautious_ by 0.024 ± 0.011 m, and it is less honest about its error. In simulation, where the errors are exactly as modelled, it is both more accurate and consistent. So the real errors last in some other way than an exponential fading.

## Without known landmark identities

The EKF has to tell the landmarks apart by itself, with the _cautious_ settings, merging duplicates and confirming landmarks after three sightings. Recordings 1 to 3, 15 runs. A landmark counts as right if it is within 1 m of a true one after aligning.

| Association              | ATE (m) | ATE, aligned | NEES, median run | Landmarks right, of 15 | Landmarks in the map |
| ------------------------ | ------: | -----------: | ---------------: | ---------------------: | -------------------: |
| known                    |    0.59 |         0.27 |                4 |                     15 |                   15 |
| `NearestNeighbor`        |    1.89 |         0.98 |               77 |                   12.5 |                 19.0 |
| `JointCompatibility`     |    2.15 |         1.19 |               65 |                   11.8 |                 20.1 |

It works on some runs: on the third recording robot 2 finds all 15 landmarks without duplicates, and its aligned path error is 0.22 m. We have not looked into why most of the others fail. That both ways of matching do about as badly suggests that the pose is off by too much after a stretch without landmarks, and not that the matching is poor.

The barcodes still decide which sightings are dropped, so this is a little easier than it would be without any.

## What we make of it

- **Which part matters.** On recordings 6 and 7 the mean NEES of the EKF was 998 with the calibrated settings. Spacing out the sightings alone brought it to about 270. The higher noise without spacing brought it to 263. Both together brought it to between 14 and 38, depending on the other values.
- **What does not matter.** Range noise that grows with the distance did no better than one larger value for all distances. Fitting the slip on the very run that was scored did no better either, so estimating it on the way is not worth the trouble here.
- **Why the errors grow.** The settings throw away most of the sightings and trust the rest less. The errors of the sightings that are dropped are not fully alike, so something is lost. Modelling the lasting error itself wins back a little of it.
- **Why whole maps are turned.** Some robots drive for half a minute or more without a landmark early on. Their heading is off by then, and all that is mapped later is turned with it. No reading contradicts that.

## Commands

```sh
cd data/mrclam   # the fourth recording unpacks as MRSLAM_Dataset4
uv run --extra sparse python ../../examples/benchmark_mrclam.py \
    MRCLAM_Dataset1 MRCLAM_Dataset2 MRCLAM_Dataset3 MRSLAM_Dataset4 \
    MRCLAM_Dataset5 MRCLAM_Dataset8 \
    --calibrate MRCLAM_Dataset6 MRCLAM_Dataset7
uv run --extra sparse python ../../examples/benchmark_mrclam.py MRCLAM_Dataset1 \
    --calibrate MRCLAM_Dataset6 MRCLAM_Dataset7 --estimators ukf fastslam graph
```

The first takes about 50 minutes on two cores, the second about 90. For the last two sections, on the recordings named there, add `--settings lasting`, or `--settings cautious --association nn` (or `jcbb`). The ninth recording needs `--across-robots --command-delay 0.05` instead of `--calibrate`.
