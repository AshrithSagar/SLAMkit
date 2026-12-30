# Results

Measurements, each with the commands that made it. In simulations, seeds 0 to 9 are for reporting; tuning is done on seeds from 100 upwards. [Benchmarking](../guides/benchmarking.md) explains the columns and how to run your own.

| Page | Question | Answer in short |
| ---- | -------- | --------------- |
| [Duplicate landmarks, before and after](data-association.md) | What do map managers and better gates do for estimators that must tell landmarks apart themselves? | Everybody's landmark count comes out right. GraphSLAM's trajectory gets better, FastSLAM's does not, EKF and UKF hardly change |
| [Bearing-only filtering, before and after](bearing-only.md) | What does keeping past poses do for filters that see only directions? | EKF and UKF are far less over-confident, though not yet consistent at high noise. Their errors are smaller on average, but not reliably |
| [Published pose graphs](pose-graphs.md) | Does GraphSLAM's optimiser find the optimum on the standard benchmarks? | Yes, the same as GTSAM, if the start is good enough. It is much slower |
| [Real recordings: UTIAS MRCLAM](mrclam.md) | How well does it work on real robots, and do the filters know their error? | The path is right to 0.1 to 0.3 m once aligned. The filters know their error only with settings that cost accuracy |
| [Wrong readings, with and without a robust loss](robust-losses.md) | What do a few wrong readings do? | They ruin plain least squares. A robust loss undoes that, if the filter knows its error |

The first two and the last are on simulated data.
