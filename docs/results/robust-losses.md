# Wrong readings, with and without a robust loss

What happens if a few readings are not noisy but plainly wrong?

## In short

- **Two wrong readings in a hundred ruin a filter that uses plain least squares.** Its path error is seven times as large.
- **A robust loss undoes that completely,** in EKF, UKF and GraphSLAM alike, and costs nothing if there are no wrong readings.
- **That is the easy case.** The filter is consistent here. On real logs it is not, and then a robust loss does harm; see below.

## The experiment

A robot drives a circle of 8 m radius in 60 steps inside a ring of 15 landmarks, with a lidar that sees them all and with known landmark identities. A share of the readings of landmarks that are already in the map is replaced by random ones. Path error (ATE) in metres, mean ± standard error over seeds 0 to 9:

| Wrong readings | Estimator |       Squared |       Huber |      Cauchy |
| -------------- | --------- | ------------: | ----------: | ----------: |
| none           | EKF       |   0.21 ± 0.04 | 0.21 ± 0.04 | 0.21 ± 0.04 |
| none           | UKF       |   0.21 ± 0.04 | 0.21 ± 0.04 | 0.21 ± 0.04 |
| none           | GraphSLAM |   0.22 ± 0.04 | 0.22 ± 0.04 | 0.22 ± 0.04 |
| 2%             | EKF       |   1.49 ± 0.18 | 0.21 ± 0.04 | 0.21 ± 0.04 |
| 2%             | UKF       |   1.48 ± 0.18 | 0.21 ± 0.04 | 0.21 ± 0.04 |
| 2%             | GraphSLAM |   0.65 ± 0.04 | 0.22 ± 0.04 | 0.22 ± 0.04 |
| 5%             | EKF       |   2.39 ± 0.22 | 0.21 ± 0.04 | 0.21 ± 0.04 |
| 5%             | UKF       |   2.28 ± 0.25 | 0.21 ± 0.04 | 0.21 ± 0.04 |
| 5%             | GraphSLAM |   0.95 ± 0.03 | 0.22 ± 0.04 | 0.22 ± 0.04 |

The losses are used with their usual scales, `HuberLoss(1.345)` and `CauchyLoss(2.385)`. Nothing was tuned. `tests/test_robust.py` has the same experiment with one seed.

## On a real log

The ninth MRCLAM recording has no wrong readings to speak of (see [there](mrclam.md)), but filters that are too sure of themselves. With the _cautious_ settings the EKF's aligned path error over the five robots is 0.28 m with the square, 0.33 m with Huber and 0.54 m with Cauchy.

A filter judges a reading once, by what it believes at that moment. If the belief is off and too sure of itself, correct readings look wrong, and a robust loss keeps them from putting things right. So make the filter consistent first. Of the two, Huber is the safer choice: it never ignores a reading altogether.
