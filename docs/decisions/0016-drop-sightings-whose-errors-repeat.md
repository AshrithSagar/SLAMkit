# 16. Drop sightings whose errors repeat

**Status:** accepted for estimators other than EKF and UKF, which can [estimate the lasting error](0017-estimate-errors-that-last.md) instead

## Context

Every estimator here takes the errors of two sightings to be independent. In the MRCLAM recordings they are not: two range readings of a landmark within a third of a second have errors with a correlation above 0.9, and a second later still above 0.8. The camera reads several times a second. The filters counted the same error many times over and ended up far too sure of themselves.

## Decision

`MrclamLoader` has a `sighting_interval`: a landmark is not reported again until that much time has passed. It is 0 by default, so nothing is dropped unless asked for.

## Alternatives

| Alternative                                   | Why not                                                                                              |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| More noise on every sighting                  | Tried up to 0.25 m only in combination. The right amount depends on how often a landmark is seen      |
| Estimate the lasting error of each landmark   | The right model, and it would keep the information. It needs a state beyond pose and landmarks        |
| Space out sightings in the estimators         | They would need to know the time and, without tags, which landmark it is before they associate it     |

## Consequences

- With it and more motion noise the EKF's NEES comes down to about 4 in the median run. See the [results](../results/mrclam.md).
- Information is lost: the aligned path error grows by a third, and the map error doubles.
- The barcode decides what is dropped, even if it is then withheld from the estimator. A run without known identities gets a little help from it.
- It works for this dataset only. Another loader would need its own.
