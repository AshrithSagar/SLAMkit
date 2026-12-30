# 17. Estimate sensor errors that last

**Status:** accepted

## Context

[Decision 16](0016-drop-sightings-whose-errors-repeat.md) drops most sightings, because a sensor's error lasts for seconds and the filters took it for new evidence each time. That makes the filters honest, but it throws information away. If the error is the same in two sightings, their difference says very precisely how the robot moved.

## Decision

EKF and UKF take an `ErrorPersistence`. With `LastingErrors(share, duration)` the noise `R` splits into a part that lasts and one that is fresh. The lasting error of each landmark's sightings, by sensor, becomes a variable of the state. It fades by `exp(-1/duration)` per motion while new error comes in, and it leaves the state once it is forgotten. The default is `IndependentErrors`, and nothing changes.

A landmark placed by a single sighting is off by that sighting's lasting error, so the two enter the state correlated. An error may therefore only leave when nothing depends on it any more, not merely when nothing is known of it.

## Alternatives

| Alternative                                  | Why not                                                                                  |
| -------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Subtract successive sightings of a landmark  | Equivalent for constant errors, but needs the previous pose and a sighting at every step |
| One error for the whole sensor               | On MRCLAM the errors differ from landmark to landmark                                    |

## Consequences

- With simulated errors of this kind the pose NEES is 2.8 ± 0.1, where 3 is right. Ignoring them it is 7, and the path error is about 15% larger.
- On the MRCLAM recordings it is a compromise: slightly more accurate than dropping sightings, and less honest about the error. See the [results](../results/mrclam.md).
- The state grows by one small vector for each landmark seen lately, and updates get slower accordingly.
- `share` and `duration` have to be known. A recording with ground truth shows them.
- `duration` counts motions, not seconds, because motion models need not know the time.
- FastSLAM and GraphSLAM do not have this. In a graph it would be a variable per landmark and pose.
- Association still judges a sighting by the whole of `R`, as if nothing were known of its error. That is on the safe side.
