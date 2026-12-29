# 7. Associate with the uncertainty there is

**Status:** accepted

## Context

GraphSLAM and FastSLAM created many more duplicates than the Kalman filters, with the same associators. We counted, for each new landmark, whether the true one was already in the map (nearest-neighbour scenario of the 2D benchmark, six to eight development seeds from 100 upwards, which are not the seeds of the published results):

| Setting                                                   | Duplicates created per run |
| --------------------------------------------------------- | -------------------------: |
| GraphSLAM, optimised every 20 updates                     |                       11.7 |
| … plus one Levenberg-Marquardt iteration on every update  |                        0.5 |
| FastSLAM 1.0, associating at the sampled pose             |          16.4 per particle |
| … associating before sampling                             |                       11.3 |
| … and with the spread of the particles added to the gates |                       10.4 |
| FastSLAM 2.0, which always associated before sampling     |                        5.1 |
| … with the spread of the particles added to the gates     |                        2.2 |

Two sensors introducing the same landmark in one batch, which we also suspected, happens less than once per run.

## Decision

**GraphSLAM** was stale. Its marginals counted all measurements, but its values had not moved to where these measurements put them. It was sure of a wrong pose. `interim_optimizer` runs a cheap optimiser on the updates between full optimisations.

**FastSLAM** left uncertainty out in two ways. `LateMotionProposal` associates before the pose is sampled, so that the gates include the motion noise. `SharedDrift` gating adds the spread of the particles to the gates.

Both are options. Without them the estimators behave as before, which is right with known correspondence, where gates don't matter and the extra optimisation costs time.

Gates themselves are now probabilities, turned into a distance for the dimension of each reading. The old fixed distances were right for 2D readings only.

## Consequences

- GraphSLAM's duplicates are mostly prevented, rather than merged afterwards.
- FastSLAM's are only reduced, and its trajectory does not get better ([results](../results/data-association.md)). Tight gates were not the main cause: a particle has often drifted too far from its own early map when a long loop closes. Going from 20 to 100 particles did not help either. Giving unmatched readings the weight of a match at the edge of the gate was tried as well, and changed nothing measurable.
- `SharedDrift` is a heuristic. It treats the particles as a sample of where the robot may be, which stops being true once they have all descended from one ancestor.
