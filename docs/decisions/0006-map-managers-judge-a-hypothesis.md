# 6. Map managers judge a map hypothesis

**Status:** accepted

## Context

An associator decides once, when a reading arrives, and nothing revisits the decision. A reading of an old landmark from a pose that has drifted starts a new landmark, and the map keeps both from then on. No backend could merge two landmarks or remove one.

What to do about it is a matter of policy: some robots want a clean map, some want every landmark they ever glimpsed. What merging _means_ depends on the backend.

## Decision

The two are separated. A `MapManager` holds the policy. The estimator runs it after every update. It sees only a `MapHypothesis`, so one manager works for every backend and in both spaces, just as an associator does. `KeepEverything` is the default, so nothing changes unless asked for. `ManagerSequence` runs several in order:

| Manager              | What it does                                                                                          |
| -------------------- | ----------------------------------------------------------------------------------------------------- |
| `MahalanobisMerging` | Merges landmarks whose difference is zero within its uncertainty, correlation included.               |
| `Confirmation`       | Confirms a provisional landmark after enough sightings.                                               |
| `UnseenPruning`      | Removes landmarks that keep being missed in plain view.                                               |
| `SparsePruning`      | Removes landmarks that are not confirmed in time.                                                     |

The hypothesis carries the operations out, each backend exactly in its own terms:

- **Gaussian:** a Kalman update with the noise-free measurement "the difference is zero", then one landmark is marginalised out. This also corrects the pose and the rest of the map.
- **Graph:** the readings of one landmark are re-keyed to the other, and the graph is solved again. The result is the same as if association had been right from the start. It is solved after _every_ merge, not once at the end: each merge moves the others, and the next pair has to be judged by where they are now.
- **Particle:** the product of the two Gaussians, which are independent given the trajectory. The integral of that product goes into the particle's weight.

That last part took a second attempt. At first the weight stayed as it was, although the readings of a duplicate had never been compared with the original. A weight is the likelihood of a particle's readings, given its trajectory and its matches. The readings that introduce a landmark count as one, because there is nothing to compare them with. When two landmarks become one, that has to be made up for, by two factors:

- how likely the two positions are to be one, `N(l_a - l_b; 0, S_a + S_b)`;
- how likely the readings that introduced the later one were, for a landmark that could be anywhere. This turns a density over positions into one over readings. For a range-bearing reading it is the range.

With both, a particle that merged weighs the same as one on the same trajectory that matched at once, up to linearisation. Without the second, the two would differ by a factor of the range, in whatever unit it is measured.

Evidence is kept in a `LandmarkTrack`: sightings, misses, and _rivals_. Rivals are landmarks that one sensor saw in the same batch. They are never merged, however close, because a sensor sees each landmark once. Two _different_ sensors in one batch prove nothing of the kind: their readings may well be of one landmark.

A miss counts only if the sensor reported something in that update, and had the landmark in view at every sigma point of the joint uncertainty. Whether it is in view is a question to the observation (`covers`), so managers need not be told which sensors there are.

## Consequences

- An estimate says which of its landmarks are `provisional`, and `confirmed()` leaves them out.
- Merging helps a particle filter little. A particle's landmarks don't share the drift of its trajectory in their covariances, so a duplicate from before a loop looks certain to be elsewhere. There, pruning does the work: the old copy is missed until it goes. This tidies the map without repairing the trajectory. In 28 of the 40 FastSLAM runs of the 2D benchmark no particle merges anything, so getting the weight right hardly changed the [results](../results/data-association.md).
- Removing a landmark leaves the particle's weight alone. The weight is about readings, and these were made. So a particle whose duplicate outlives the original never pays for having missed it, while one that merges the two does.
- A graph that the caller optimises (`optimize_every=0`) is not solved after a merge either. A merging manager then works with positions that are out of date after its first merge.
- Removing a confirmed landmark (`confirmed_patience`) can remove a true one, and in a particle filter often the better placed of two copies. It is off by default.
- Removing a landmark from a graph also removes its readings. A filter can't take back what a reading has taught it.
