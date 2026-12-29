# 8. Clone the poses that pending landmarks were seen from

**Status:** accepted

## Context

A bearing does not fix a landmark. The landmark waits until it has been seen from poses far enough apart, and is then triangulated from all of them.

The Kalman filters used to forget these poses. They took the pose errors behind the sightings to be independent of each other, and the new landmark to be independent of the pose and the map. Neither is true: neighbouring poses share most of their drift. Triangulation averaged the shared part away, and later sightings of the landmark then counted it as new information. We had called this conservative. It was the opposite: in space, the pose NEES was 59 where 6 is expected, and less noise did not help ([results](../results/bearing-only.md)).

## Decision

**The state keeps the poses it still needs** (stochastic cloning). A clone starts as a copy of the current pose. It does not move with the robot, but every correction reaches it. The `anchor` of a sighting is a `PoseStamp`, which names the pose. After each update the state clones the current pose if a pending sighting was made from it, and marginalises every clone that no pending sighting needs any more.

**The initialiser says what the landmark depends on.** It takes the poses as given and returns a `LandmarkPlacement`: the position, its Jacobian with respect to the pose of _each_ sighting, and the part of its covariance that comes from the readings. The filter works out the correlations, since only the filter knows how the poses are related. An undelayed landmark takes the same path, with one sighting from the current pose and no clone.

**What is left over is used too.** Three rays meet in a point only if their poses fit together. A placement therefore carries a `PoseConstraint`, the part of the readings that does not depend on where the landmark is, and the filter conditions on it. Without it the filter was consistent, but its covariance stayed 13 to 21% away from the graph's however small the noise. With it the gap goes to zero.

**The number of clones is bounded** by `max_past_poses` (20). Beyond that the oldest clone goes, together with the sightings made from it. Bearings without a tag need this most: each one starts a landmark of its own that is never placed.

Triangulation also became more careful. Rays that meet head-on count as having no parallax, because the landmark may be anywhere between the two viewpoints. The refinement is damped. A landmark that is not clearly in front of every viewpoint afterwards has to wait.

## Alternatives

| Alternative                                            | Why not                                                                                                                                  |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Keep the old way as a cheaper option                   | It is hardly cheaper: 0.24 s instead of 0.29 s for a 2D run, 0.52 s instead of 0.72 s in 3D. And it is wrong at every noise level.       |
| Inflate the covariance of the new landmark             | No factor is right for every drive, and the correlation would still be missing.                                                          |
| Inverse-depth landmarks, in the map from the first ray | Needs a second kind of landmark, which every associator, map manager and backend would have to know.                                     |
| Clone the pose whenever something is seen              | Most sightings are of mapped landmarks and need no clone. A clone is only made when an update ends with a sighting still pending.         |

## Consequences

- To first order the filter now has the same information as the graph. What remains is linearisation: the graph revisits it, the filter can't. At the noise of our benchmark that still makes the filter over-confident, though far less than before.
- Clones are part of `GaussianSlamState.covariance` and `dim`, and of nothing else. Estimates, associators, map managers and recordings don't see them.
- FastSLAM and GraphSLAM use only the position and, in FastSLAM, the readings' part of the covariance. In a particle past poses are facts, and the graph adds every sighting as a factor anyway.
- `Sighting` no longer has a `pose_covariance`, nor `MapHypothesis` a `current_pose_covariance`. An initialiser of your own has to return a `LandmarkPlacement`.
- A landmark placed by one range reading ignores bearings of it that were still pending. That is consistent, but gives them away.
