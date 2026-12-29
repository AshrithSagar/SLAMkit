# Map management

**In short.** An associator decides once and never looks back, so a map collects mistakes: two landmarks that are one, and landmarks that were never there. A map manager looks at the map after every update, merges what cannot be told apart and removes what keeps failing to show up. By default there is none, and everything stays.

## The managers

| Manager              | What it does                                                             | Settings                                      |
| -------------------- | ------------------------------------------------------------------------ | --------------------------------------------- |
| `KeepEverything`     | Nothing. The default                                                     |                                               |
| `MahalanobisMerging` | Merges two landmarks if their difference is zero within its uncertainty  | `confidence`, 0.95                            |
| `Confirmation`       | Confirms a landmark once it was seen in enough updates                   | `min_sightings`, 3                            |
| `UnseenPruning`      | Removes a landmark that is missed again and again in plain view          | `patience`, 3; `confirmed_patience`, off      |
| `SparsePruning`      | Removes a landmark that is still not confirmed after some time           | `within`, 10                                  |
| `ManagerSequence`    | Runs several, in the given order                                         | the managers                                  |

```python
import numpy as np

from slamkit.association import NearestNeighbor
from slamkit.estimation import (
    Confirmation,
    EkfSlam,
    KeepEverything,
    MahalanobisMerging,
    ManagerSequence,
    UnseenPruning,
)
from slamkit.motion import OdometryMotionModel
from slamkit.pipeline import SlamRunner
from slamkit.sensing import PointSensor, RangeBearingModel, SensingRange
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

rng = np.random.default_rng(10)
motion = OdometryMotionModel(drift_per_meter=0.02)
lidar = PointSensor(
    "lidar", RangeBearingModel(0.15, 0.035), sensing_range=SensingRange(max_range=8.0)
)
world = LandmarkWorld.uniform(15, rng, x_range=(-12.0, 12.0), y_range=(-4.0, 20.0))
path = CircularPath(radius=8.0, steps_per_loop=40, loops=2)
dataset = Simulator(world, motion, [lidar], rng, tag_observations=False).run(
    path.odometry()
)

tidy = ManagerSequence(
    MahalanobisMerging(confidence=0.99), Confirmation(), UnseenPruning()
)
for manager in (KeepEverything(), tidy):
    slam = EkfSlam(motion, NearestNeighbor(), map_manager=manager)
    final = SlamRunner(slam, runtime_checks=False).run(dataset).final
    print(len(final.landmarks), "landmarks,", len(final.provisional), "provisional")
```

```text
16 landmarks, 0 provisional
15 landmarks, 0 provisional
```

The world has 15 landmarks. We picked this seed because the EKF makes a duplicate here, which it does on one of the seeds 0 to 15. It makes few to begin with; [other estimators make many](../results/data-association.md).

## Provisional and confirmed

With any manager that confirms or prunes, a new landmark starts out _provisional_: a claim made by one reading. An estimate lists those in `provisional`, and `estimate.confirmed()` leaves them out. Use that for anything that relies on the map, such as planning a path.

Put `Confirmation` in the sequence if you use a pruner. Without it nothing is ever confirmed: `UnseenPruning` then uses the short patience for every landmark, and `SparsePruning` removes them all in the end.

## Evidence

Managers decide from a landmark's `LandmarkTrack`: in how many updates it was seen (by however many sensors), how often it was missed since, and its _rivals_. Rivals are landmarks that one sensor saw in the same batch. A sensor sees each landmark once, so rivals are different landmarks and are never merged, however close they are.

A miss is only counted if a sensor that reported something had the landmark in view. "In view" has to hold for the whole uncertainty of the pose and the landmark, not only for the best estimate.

## What merging means

| Backend   | Merging two landmarks                                                                          |
| --------- | ---------------------------------------------------------------------------------------------- |
| EKF, UKF  | A Kalman update with the exact measurement "their difference is zero", then one is dropped. The pose and the rest of the map are corrected too |
| GraphSLAM | The readings of one are given to the other, and the graph is solved again, as if it had been right all along. This happens after each merge, so that the next one is judged by the new positions |
| FastSLAM  | The product of the two Gaussians, in each particle by itself. The particle's weight becomes what it would be if it had matched at once: high if the two agree, low if they barely do |

## Limits

- **A wrong match stays.** Managers can join and remove landmarks, but not split them. A reading given to the wrong landmark has done its damage.
- **A filter cannot unlearn.** Removing a landmark from an EKF leaves behind what its readings did to the pose. A graph does take the readings out.
- **`confirmed_patience` can remove true landmarks.** In a particle filter that is often the better one of two copies.
- **FastSLAM gets the right count, not a better map.** See [the results](../results/data-association.md).

**See also:** [decision 6](../decisions/0006-map-managers-judge-a-hypothesis.md). **Next:** [The three beliefs](beliefs.md).
