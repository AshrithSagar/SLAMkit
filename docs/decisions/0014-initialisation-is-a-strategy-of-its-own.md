# 14. Landmark initialisation is a strategy of its own

**Status:** accepted

## Context

A range and a bearing fix a landmark at once. A bearing alone does not: the robot has to see it again from somewhere else. If the estimators dealt with that, each would need a list of landmarks it is waiting for and a triangulation of its own. If the sensors did, they would have to remember earlier readings.

## Decision

New landmarks go through a `LandmarkInitializer`. It gets every sighting of one pending landmark and returns a `LandmarkPlacement`, or `None` to keep waiting. It knows neither the estimator nor the kind of sensor. `MapHypothesis` holds the pending sightings, once for all backends.

Each `Sighting` carries an `anchor`, which only the estimator that made it understands: a pose key in a graph, a pose stamp in a Kalman filter, nothing in a particle. The type parameter `A` of `MapHypothesis[S, A]` keeps them apart.

The default is a composite. It places a landmark at once if one reading is enough, and triangulates otherwise.

## Consequences

- Lidars and cameras go through the same path, and a robot can carry both.
- When to trust a triangulation is decided in one place, and can be changed without touching an estimator.
- While a landmark is pending, its readings do not help the filter. [Decision 8](0008-clone-the-poses-pending-landmarks-were-seen-from.md) says why landmarks are not stored by inverse depth, which would avoid the wait, and how a filter keeps track of what a late landmark depends on.
- Sightings have to be told apart before the landmark is in the map, so delayed initialisation needs tags.
- At most 20 sightings are kept per landmark. Older ones are dropped.
