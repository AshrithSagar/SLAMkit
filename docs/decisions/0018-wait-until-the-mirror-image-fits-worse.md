# 18. Wait until the mirror image fits worse

**Status:** accepted

## Context

A sensor that measures only a distance leaves the landmark on a circle. Distances from several places on a straight line fit two landmarks equally well, one on each side of it. A real path is never quite straight, so one of them always fits a little better, and at first that is chance.

The other possible answers were to put both landmarks into the map and drop one later, or to start with a ring of hypotheses. Both need an estimator that can hold several versions of one landmark. None here can, and a filter that has chosen the wrong side does not find back.

## Decision

`TrilateratingInitializer` places a landmark once it is known well enough *and* its mirror image has been refined as well and fits clearly worse. How much worse is `min_advantage`, in squared standard deviations. If the readings fit worse than their noise allows, the poses must be off, and more is asked for in proportion.

The refinement, the dependence on the poses and the constraint on them are the same as for bearings. They moved to `DelayedInitializer`, and triangulation and trilateration only say where the landmark may be and when to believe it.

It is not in `FallbackInitializer.standard()`. A robot with a range-only sensor has to ask for it.

## Consequences

- Range-only sensors work with every estimator, in the plane and in space.
- The initialiser takes the poses as given and does not know how far the odometry has drifted. If the path bends less than that, it can still choose the wrong side. With `min_advantage` 9 that happened to 1 of 196 landmarks in the plane, with 25, the default, to none of 193. In space it stays common if the odometry is poor.
- On a straight path landmarks are never placed, and their readings are not used meanwhile.
- With the default initialiser, landmarks seen only by such a sensor wait for ever, without a warning.
