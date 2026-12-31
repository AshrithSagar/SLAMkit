# 11. Observations hide their measurement type

**Status:** accepted

## Context

A robot with a lidar and a camera produces two kinds of reading in one batch. The kind matters to the sensor model and to nobody else, yet an estimator that is handed a list of readings needs a type for it. In the first draft that type was `Any` ([decision 1](0001-cut-along-concepts-not-algorithms.md)).

## Decision

`PointObservation[S, M]` keeps a reading together with the sensor that made it, so the two always match. Its base, `Observation[S]`, does not mention `M`. It offers only operations whose results are plain vectors, matrices, points, rays and spheres: `residual`, `linearize`, `initialize_landmark`, `ray`, `sphere` and `covers`. Estimators, associators and initialisers see the base.

The identity of the landmark is not part of the reading. It is an optional `tag`, which an associator may use or ignore.

## Consequences

- One batch can mix any sensors, with no `Any` and no `isinstance` in an estimator.
- A new sensor changes no estimator.
- What estimators can ask is limited to these methods. When one needs something new, every kind of observation has to be able to answer it. `covers` was added like that, for map managers.
- Every observation is of one point landmark. Lines, planes or whole scans need an interface of their own.
- A sensor need not have an answer to everything. `initialize_landmark`, `ray` and `sphere` may return `None`. At first `ray` was required, and a sensor that measures only a distance did not fit.
