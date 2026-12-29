# 15. Damp every variable the same

**Status:** accepted

## Context

Levenberg-Marquardt adds something to the diagonal of `H` to keep a step short. It used to add `λ diag(H)`, Marquardt's version, which does not depend on the units.

On the published pose graphs that was slow, and sometimes wrong. MIT, started from the same poses, stopped at an error of 92 after 50 iterations, where GTSAM reached 20.6 in 6. Manhattan took 26 iterations instead of 4.

The reason is the shape of a pose graph. Each pose is held tightly by its neighbours, so every entry of `diag(H)` is large. Bending the whole chain still costs almost nothing, and that is the motion that closes a loop. Damping in proportion to `diag(H)` holds back exactly this motion.

## Decision

How `λ` is spread over the variables is a strategy, `Damping`. `UniformDamping` adds `λ I` and is the default. `ScaledDamping` is what there was before.

A `LinearSystem` is given the vector to add and knows nothing of `λ`.

## Consequences

- The graphs in the [results](../results/pose-graphs.md) need fewer iterations, with one exception (10 instead of 9 on `smallGrid3D`).
- `λ I` adds metres to radians, so the unit of length matters now. In a map in millimetres, `initial_damping` would need another value.
- GraphSLAM in the simulated benchmark gives the same averages, except in one scenario: 3D with nearest-neighbour association. Of ten seeds there, nine are the same. On seed 2 a different step tipped a match, and the pose NEES rose from 14 to 62. Nothing here can undo a wrong match.
