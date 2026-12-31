# 19. A smoother remembers, an optimiser does not

**Status:** accepted

## Context

An `Optimizer` gets a graph and values and returns better values. It keeps nothing, so one instance can serve many graphs, and its methods are generic in the space.

iSAM2 only makes sense if it remembers: the linearised factors, the points where that was done, the elimination. That belongs to one graph in one space. An `Optimizer` that held it could be used for one graph only without saying so, and its type could not say which space its values are from.

## Decision

`GraphSlam` takes a `SmoothingStrategy`, whose only method makes a `Smoother[S]` for one graph. The strategy is the choice, the smoother is the memory.

- `Optimizer` is a strategy. Its smoother solves everything again, as before.
- `Isam2` is one too. Its `IncrementalSmoother` holds a `BayesTree`.

A smoother is given the whole graph and all values at every call, and finds out itself what is new, changed or gone. Factors and values are immutable, so comparing identities is enough. `GraphSlam` therefore treats both alike, and merging or removing landmarks needs no special case.

It also answers for the marginal covariances. An optimiser factorises the whole system for them. The tree only looks at the variables asked for and those above them.

The tree has one variable per node, where the paper has cliques. That gives the same numbers and is much shorter, and it is somewhat slower.

## Consequences

- Any estimator setting works with iSAM2, map managers and robust losses included.
- With thresholds near zero it finds the batch optimum after every step. On a simulated planar run it then agreed with GTSAM's iSAM2 to 10⁻¹⁰ in the trajectory, and to 10⁻¹³ in the covariance of the last pose.
- `relinearization_threshold` is 0.02, not the customary 0.1. In eight simulated runs in space, looked at after every sixth step, the error was at most 1.14 times the least possible with 0.02, and 7.6 times with 0.1.
- Finding the changes means looking at every factor and value once. That is far cheaper than linearising them, but it does grow with the graph.
- The errors in its `OptimizationResult` are those of the linearised problem. `graph.error(values)` gives the true one.
- There is no damping. From a bad start, solve once with `LevenbergMarquardt`.
