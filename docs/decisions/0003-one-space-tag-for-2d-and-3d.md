# 3. One space tag for 2D and 3D

**Status:** accepted

## Context

`SE2`, `Point2` and fixed 2D array shapes were written into almost every module, although hardly any of that code depends on the dimension. An EKF update is the same in the plane and in space.

We want one copy of every estimator, associator and sensor. We also want to keep what [0002](0002-frames-live-on-geometry-not-arrays.md) gave us, frames checked statically, and add the same for dimensions: a 3D sensor in a 2D estimator should be a type error.

The obvious way to write this is "generic over the pose class `P`", with `P[WorldFrame, BodyFrame]` for the robot pose. Python can't express it. A type parameter can't itself take parameters.

## Decision

A **space tag**, in the style of the frame tags: `Planar` and `Spatial` are empty classes under `Space`. The abstract `Pose[S, To, From]` and `Point[S, F]` carry it, and generic code is written against those. `SE2` and `Point2` are the `Planar` case, `SE3` and `Point3` the `Spatial` one. Each generic class gains one parameter, `S`. Stateless strategies such as associators, optimisers and initialisers have generic methods instead, so one instance serves both spaces.

**At run time** a tag is gone, so code can't look up which class to create. Everything that lives in one space (poses, motion models, measurement models) is `Situated[S]` and has a `geometry`, which makes the identity pose or a point from a vector. A class gets it by mixing in `InPlane` or `InSpace`. Sizes come from the values themselves: every pose and point knows its `DOF`.

**From generic to concrete**, `SE2.of(pose)` and `Point2.of(point)` give access to `x`, `y` and `theta`. The type checker can't know that every `Pose[Planar, ...]` is an `SE2`. The conversion holds for any planar pose, going through `exp` and `log` if need be, so it needs no cast and can't fail.

## Alternatives

| Alternative                                                     | Why not                                                                                                                                             |
| --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| A type parameter for the pose class and one for the point class | Either the frames are lost, because `P` can't take them, or every distinct frame pair needs its own parameter. Nothing ties the pose to the point.  |
| The dimension as an integer, `Pose[Literal[3], ...]`            | Pose and point sizes are linked (3 and 2, 6 and 3), and types can't state that link without dimension arithmetic. A named space says what is meant. |
| Always compute in 3D, and treat 2D as a special case            | The plane would pay for 6×6 matrices, and its covariances would be singular in the unused directions.                                               |
| Separate 2D and 3D classes                                      | Every algorithm written twice.                                                                                                                      |
| Bundle the types in a class with associated types               | Python has no associated types.                                                                                                                     |

## Consequences

- A new space needs a tag, a pose, a point and a `Geometry`. No estimator changes.
- Results of generic code are typed `Pose[Planar, ...]`, so reading `x` or `theta` from an estimate takes `SE2.of(...)`. `position`, `distance_to` and `angle_to` work without it.
- Matrices that cross module boundaries are typed `Matrix`, no longer `Mat3` or `Mat2x3`, because their size depends on `S`. Their rank is still checked, their exact size only where a class checks it itself.
- A concrete pose repeats a few one-line methods, such as `__matmul__`, only to narrow the return type. That keeps `SE2 @ SE2` an `SE2`.
- A direction in space has no preferred tangent axes, unlike every 2D measurement. A `Measurement` can therefore define `residual` separately from `ominus`, so that a sigma-point filter averages residuals along one set of axes.
- In 2D the numbers are the same as before. The 2D comparison example takes about 4% longer in total. GraphSLAM with a bearing-only camera is the worst case, at about 24%.
