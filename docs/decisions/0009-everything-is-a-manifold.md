# 9. Everything is a manifold

**Status:** accepted

## Context

Headings wrap around and rotations compose. An estimator that adds and subtracts them like plain numbers is wrong near ±π. Handling that where it comes up means handling it in every innovation, every correction and every average, once per estimator and once more per dimension. It is easy to miss one, and the error shows only when a robot happens to face backwards.

## Decision

Every value that is estimated or measured implements `Manifold`: `oplus` moves it along a tangent vector, `ominus` gives the tangent vector between two values. Poses, points and readings alike. Estimators use these two and nothing else, so a wrap-around lives in the value type it belongs to.

Steps are always taken on the right, `T ⊕ δ = T · Exp(δ)`, with translation before rotation. Every Jacobian and every pose covariance in the library uses this convention.

`Manifold[T]` names the implementing type as its parameter, instead of using `Self`. `ominus` must take exactly the same type, frames included, and pyright rejects a `Self`-typed parameter as an unsafe override.

## Consequences

- The Kalman correction, the Gauss-Newton step, `ManifoldMean` and `NumericalJacobian` each exist once, for all types and both spaces.
- The Gaussian filters are error-state filters: the covariance is in the tangent space, and corrections are retracted.
- Covariances of poses are in the robot's own frame. Plotting one, or comparing it with another library's, takes a rotation first.
- Every pose and every landmark is an object of its own, not a row in one large array. That is clear to read and check, and slow in Python.
- A curved _measurement_ space needs more than two operations. Residuals that get averaged must share their axes, so `Measurement` also has `residual` ([decision 3](0003-one-space-tag-for-2d-and-3d.md)).
