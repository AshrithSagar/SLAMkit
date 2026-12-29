# 10. Motion models are body-frame increments

**Status:** accepted

## Context

Each backend asks something else of a motion model. The EKF wants a prediction and its Jacobian, a particle filter wants random draws, a graph wants a measured relative pose with its covariance. A model that has to supply all of these has several places in which to contradict itself, and then the estimators no longer solve the same problem.

## Decision

A model supplies two things: the increment `Δ(u)` and its covariance `Q(u)`. The base class derives the rest from

```text
x_t = x_{t-1} · Δ(u) · Exp(w),   w ~ N(0, Q(u))
```

The Jacobian with respect to the old pose is `Ad(Δ⁻¹)` for any increment, so no model has to derive one. The noise acts on the right, in the frame the robot arrives in. That is the tangent space in which pose covariances are kept everywhere.

## Consequences

- A new model is two methods, and works with every backend and the simulator.
- All backends use exactly the same `Δ` and `Q`, so comparing them is fair.
- Noise must be Gaussian and small enough for one tangent space. Noise that enters elsewhere, such as on wheel speeds, has to be carried into the new body frame. `UnicycleMotionModel` does this with the right Jacobian.
- The increment depends on the control alone. A model whose motion depends on where the robot is, on a slope for instance, does not fit.
- The state is a pose and nothing more. Velocities or sensor biases, as inertial navigation needs them, have no place.
