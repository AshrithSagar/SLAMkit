# 13. The linearizer separates EKF and UKF

**Status:** accepted

## Context

The first version had an EKF only. In textbooks the UKF looks like a different algorithm, with sigma points of the whole state and update equations of its own. Written that way, everything around it would exist twice: how the state grows, associates, merges and drops landmarks.

## Decision

A Gaussian filter needs a linear model of the motion and of each reading. Where that model comes from is the only difference, and it is a strategy, the `Linearizer`:

- `AnalyticLinearizer` takes the derivatives at the mean. That is the EKF.
- `UnscentedLinearizer` fits a line through sigma points spread over the current uncertainty, and adds what the line misses to the noise. That is the UKF: with this line and this noise, the ordinary Kalman equations give the UKF's update.

`GaussianSlam` has the equations. `EkfSlam` and `UkfSlam` only choose a linearizer.

## Consequences

- Both filters share the state, the association and the map management.
- Sigma points are drawn only over the variables a model uses: the pose, or the pose and one landmark. Their number does not grow with the map.
- The UKF never evaluates a derivative, so a model can be tried before its Jacobians exist.
- The UKF is still several times slower than the EKF here, because it evaluates each reading at 11 points in 2D and 19 in 3D.
- The iterated EKF fits in too, as `IteratedLinearizer`. It searches for the best place to linearise a reading and returns the model found there, written as a function of the correction of the prediction. The filter's ordinary update then takes the last step of the search. Only the pose and one landmark have to be searched over, because the rest of the state follows them linearly.
- Readings are folded in one after another. A variant that needs the whole batch at once does not fit into a `Linearizer`.
