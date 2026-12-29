# 2. Frames live on geometry, not on arrays

**Status:** accepted

## Context

Mixing up coordinate frames is one of the easiest mistakes to make in SLAM, and one of the hardest to spot: the code runs, and the map is quietly wrong. We want the type checker to catch it.

The arrays come from [typingkit](https://github.com/AshrithSagar/typingkit), whose `TypedNDArray` is generic over shape and dtype. It has no slot for a frame.

## Decision

Frame tags go on the geometric types built from arrays: `Point2[WorldFrame]`, `SE2[WorldFrame, BodyFrame]`. Those are what cross module boundaries. Bare arrays are only used inside a computation, where the frame is clear from the few lines around it.

A tag is an empty class. It is never created and costs nothing at run time.

## Consequences

- `SE2[WorldFrame, BodyFrame] @ SE2[BodyFrame, SensorFrame]` gives an `SE2[WorldFrame, SensorFrame]`. The other order is a type error.
- Inside a function that works on raw arrays, the frame is a convention stated in the docstring, and nothing checks it.
- Sizes that grow while running, such as a filter's joint covariance, can't be checked statically either. Those arrays are only checked for rank, and the classes that own them check the size.
