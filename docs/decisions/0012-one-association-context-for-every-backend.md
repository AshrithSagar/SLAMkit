# 12. One association context for every backend

**Status:** accepted

## Context

Associating a reading takes the uncertainty of the pose and the landmark, and each backend stores that differently. An associator written against one backend's state would have to be written three times.

At first the interface had a single question: the innovation of a reading if it were of a given landmark. Every backend computed the answer itself. That is enough for nearest neighbour. It is not enough for joint compatibility, which needs the covariance _between_ several innovations.

## Decision

An associator sees an `AssociationContext`, with two primitives that every backend can answer from what it has:

- `linearize`: the innovation and Jacobians of a reading, if it were of this landmark;
- `covariance`: the joint covariance of the pose and some landmarks.

The context works out single and joint innovations from these, once for all backends.

## Consequences

- Nearest neighbour and JCBB work with every backend, and backends got simpler: none of them computes an innovation covariance for association.
- A context can wrap another. `SharedDrift` widens the pose uncertainty this way, without any associator knowing.
- An associator's answer is as good as the covariance it is given. Where a backend leaves uncertainty out, association suffers ([decision 7](0007-associate-with-the-uncertainty-there-is.md)).
- Every pair of reading and landmark is evaluated by itself, in Python. In our benchmarks association takes most of the time when there are no tags.
- For a graph, `covariance` needs the inverse of the information matrix. It is kept until the graph changes, which is on every update.
- Beliefs are described by a covariance. A backend that cannot give one cannot use these associators.
