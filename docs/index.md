# SLAMkit

SLAMkit is a Python library for landmark-based SLAM: finding out where a robot is and what is around it, at the same time. EKF-, UKF-, FastSLAM and GraphSLAM are built from the same parts, in 2D and in 3D, and the type checker catches mixed-up coordinate frames.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/run-dark.gif">
  <img alt="EKF-SLAM drives one lap. The ellipses grow until the first landmark is seen again, then shrink all at once." src="assets/run-light.gif">
</picture>

It is meant for learning, for research and for comparing methods fairly. It is not fast, and it has not been run on real recordings yet. The [roadmap](roadmap.md) lists what is missing.

## Start here

- [Getting started](getting-started.md): install it, run it, read the output.
- [What SLAM is](concepts/slam.md): the problem, and what differs between its variants.

## Concepts

One idea per page, each with the code that belongs to it. They build on each other in this order.

1. [What SLAM is](concepts/slam.md)
2. [Manifolds, ⊕ and ⊖](concepts/manifolds.md)
3. [Frames and spaces as types](concepts/frames-and-spaces.md)
4. [Motion](concepts/motion.md)
5. [Sensing](concepts/sensing.md)
6. [Data association](concepts/data-association.md)
7. [Landmark initialisation](concepts/landmark-initialisation.md)
8. [Map management](concepts/map-management.md)
9. [The three beliefs](concepts/beliefs.md)

## Guides

- [Extending](guides/extending.md): your own sensor, motion model, associator or estimator.
- [Benchmarking](guides/benchmarking.md): compare estimators over many seeds.
- [Visualization](guides/visualization.md): figures and films of a run.
- [Datasets](guides/datasets.md): UTIAS MRCLAM logs and g2o pose graphs.

## Reference

- [Architecture](architecture.md): the packages and how they depend on each other.
- [Decisions](decisions/index.md): why things are the way they are.
- [Results](results/index.md): measurements, with the commands that made them.
- [Roadmap](roadmap.md): known limitations and next steps.

There is no generated API reference. The docstrings are written to be read; start with the one of the package you are interested in.
