# Decisions

Why the library is the way it is: what the problem was, what was decided, and what it costs.

| No. | Decision | In one sentence |
| --- | -------- | --------------- |
| 1 | [Cut along concepts, not algorithms](0001-cut-along-concepts-not-algorithms.md) | Motion, sensing, association and initialisation are written once; an algorithm is a composition of them |
| 2 | [Frames live on geometry, not on arrays](0002-frames-live-on-geometry-not-arrays.md) | Points and poses carry their frames as types; bare arrays do not |
| 3 | [One space tag for 2D and 3D](0003-one-space-tag-for-2d-and-3d.md) | `Planar` or `Spatial` is one type parameter, and every estimator serves both |
| 4 | [g2o edges are between-factors](0004-g2o-edges-are-between-factors.md) | Information matrices are converted; there is no second kind of factor |
| 5 | [Figures are data, renderers draw them](0005-figures-are-data.md) | Record, describe and render are separate steps |
| 6 | [Map managers judge a map hypothesis](0006-map-managers-judge-a-hypothesis.md) | What stays in the map is a policy; each backend merges and removes in its own exact way |
| 7 | [Associate with the uncertainty there is](0007-associate-with-the-uncertainty-there-is.md) | Graphs were stale and particles too sure of themselves; there are options for both |
| 8 | [Clone the poses that pending landmarks were seen from](0008-clone-the-poses-pending-landmarks-were-seen-from.md) | A Kalman filter keeps a past pose as long as a landmark still waiting depends on it |
| 9 | [Everything is a manifold](0009-everything-is-a-manifold.md) | Poses, points and readings share ⊕ and ⊖ |
| 10 | [Motion models are body-frame increments](0010-motion-models-are-body-frame-increments.md) | A model is an increment and its covariance; the rest is derived |
| 11 | [Observations hide their measurement type](0011-observations-hide-their-measurement-type.md) | Estimators take any mix of sensors without knowing the kinds |
| 12 | [One association context for every backend](0012-one-association-context-for-every-backend.md) | Associators ask two questions that every backend can answer |
| 13 | [The linearizer separates EKF and UKF](0013-the-linearizer-separates-ekf-and-ukf.md) | Analytic derivatives or sigma points, same filter |
| 14 | [Landmark initialisation is a strategy of its own](0014-initialisation-is-a-strategy-of-its-own.md) | Sightings wait in one place until an initialiser can place the landmark, at once or by triangulation |
| 15 | [Damp every variable the same](0015-damp-every-variable-the-same.md) | Scaled damping holds back the very motion that closes a loop |
| 16 | [Drop sightings whose errors repeat](0016-drop-sightings-whose-errors-repeat.md) | Counting one error many times makes a filter far too sure |
| 17 | [Estimate sensor errors that last](0017-estimate-errors-that-last.md) | Keeps the information that dropping sightings throws away |
| 18 | [Wait until the mirror image fits worse](0018-wait-until-the-mirror-image-fits-worse.md) | Distances from a straight path fit two places, and choosing the wrong one cannot be undone |
| 19 | [A smoother remembers, an optimiser does not](0019-a-smoother-remembers-an-optimizer-does-not.md) | iSAM2 needs state for each graph, and a strategy object should not hold any |
