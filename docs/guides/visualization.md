# Visualization

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/run-dark.gif">
  <img alt="EKF-SLAM drives one lap. The ellipses grow until the first landmark is seen again, then shrink all at once." src="../assets/run-light.gif">
</picture>

Plotting needs the `viz` extra:

```sh
uv sync --extra viz        # in this repository
uv add "slamkit[viz] @ git+https://github.com/AshrithSagar/SLAMkit.git" # elsewhere
```

Every picture on this page comes from one command, which takes about three minutes. Name the ones you want after `--only` to draw fewer.

```sh
uv run --extra viz python examples/visualize.py --out docs/assets
```

**The 2D pictures show one hand-picked run.** All of them use seed 2, chosen from seeds 0 to 11 because it makes a clear picture: dead reckoning drifts far, and the EKF corrects most of it. The errors below are position RMSE over the whole path.

|                    | Seed 2 | Median of 12 | Range of 12    |
| ------------------ | ------ | ------------ | -------------- |
| Dead reckoning     | 2.69 m | 1.66 m       | 0.86 to 3.75 m |
| EKF-SLAM           | 1.04 m | 0.98 m       | 0.42 to 2.21 m |
| Average NEES (EKF) | 3.5    | 3.0          | 1.6 to 9.8     |

On 4 of the 12 seeds (3, 5, 10 and 11) the EKF's path was worse than dead reckoning, on seed 5 only slightly. On seed 1 the two were level. We surveyed only the EKF, so these pictures don't rank the estimators.

## From a run to a picture

Record a run, describe a figure, render it. `motion`, `associator` and `dataset` are those of [Getting started](../getting-started.md):

```python
from pathlib import Path

from slamkit.core import Planar
from slamkit.motion import Odometry
from slamkit.visualization import BeliefRecorder, GaussianSource, Theme, TopView
from slamkit.visualization.figures import Setting, TrajectoryFigure
from slamkit.visualization.rendering.matplotlib import MatplotlibRenderer

source = GaussianSource(EkfSlam(motion, associator))
recording = BeliefRecorder[Planar, Odometry].record(source, dataset)

setting = Setting[Planar].of(dataset, motion, TopView())  # truth and dead reckoning
figure = TrajectoryFigure(setting, recording).build()

MatplotlibRenderer(Theme.light()).save(figure, Path("trajectory.svg"))
```

The source has to match the estimator:

| Estimator            | Source           | What it adds to pose and map                          |
| -------------------- | ---------------- | ----------------------------------------------------- |
| `EkfSlam`, `UkfSlam` | `GaussianSource` | a confidence region for the pose and each landmark    |
| `FastSlam`           | `ParticleSource` | every particle's pose, weight and landmarks           |
| `GraphSlam`          | `GraphSource`    | the constraints, and which of them are strained       |
| any other            | `EstimateSource` | nothing; it uses only `estimate()`                    |

`GraphSource(slam, covariances=True)` adds confidence regions too. That inverts the whole system at every recorded step, so combine it with `record(..., every=n)`. A step only has regions if the graph was solved in it, so let `n` be a multiple of `optimize_every`.

If you run the estimator yourself, pass the recorder to the runner: `SlamRunner(slam, observers=[BeliefRecorder(source)])`.

## The figures

### Uncertainty and loop closure

`SnapshotFigure` shows one run at the steps you name. When the robot sees an old landmark again, its own uncertainty drops. So does that of landmarks it can no longer see, because their errors are correlated with its own.

![An EKF one step before and five steps after closing a loop](../assets/loop-closure-light.png)

`TrajectoryFigure` shows the end of a run, with a line from each mapped landmark to the true one.

![Trajectory and map of EKF-SLAM](../assets/trajectory-light.png)

### Particles

For a particle filter, uncertainty is disagreement. Each blue dot is one particle's position, each green dot one particle's idea of a landmark. `window` zooms in on the robot.

![FastSLAM particles at four moments](../assets/particles-light.png)

### Factor graphs

`OptimizationFigure` takes two snapshots of a graph. Constraints whose residual is beyond 3σ are orange.

![A factor graph before and after optimisation](../assets/graph-light.png)

### Comparing estimators

`ComparisonFigure` draws one panel per estimator, all at the same scale. The error is the position RMSE over the whole path. Filters pay for their early mistakes here, because they never go back to correct a pose.

![Five estimators and dead reckoning on one dataset](../assets/comparison-light.png)

### Consistency

`ConsistencyFigure` asks whether a filter knows how wrong it is. Errors are in the robot's own frame, and should stay inside their ±3σ band. NEES is the squared error in units of the claimed covariance. It should be near the number of degrees of freedom, which is 3 in the plane.

![Pose errors and NEES of an EKF and a UKF](../assets/consistency-light.png)

This run looks healthy. Others on the same course don't: the average NEES reaches 9.8 on seed 3, which means the EKF was far too sure of itself. See the survey at the top of this page.

### Space

The same classes draw 3D runs. Only the view changes, from `TopView()` to `OrbitView(azimuth, elevation)`. Stems and shadows on the floor show where things are in depth.

![GraphSLAM on a helix](../assets/helix-light.png)

## Interactive pages and films

Every figure can also be drawn by the other renderer:

```python
from slamkit.visualization.rendering.plotly import PlotlyRenderer

PlotlyRenderer(Theme.dark()).save(figure, Path("trajectory.html"))
```

The page works offline and is about 5 MB. With `embed_library=False` it is a few hundred kilobytes, but loads Plotly from the web when opened. An example is [helix-light.html](../assets/helix-light.html); download it to open it. `render` returns Plotly's JSON, which `plotly.graph_objects.Figure(...)` accepts in a notebook.

`RunAnimation` builds a film. The file name decides the format, and `.mp4` needs `ffmpeg`:

```python
from slamkit.visualization.figures import RunAnimation

film = RunAnimation(setting, recording, events={20: "half way"}, stride=8).build()
MatplotlibRenderer(Theme.dark(), dpi=100).animate(film, Path("run.gif"))
```

## Your own

- **A figure.** Subclass `FigureBuilder` and return a `Figure` of `Scene`s and `Chart`s. Give elements a `Role`, not a colour.
- **A look.** `Theme.light().restyled(Role.ESTIMATE, Style("#7a3cff"))` changes one role everywhere. A `Theme` can also be built from scratch.
- **A backend.** Write a `BeliefSource` whose `snapshot` copies what the estimator believes. If a pose and landmarks are not all there is to see, subclass `Belief` and return the rest from `structure`.
- **A library.** Subclass `Renderer`, and `Painter` for the elements of a scene.

The reasons behind this structure are in [decision 5](../decisions/0005-figures-are-data.md).
