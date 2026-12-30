<h1 align="center">SLAMkit</h1>

<p align="center">Landmark SLAM in typed Python: EKF, UKF, FastSLAM and GraphSLAM built from the same parts, in 2D and 3D.</p>

<p align="center">
  <a href="https://github.com/AshrithSagar/SLAMkit/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/AshrithSagar/SLAMkit/actions/workflows/ci.yml/badge.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.14+" src="https://img.shields.io/badge/python-3.14+-3776AB?logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="docs/index.md"><img alt="Documentation" src="https://img.shields.io/badge/docs-Markdown-blue"></a>
  <br>
  <a href="src/slamkit/py.typed"><img alt="Typed (PEP 561)" src="https://img.shields.io/badge/typing-PEP_561-blue"></a>
  <a href="https://mypy-lang.org/"><img alt="mypy: strict" src="https://img.shields.io/badge/mypy-strict-2A6DB2"></a>
  <a href="https://docs.basedpyright.com/"><img alt="basedpyright: strict" src="https://img.shields.io/badge/basedpyright-strict-42B983"></a>
  <a href="https://docs.astral.sh/ruff/"><img alt="Code style: Ruff" src="https://img.shields.io/badge/code_style-Ruff-D7FF64?logo=ruff"></a>
  <a href="https://docs.astral.sh/uv/"><img alt="Managed with uv" src="https://img.shields.io/badge/managed_with-uv-DE5FE9?logo=uv"></a>
  <a href="https://docs.pytest.org/"><img alt="Tested with pytest" src="https://img.shields.io/badge/tested_with-pytest-0A9EDC?logo=pytest&logoColor=white"></a>
  <a href="https://www.conventionalcommits.org/"><img alt="Conventional Commits" src="https://img.shields.io/badge/commits-conventional-FE5196?logo=conventionalcommits&logoColor=white"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/run-dark.gif">
    <img alt="EKF-SLAM drives one lap among landmarks. Its uncertainty grows until it sees the first landmark again, then drops at once." src="docs/assets/run-light.gif">
  </picture>
</p>

SLAM is finding out where a robot is and what is around it, both at once. Its many variants share most of their parts: how the robot moves, what a sensor measures, which landmark was seen. SLAMkit writes each part once. A variant only adds how it stores what it believes.

That makes it good for learning, for trying ideas and for comparing methods fairly. It is a young research library, not a fast one, and has so far only run on simulated data.

## Example

```python
import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam, FastSlam, GraphSlam, UkfSlam
from slamkit.evaluation import Evaluator
from slamkit.motion import OdometryMotionModel
from slamkit.pipeline import SlamRunner
from slamkit.sensing import PointSensor, RangeBearingModel
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

rng = np.random.default_rng(0)
motion = OdometryMotionModel()
lidar = PointSensor("lidar", RangeBearingModel(range_std=0.1, bearing_std=0.02))
path = CircularPath(radius=6.0, steps_per_loop=40)
dataset = Simulator(LandmarkWorld.uniform(10, rng), motion, [lidar], rng).run(
    path.odometry()
)
truth = dataset.ground_truth
assert truth is not None

associator = KnownCorrespondence()
for slam in (
    EkfSlam(motion, associator),
    UkfSlam(motion, associator),
    FastSlam(motion, associator, rng, num_particles=20),
    GraphSlam(motion, associator, optimize_every=10),
):
    result = SlamRunner(slam, runtime_checks=False).run(dataset)
    report = Evaluator().evaluate(result, truth)
    print(f"{type(slam).__name__:<10} position error {report.position_rmse:.2f} m")
```

```text
EkfSlam    position error 0.15 m
UkfSlam    position error 0.15 m
FastSlam   position error 0.35 m
GraphSlam  position error 0.18 m
```

One run ranks nothing; see [Benchmarking](docs/guides/benchmarking.md).

## Install

Python 3.14 or newer. SLAMkit is not on PyPI, so install it from GitHub with [uv](https://docs.astral.sh/uv/):

```sh
uv add "slamkit @ git+https://github.com/AshrithSagar/SLAMkit.git"
```

Extras: `slamkit[viz]` for figures and films, `slamkit[sparse]` for large graphs.

## What is implemented

|                                                      | EKF | UKF | FastSLAM 1.0 | FastSLAM 2.0 | GraphSLAM |
| ---------------------------------------------------- | :-: | :-: | :----------: | :----------: | :-------: |
| 2D and 3D                                            |  ✓  |  ✓  |      ✓       |      ✓       |     ✓     |
| Several sensors, mounted anywhere                    |  ✓  |  ✓  |      ✓       |      ✓       |     ✓     |
| Known, nearest-neighbour and joint association       |  ✓  |  ✓  |      ✓       |      ✓       |     ✓     |
| Cameras: bearing or direction only                   |  ✓  |  ✓  |      ✓       |      ✓       |     ✓     |
| Merging, confirming and pruning landmarks            |  ✓  |  ✓  |      ✓       |      ✓       |     ✓     |
| Starting from a known map                            |  ✓  |  ✓  |      ✓       |      ✓       |     ✓     |
| Needs no Jacobians                                   |     |  ✓  |              |              |           |
| Several hypotheses about which landmark was seen     |     |     |      ✓       |      ✓       |           |
| Corrects past poses                                  |     |     |              |              |     ✓     |

Around them: range-bearing, Cartesian and direction sensors; odometry and unicycle motion; a simulator; a multi-seed benchmark; readers for UTIAS MRCLAM and g2o files; figures and films with Matplotlib and Plotly.

## Design

- **One concept, one abstraction.** Motion, sensing, association, initialisation and map management are strategies that you combine. Each works with every estimator.
- **Everything is a manifold.** Poses, points and readings share two operations, ⊕ and ⊖. All estimators are written in terms of them.
- **Frames and dimensions are types.** `SE2[WorldFrame, BodyFrame] @ SE2[BodyFrame, SensorFrame]` is an `SE2[WorldFrame, SensorFrame]`. The other order is a type error, and so is a 3D sensor on a 2D robot.
- **Models stay small.** A motion model is two methods and a sensor model about four. Jacobians through the robot's pose and the sensor's mounting are derived for you.

[Architecture](docs/architecture.md) shows how the packages fit together, and the [decisions](docs/decisions/index.md) say why.

## Documentation

| To…                                    | Read                                                                                                                                                                              |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| run something                          | [Getting started](docs/getting-started.md)                                                                                                                                        |
| understand the ideas, with code        | [What SLAM is](docs/concepts/slam.md), and the [other concepts](docs/index.md#concepts)                                                                                            |
| add a sensor, model or estimator       | [Extending](docs/guides/extending.md)                                                                                                                                             |
| compare, draw or load data             | [Benchmarking](docs/guides/benchmarking.md), [Visualization](docs/guides/visualization.md), [Datasets](docs/guides/datasets.md)                                                    |
| see how well it works                  | [Results](docs/results/index.md)                                                                                                                                                  |
| use it with a coding agent             | [SKILL.md](skills/slamkit/SKILL.md) for using the library, [AGENTS.md](AGENTS.md) for changing it                                                                                 |

## Known limitations

- **FastSLAM is weak without known landmark identities.** The number of landmarks comes out right, but the trajectory does not improve, and FastSLAM 1.0 puts fewer true landmarks in the right place than without the clean-up.
- **The UKF diverged** on one of ten benchmark seeds without known identities.
- **Filters are often too sure of themselves:** after a wrong match, which no estimator here can undo, and with a bearing-only camera when the noise is high.
- **Little real data yet.** Published [pose graphs](docs/results/pose-graphs.md) and the [MRCLAM recordings](docs/results/mrclam.md), with known landmark identities. There the filters are too sure of themselves unless most sightings are dropped.
- **Pure Python, and point landmarks only.**

The numbers are in the [results](docs/results/index.md), the full list and what may come next in the [roadmap](docs/roadmap.md).

## License

[MIT](LICENSE)
