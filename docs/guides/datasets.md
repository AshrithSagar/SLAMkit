# Running on real datasets

SLAMkit reads two kinds of recording: the UTIAS MRCLAM robot logs, and pose graphs in the g2o format. The data is not part of this repository and nothing downloads it for you. The g2o reader has been run on [published graphs](../results/pose-graphs.md). The MRCLAM reader has been run on the [real recordings](../results/mrclam.md).

```sh
uv sync --all-groups --extra sparse
```

The `sparse` extra is SciPy, for the sparse solver.

## UTIAS MRCLAM

Five wheeled robots in a room with 15 barcoded landmarks, with motion-capture ground truth.

- Description: <https://asrl.utias.utoronto.ca/datasets/mrclam/>
- Files: that page links to `ftp://asrl3.utias.utoronto.ca/MRCLAM/`. Many browsers no longer open FTP links. On a Mac, _Go > Connect to Server_ in the Finder does. You need `MRCLAM1.zip` to `MRCLAM9.zip`; the images are not used.

Unpack one recording, for example into `data/mrclam/`: git ignores `data/`. The directory you pass must hold `Barcodes.dat`, `Landmark_Groundtruth.dat` and `Robot1_Odometry.dat`, `Robot1_Measurement.dat`, `Robot1_Groundtruth.dat` (or the same for another robot).

```sh
uv run --extra sparse python examples/run_mrclam.py PATH
uv run --extra sparse python examples/run_mrclam.py PATH --robot 3 --estimator graph --association jcbb
uv run --extra sparse python examples/run_mrclam.py PATH --duration 0   # the whole recording
```

By default only the first 120 seconds are run, at steps of 0.1 s. The noise options (`--range-std`, `--bearing-std`, `--linear-noise`, `--angular-noise`) are starting points, not values from the dataset; tune them.

Four things to know about the real logs. The numbers are for recordings 1 to 8:

- **Errors last for seconds.** A range that is off is off by the same in the next frame. Taken as independent, the sightings make every filter far too sure. `--sighting-interval 5` keeps one in five seconds, and `--noise-floor 0.02` allows for a robot that turns a little when told to drive straight.
- **The robots move about 0.2 s after the logged command,** and only by about nine tenths of it. The odometry files hold commands, not measurements. `--command-delay 0.2 --linear-scale 0.91 --angular-scale 0.92` allows for that.
- **Landmarks 11 and 17 are exchanged in the first recording.** `--dataset-1` puts the ground truth right. Without it, the map looks metres wrong although it is not.
- **Score with `--align` too.** A robot that turns before it has a map gets its heading slightly wrong, and then the whole map is turned.

The ninth recording is different: hardly any delay and much more slip in turns. Its ground truth is wrong for minutes at a time, so do not trust scores on it.

`examples/benchmark_mrclam.py` runs all five robots over several recordings, and fits the slip on others.

Cite: Leung, Halpern, Barfoot and Liu, "The UTIAS multi-robot cooperative localization and mapping dataset", *IJRR* 30(8), 2011.

In code:

```python
from pathlib import Path

from slamkit.association import KnownCorrespondence
from slamkit.datasets import MrclamLoader
from slamkit.estimation import EkfSlam
from slamkit.motion import UnicycleMotionModel
from slamkit.pipeline import SlamRunner

dataset = MrclamLoader(Path("..."), robot=1, time_step=0.1).load()
result = SlamRunner(
    EkfSlam(
        UnicycleMotionModel(), KnownCorrespondence(), initial_pose=dataset.initial_pose
    )
).run(dataset)
```

Sightings of other robots are dropped. Each step's command is the average over the step, and a sighting joins the step that ends nearest to it, so it can be off by half a step. If that gives a step several sightings of one landmark, only the one nearest to its end is kept: associators take the readings of a step to be simultaneous, and would make a new landmark of every repeat.

## g2o pose graphs

- Luca Carlone's collection of 2D and 3D benchmarks (INTEL, MIT, M3500, sphere, torus, garage and others), with the papers to cite: <https://lucacarlone.mit.edu/datasets>

```sh
uv run --extra sparse python examples/optimize_g2o.py PATH
uv run --extra sparse python examples/optimize_g2o.py PATH --output optimized.g2o
uv run --extra sparse python examples/optimize_g2o.py PATH --start edges   # ignore the poses in the file
```

Only `VERTEX_SE2`, `EDGE_SE2`, `VERTEX_SE3:QUAT`, `EDGE_SE3:QUAT` and `FIX` are read; anything else is an error, so that no constraint is silently lost. The files in the collection's TORO format are not g2o and are not read.

Some files have edges only. Their poses then come from a `PoseInitializer`. `SpanningTree` chains the edges along the path with the fewest of them to each pose. `ChordalRelaxation` lets all edges have a say: it solves for all rotations at once and then for all positions. Try them as well when a file's own poses are far off, with `--start edges` and `--start chordal`. On MIT both find a much better optimum, and on a very noisy graph [only the second did](../results/pose-graphs.md#solving-for-the-rotations-first).

An information matrix that is not positive definite is an error too, because it does not describe a measurement. In the copies of `cubicle` and `rim` that come with SE-Sync, about 30% of the edges have one, so these two files are not read.

`FIX` becomes a prior with a standard deviation of 1 mm and 1 mrad, so a fixed vertex is held firmly but not rigidly. That only shows in files that fix several vertices, if edges about as precise as this disagree with them. `G2oFile(format, fixed_std=1e-5)` holds them tighter.

The reported error is in SLAMkit's convention. It is close to half of g2o's χ², but not equal to it: see [decision 4](../decisions/0004-g2o-edges-are-between-factors.md).

Expect ten seconds to a minute for a few thousand poses. Nearly all of it is spent building the factors' Jacobians in Python, not solving.
