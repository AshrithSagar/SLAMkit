# Landmark initialisation

**In short.** A lidar reading says where a new landmark is, so it can go into the map at once. A camera only says in which direction it is. Then the robot has to wait until it has seen the landmark from places far enough apart, and work out the position from all these sightings. The landmark's error now depends on several past poses, and a filter that forgets this becomes too sure of itself.

## At once

If one reading fixes the landmark, its position is the reading run backwards, through the sensor's mounting and the robot's pose. Its error has two sources, the pose and the reading:

$$
\Sigma_l = J_x \Sigma_x J_x^\top + J_z R J_z^\top
$$

The first part is shared with the pose, and the landmark enters the map correlated with it. `SingleShotInitializer` does this.

## Later

A single bearing leaves a ray, not a point. Two rays that are nearly parallel cross somewhere, but a tiny error moves the crossing far away. What counts is the angle between them, the _parallax_. `TriangulatingInitializer` waits until it reaches `min_parallax`, 20° by default:

```python
import math

from slamkit.core import BodyFrame, Planar, WorldFrame
from slamkit.geometry import SE2, Point2
from slamkit.initialization import Sighting, TriangulatingInitializer
from slamkit.sensing import BearingModel, PointObservation, PointSensor

camera = PointSensor("camera", BearingModel(bearing_std=math.radians(1.0)))
landmark = Point2[WorldFrame](4.0, 3.0)
initializer = TriangulatingInitializer(min_parallax=math.radians(20.0))

sightings: list[Sighting[Planar, None]] = []
for x in range(5):  # the robot drives along the x axis
    pose = SE2[WorldFrame, BodyFrame](float(x), 0.0, 0.0)
    bearing = camera.predict_measurement(pose, landmark)
    sightings.append(Sighting(pose, PointObservation(camera, bearing), None))
    placement = initializer.initialize(sightings)
    if placement is None:
        print(f"x = {x}: wait")
    else:
        spread = math.sqrt(placement.measurement_covariance.trace())
        position = placement.position.to_vector().round(2)
        print(f"x = {x}: {position}, spread {spread:.2f} m")
```

```text
x = 0: wait
x = 1: wait
x = 2: wait
x = 3: [4. 3.], spread 0.15 m
x = 4: [4. 3.], spread 0.09 m
```

The rays give a first guess. A few damped Gauss-Newton steps on the readings themselves then refine it. If they do not settle, or the result is not clearly in front of every viewpoint, the landmark keeps waiting.

`FallbackInitializer` tries several initialisers in turn. The default, `FallbackInitializer.standard()`, is the single shot first and triangulation second. It suits any mix of sensors that give a direction.

## Later, without a direction

A distance leaves a circle around the sensor, or in space a sphere. Three circles meet in one point, unless their centres are on a line. A robot that drives straight cannot tell left from right, however often it measures. `TrilateratingInitializer` waits until the path has bent enough that the mirror image of the landmark fits clearly worse:

```python
from slamkit.initialization import TrilateratingInitializer
from slamkit.sensing import RangeModel

beacon = PointSensor("beacon", RangeModel(range_std=0.05))
trilateration = TrilateratingInitializer()

for turn in (0.0, 0.2):  # straight, then along an arc
    pose = SE2[WorldFrame, BodyFrame]()
    seen: list[Sighting[Planar, None]] = []
    for step in range(8):
        reading = beacon.predict_measurement(pose, landmark)
        seen.append(Sighting(pose, PointObservation(beacon, reading), None))
        placement = trilateration.initialize(seen)
        if placement is not None:
            print(
                f"turn {turn}: {placement.position.to_vector().round(2)}, step {step}"
            )
            break
        pose = pose @ SE2[BodyFrame, BodyFrame](1.0, 0.0, turn)
    else:
        print(f"turn {turn}: still waiting after {len(seen)} readings")
```

```text
turn 0.0: still waiting after 8 readings
turn 0.2: [4. 3.], step 4
```

It is not part of the default, so pass it to the estimator: `EkfSlam(..., initializer=TrilateratingInitializer())`. A robot that also has a camera takes `FallbackInitializer(TriangulatingInitializer(), TrilateratingInitializer())`.

## What the filter has to remember

Neighbouring poses share most of their error. If the robot is half a metre too far left at one sighting, it is about as much too far left at the next. A landmark triangulated from both is off by the same half metre. More sightings do not average that out.

So a landmark must enter the map correlated with _every_ pose it was seen from. The initialiser reports how the position depends on each of them (`placement.wrt_poses`). What to do with that is up to the belief:

| Backend   | Past poses                                                                                                  |
| --------- | ----------------------------------------------------------------------------------------------------------- |
| EKF, UKF  | Kept in the state as _clones_, only as long as a pending landmark needs them (stochastic cloning)           |
| FastSLAM  | Not needed. A particle takes its own trajectory for a fact                                                  |
| GraphSLAM | All there anyway. Each sighting becomes a factor on the pose it was made from                               |

A clone starts as a copy of the current pose. It does not move with the robot, but it is corrected along with everything else. You can watch them come and go:

```python
import numpy as np

from slamkit.association import KnownCorrespondence
from slamkit.estimation import EkfSlam
from slamkit.motion import OdometryMotionModel
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

motion = OdometryMotionModel()
world = LandmarkWorld.ring(6, radius=9.0)
path = CircularPath(radius=6.0, steps_per_loop=40)
dataset = Simulator(world, motion, [camera], np.random.default_rng(0)).run(
    path.odometry()
)

slam = EkfSlam(motion, KnownCorrespondence())
for number, step in enumerate(dataset, start=1):
    slam.step(step.control, step.observations)
    if number % 3 == 0 and number <= 15:
        print(
            f"step {number}: {len(slam.landmark_ids())} landmarks,",
            f"{len(slam.pending_landmarks)} pending, {len(slam.state.clones)} clones",
        )
```

```text
step 3: 0 landmarks, 6 pending, 3 clones
step 6: 4 landmarks, 2 pending, 6 clones
step 9: 4 landmarks, 2 pending, 9 clones
step 12: 5 landmarks, 1 pending, 12 clones
step 15: 5 landmarks, 1 pending, 15 clones
```

Each clone makes every update slower. `max_past_poses`, 20 by default, limits their number. Beyond that the oldest goes, and with it the sightings made from there.

More sightings than it takes to place a landmark hold a little extra: the rays only meet if the poses fit together. The placement passes this on as a `constraint`, and the filter corrects the poses with it.

## Limits

- **Pending landmarks need tags.** A landmark that is not in the map yet cannot be recognised by an associator. Without tags, sightings of it are never put together.
- **A landmark straight ahead has to wait.** Driving towards it gives no parallax, and neither does having it between two viewpoints.
- **Distances alone need a path that bends more than the odometry drifts.** In space that means up and down too. Otherwise the landmark may be put on the wrong side, and estimators hardly recover from that. In simulated runs in the plane it happened to none of 193. In space, with odometry that drifted by 1 m while the robot climbed 1.7 m, it happened to 23 of 120.
- **Filters are still too sure of themselves when the noise is high.** They linearise once and cannot come back to it. In our benchmark the median pose NEES of the EKF is 9 in the plane and 16 in space, where about 2.4 and 5.3 would be right. With less noise the effect disappears. See [the results](../results/bearing-only.md).

**See also:** decisions [8](../decisions/0008-clone-the-poses-pending-landmarks-were-seen-from.md) and [14](../decisions/0014-initialisation-is-a-strategy-of-its-own.md). **Next:** [Map management](map-management.md).
