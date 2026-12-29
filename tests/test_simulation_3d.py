import math

import numpy as np
import pytest

from slamkit.core import BodyFrame, Spatial, WorldFrame
from slamkit.geometry import SE3, Point3, Pose
from slamkit.motion import OdometryMotionModel3
from slamkit.sensing import CartesianModel3, PointSensor, SensingRange
from slamkit.simulation import HelixPath, LandmarkWorld, Simulator


class TestHelixPath:
    PATH = HelixPath(radius=5.0, climb_per_loop=2.0, steps_per_loop=24, loops=3)

    def poses(self) -> list[Pose[Spatial, WorldFrame, BodyFrame]]:
        poses: list[Pose[Spatial, WorldFrame, BodyFrame]] = [
            SE3[WorldFrame, BodyFrame]()
        ]
        for control in self.PATH.odometry():
            poses.append(OdometryMotionModel3().predict(poses[-1], control))
        return poses

    def test_climbs_along_its_axis(self) -> None:
        end = self.poses()[-1].position.to_vector()
        assert np.allclose(end, 3 * 2.0 * self.PATH.axis, atol=1e-9)

    def test_keeps_its_distance_from_the_axis(self) -> None:
        for pose in self.poses():
            offset = pose.translation - np.array([0.0, 5.0, 0.0])
            across = offset - (offset @ self.PATH.axis) * self.PATH.axis
            assert math.hypot(*across) == pytest.approx(5.0)


class TestWorld:
    def test_uniform_in_space_fills_its_box(self) -> None:
        world = LandmarkWorld.uniform_in_space(
            50, np.random.default_rng(0), (0.0, 1.0), (2.0, 3.0), (-5.0, -4.0)
        )
        points = np.array([point.to_vector() for _, point in world])
        assert points.shape == (50, 3)
        assert np.all(points >= [0.0, 2.0, -5.0])
        assert np.all(points <= [1.0, 3.0, -4.0])


class TestSimulator:
    def test_only_visible_landmarks_are_observed(self) -> None:
        sensing = SensingRange(max_range=6.0, field_of_view=math.radians(120.0))
        sensor = PointSensor(
            "stereo", CartesianModel3(0.1, 0.1, 0.1), sensing_range=sensing
        )
        world = LandmarkWorld.uniform_in_space(40, np.random.default_rng(0))
        dataset = Simulator(
            world, OdometryMotionModel3(), [sensor], np.random.default_rng(1)
        ).run(HelixPath(4.0, 2.0, 12).odometry())
        assert dataset.ground_truth is not None
        seen = 0
        for step, pose in zip(
            dataset, dataset.ground_truth.trajectory[1:], strict=True
        ):
            expected = {
                lid
                for lid, landmark in world
                if sensing.contains(sensor.in_sensor_frame(pose, landmark))
            }
            assert {observation.tag for observation in step.observations} == expected
            seen += len(expected)
        assert 0 < seen < len(world) * len(dataset)
        assert isinstance(dataset.initial_pose.position, Point3)
