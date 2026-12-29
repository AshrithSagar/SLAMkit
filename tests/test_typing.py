"""What the type checkers must infer, and what they must reject.

``assert_type`` pins the inferences. The rejections are pinned by the ignore
comments: mypy (``--strict``) and basedpyright both report an ignore that
suppresses nothing, so a mix-up that stops being an error fails the type check.
Nothing under ``TYPE_CHECKING`` runs.
"""

# pyright: reportUnnecessaryTypeIgnoreComment=true, reportUnusedExpression=false

from typing import TYPE_CHECKING, assert_type

from slamkit.association import KnownCorrespondence
from slamkit.core import (
    BodyFrame,
    Frame,
    Planar,
    SensorFrame,
    Space,
    Spatial,
    WorldFrame,
)
from slamkit.estimation import EkfSlam
from slamkit.estimation.graph import LandmarkKey, PoseKey, Values
from slamkit.geometry import SE2, SE3, Point, Point2, Point3, Pose
from slamkit.motion import Odometry, OdometryMotionModel, OdometryMotionModel3
from slamkit.sensing import Direction, DirectionModel, PointObservation, PointSensor

POSE = SE2[WorldFrame, BodyFrame](1.0, -2.0, 0.7)
EXTRINSIC = SE2[BodyFrame, SensorFrame](0.3, -0.1, -0.5)


class TestInference:
    def test_operations_on_se2_stay_se2(self) -> None:
        assert_type(POSE @ EXTRINSIC, SE2[WorldFrame, SensorFrame])
        assert_type(POSE.inverse(), SE2[BodyFrame, WorldFrame])
        assert_type(POSE.between(POSE), SE2[BodyFrame, BodyFrame])
        assert_type(POSE.transform(Point2[BodyFrame](1.0, 0.0)), Point2[WorldFrame])

    def test_generic_poses_can_be_narrowed_by_name(self) -> None:
        generic: Pose[Planar, WorldFrame, BodyFrame] = self._as_generic(POSE)
        assert_type(SE2.of(generic), SE2[WorldFrame, BodyFrame])
        assert SE2.of(generic) is POSE

    def test_generic_points_can_be_narrowed_by_name(self) -> None:
        point = Point2[WorldFrame](1.0, 2.0)
        generic: Point[Planar, WorldFrame] = point
        assert_type(Point2.of(generic), Point2[WorldFrame])
        assert Point2.of(generic) is point

    def test_estimators_take_their_space_from_the_motion_model(self) -> None:
        slam = EkfSlam(OdometryMotionModel(), KnownCorrespondence())
        assert_type(slam, EkfSlam[Planar, Odometry])
        assert_type(slam.estimate().pose, Pose[Planar, WorldFrame, BodyFrame])

    def test_se3_behaves_alike(self) -> None:
        pose, extrinsic = SE3[WorldFrame, BodyFrame](), SE3[BodyFrame, SensorFrame]()
        assert_type(pose @ extrinsic, SE3[WorldFrame, SensorFrame])
        assert_type(pose.inverse(), SE3[BodyFrame, WorldFrame])
        assert_type(pose.between(pose), SE3[BodyFrame, BodyFrame])
        point = Point3[BodyFrame](1.0, 0.0, 0.0)
        assert_type(pose.transform(point), Point3[WorldFrame])
        generic: Pose[Spatial, WorldFrame, BodyFrame] = pose
        assert SE3.of(generic) is pose

    @staticmethod
    def _as_generic[S: Space, To: Frame, From: Frame](
        pose: Pose[S, To, From],
    ) -> Pose[S, To, From]:
        return pose


if TYPE_CHECKING:

    def generic_composition[S: Space](
        pose: Pose[S, WorldFrame, BodyFrame], extrinsic: Pose[S, BodyFrame, SensorFrame]
    ) -> None:
        assert_type(pose @ extrinsic, Pose[S, WorldFrame, SensorFrame])
        extrinsic @ pose  # type: ignore[operator]

    def values_are_typed_by_key[S: Space](
        values: Values[S], landmark: LandmarkKey
    ) -> None:
        assert_type(values[PoseKey(0)], Pose[S, WorldFrame, BodyFrame])
        assert_type(values[landmark], Point[S, WorldFrame])

    def frames_do_not_mix() -> None:
        EXTRINSIC @ POSE  # type: ignore[operator]
        POSE.transform(Point2[WorldFrame](1.0, 0.0))  # type: ignore[arg-type]

    def spaces_do_not_mix() -> None:
        POSE @ SE3[BodyFrame, SensorFrame]()  # type: ignore[operator]
        POSE.transform(Point3[BodyFrame](1.0, 0.0, 0.0))  # type: ignore[arg-type]
        Values[Planar]().set_pose(PoseKey(0), SE3[WorldFrame, BodyFrame]())  # type: ignore[arg-type]

    def a_3d_sensor_does_not_fit_a_2d_estimator() -> None:
        camera = PointSensor("camera", DirectionModel(0.01))
        reading = PointObservation(camera, Direction(1.0, 0.0, 0.0))
        EkfSlam(OdometryMotionModel3(), KnownCorrespondence()).update([reading])
        EkfSlam(OdometryMotionModel(), KnownCorrespondence()).update([reading])  # type: ignore[list-item]
        PointSensor("camera", DirectionModel(0.01), extrinsic=EXTRINSIC)  # type: ignore[misc]
