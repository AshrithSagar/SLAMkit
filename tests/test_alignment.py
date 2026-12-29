import math
from collections.abc import Sequence

import numpy as np
import pytest

from slamkit.core import BodyFrame, LandmarkId, Space, WorldFrame
from slamkit.estimation import SlamEstimate
from slamkit.evaluation import BestFit, Evaluator, SharedStart
from slamkit.geometry import SE2, SE3, SO3, Point2, Pose
from slamkit.pipeline import GroundTruth, RunResult

PLANAR = [SE2[WorldFrame, BodyFrame](t, math.sin(t), 0.3 * t) for t in range(8)]
SPATIAL = [
    SE3[WorldFrame, BodyFrame](
        t, math.sin(t), math.cos(2.0 * t), SO3[WorldFrame, BodyFrame]()
    )
    for t in range(8)
]
TURNED = SE2[WorldFrame, WorldFrame](3.0, -1.0, 2.5)
TILTED = SE3[WorldFrame, WorldFrame](
    1.0, 2.0, -3.0, SO3[WorldFrame, WorldFrame](0.8, 0.0, 0.6, 0.0)
)


class TestBestFit:
    @staticmethod
    def assert_undoes[S: Space](
        gauge: Pose[S, WorldFrame, WorldFrame],
        true: Sequence[Pose[S, WorldFrame, BodyFrame]],
    ) -> None:
        moved = [gauge.inverse() @ pose for pose in true]
        found = BestFit().transform(moved, true)
        assert np.allclose(found.ominus(gauge), 0.0, atol=1e-9)

    def test_undoes_a_planar_transform(self) -> None:
        self.assert_undoes(TURNED, PLANAR)

    def test_undoes_a_spatial_transform(self) -> None:
        self.assert_undoes(TILTED, SPATIAL)

    def test_does_not_depend_on_the_first_pose(self) -> None:
        """Only positions count, so a wrong first heading must not matter."""
        first = SE2[WorldFrame, BodyFrame](0.0, 0.0, 1.2)
        found = BestFit().transform([first, *PLANAR[1:]], PLANAR)
        assert np.allclose(found.log(), 0.0, atol=1e-9)

    def test_robot_that_does_not_move(self) -> None:
        still = [SE2[WorldFrame, BodyFrame](1.0, 2.0, 0.5)] * 3
        shifted = [SE2[WorldFrame, BodyFrame](2.0, 2.0, 0.5)] * 3
        found = BestFit().transform(shifted, still)
        assert found.transform(shifted[0].position).distance_to(
            still[0].position
        ) == pytest.approx(0.0, abs=1e-9)


def test_evaluator_moves_trajectory_and_map_together() -> None:
    landmark = Point2[WorldFrame](4.0, 5.0)
    truth = GroundTruth(tuple(PLANAR), {LandmarkId(0): landmark})
    back = TURNED.inverse()
    trajectory = tuple(back @ pose for pose in PLANAR)
    estimate = SlamEstimate(trajectory[-1], {LandmarkId(0): back.transform(landmark)})
    result = RunResult((estimate,), trajectory, 0.0)

    where_it_is = Evaluator(alignment=SharedStart()).evaluate(result, truth)
    aligned = Evaluator(alignment=BestFit()).evaluate(result, truth)
    assert where_it_is.position_rmse > 1.0
    assert aligned.position_rmse == pytest.approx(0.0, abs=1e-9)
    assert aligned.heading_rmse == pytest.approx(0.0, abs=1e-9)
    assert aligned.landmark_rmse == pytest.approx(0.0, abs=1e-9)
