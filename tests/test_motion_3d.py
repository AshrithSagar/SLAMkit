import numpy as np
import pytest

from slamkit.core import BodyFrame, Vector, WorldFrame
from slamkit.geometry import SE3, NumericalJacobian
from slamkit.motion import Odometry3, OdometryMotionModel3

POSE = SE3[WorldFrame, BodyFrame].exp(Vector([1.0, -2.0, 0.5, 0.3, -0.6, 0.9]))
MODEL = OdometryMotionModel3(
    translation_noise=0.1, rotation_noise=0.2, drift_per_meter=0.01, floor=0.001
)
CONTROL = Odometry3(
    SE3[BodyFrame, BodyFrame].exp(Vector([0.8, 0.1, -0.2, 0.1, 0.2, 0.3]))
)


class TestOdometryMotionModel3:
    def test_state_jacobian(self) -> None:
        numeric = NumericalJacobian()(lambda x: MODEL.predict(x, CONTROL), POSE)
        assert np.allclose(numeric, MODEL.linearize(POSE, CONTROL).wrt_pose, atol=1e-6)

    def test_noise_grows_with_distance_and_angle(self) -> None:
        step = SE3[BodyFrame, BodyFrame](3.0, 0.0, 4.0)
        turn = SE3[BodyFrame, BodyFrame].exp(Vector([0, 0, 0, 0.0, 0.5, 0.0]))
        moved = np.sqrt(np.diag(MODEL.increment_covariance(Odometry3(step))))
        turned = np.sqrt(np.diag(MODEL.increment_covariance(Odometry3(turn))))
        assert moved == pytest.approx([0.501] * 3 + [0.051] * 3)
        assert turned == pytest.approx([0.001] * 3 + [0.101] * 3)

    def test_samples_scatter_with_the_model_covariance(self) -> None:
        rng = np.random.default_rng(0)
        mean = MODEL.predict(POSE, CONTROL)
        deltas = np.array(
            [MODEL.sample(POSE, CONTROL, rng).ominus(mean) for _ in range(4000)]
        )
        expected = MODEL.increment_covariance(CONTROL)
        scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
        assert np.all(np.abs(np.cov(deltas.T) - expected) <= 0.1 * scale)
