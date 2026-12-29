import math

import numpy as np
import pytest

from slamkit.core import Angle, BodyFrame, SensorFrame, Vector, WorldFrame
from slamkit.geometry import (
    SE2,
    SE3,
    SO3,
    NumericalJacobian,
    Point3,
    Ray,
)

ORIENTATION = SO3[WorldFrame, BodyFrame].exp(Vector([0.4, -0.8, 1.1]))
POSE = SE3[WorldFrame, BodyFrame](1.0, -2.0, 0.5, ORIENTATION)
EXTRINSIC = SE3[BodyFrame, SensorFrame].exp(Vector([0.2, 0.1, -0.3, -0.5, 0.2, 0.4]))

AXIS = np.array([2.0, -1.0, 2.0]) / 3.0
ANGLES = [
    0.0,
    1e-12,
    1e-7,
    1e-3,
    0.5,
    1.0,
    2.0,
    math.pi - 1e-3,
    math.pi - 1e-7,
    math.pi - 1e-12,
]
RHO = np.array([0.7, -1.3, 0.4])


@pytest.fixture(params=ANGLES, ids=lambda a: f"{a:.13g}")
def phi(request: pytest.FixtureRequest) -> Vector:
    return Vector(float(request.param) * AXIS)


@pytest.fixture
def tau(phi: Vector) -> Vector:
    return Vector(np.concatenate((RHO, phi)))


class TestStumpff:
    @pytest.mark.parametrize("theta", [0.3, 0.999, 1.0, 2.0, 3.1])
    def test_matches_the_closed_forms(self, theta: float) -> None:
        closed = [
            math.cos(theta),
            math.sin(theta) / theta,
            (1.0 - math.cos(theta)) / theta**2,
            (theta - math.sin(theta)) / theta**3,
            (math.cos(theta) - 1.0 + theta**2 / 2.0) / theta**4,
            (math.sin(theta) - theta + theta**3 / 6.0) / theta**5,
        ]
        for order, expected in enumerate(closed):
            assert Angle.stumpff(order, theta) == pytest.approx(expected, rel=1e-11)

    @pytest.mark.parametrize("order", range(6))
    def test_is_continuous_at_zero(self, order: int) -> None:
        assert Angle.stumpff(order, 0.0) == 1.0 / math.factorial(order)
        assert Angle.stumpff(order, 1e-9) == pytest.approx(1.0 / math.factorial(order))


class TestSO3:
    def test_matrix_is_a_rotation(self) -> None:
        matrix = ORIENTATION.matrix
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(matrix) == pytest.approx(1.0)

    def test_exp_turns_by_the_right_hand_rule(self) -> None:
        quarter = SO3[WorldFrame, BodyFrame].exp(Vector([0.0, 0.0, math.pi / 2]))
        assert np.allclose(quarter.matrix @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])

    def test_composition_multiplies_matrices(self) -> None:
        other = EXTRINSIC.orientation
        assert np.allclose(
            (ORIENTATION @ other).matrix, ORIENTATION.matrix @ other.matrix
        )

    def test_exp_log_round_trip(self, phi: Vector) -> None:
        assert np.allclose(
            SO3[BodyFrame, BodyFrame].exp(phi).log(), phi, rtol=1e-9, atol=1e-14
        )

    def test_opposite_quaternions_are_equal(self) -> None:
        assert SO3(0.1, 0.2, 0.3, 0.4) == SO3(-0.1, -0.2, -0.3, -0.4)
        assert SO3(0.0, 0.0, 1.0, 0.0) == SO3(0.0, 0.0, -1.0, 0.0)

    def test_zero_quaternion_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            SO3(0.0, 0.0, 0.0, 0.0)

    def test_a_long_chain_stays_a_rotation(self) -> None:
        rotation = SO3[BodyFrame, BodyFrame]()
        step = SO3[BodyFrame, BodyFrame].exp(Vector([0.01, 0.02, -0.03]))
        for _ in range(10_000):
            rotation = rotation @ step
        assert np.allclose(rotation.matrix @ rotation.matrix.T, np.eye(3), atol=1e-14)

    def test_right_jacobian(self, phi: Vector) -> None:
        def exp(point: Point3[BodyFrame]) -> SO3[BodyFrame, BodyFrame]:
            return SO3[BodyFrame, BodyFrame].exp(point.to_vector())

        numeric = NumericalJacobian()(exp, Point3[BodyFrame].from_vector(phi))
        assert np.allclose(numeric, SO3.right_jacobian(phi), atol=1e-6)
        assert np.allclose(
            SO3.right_jacobian(phi) @ SO3.right_jacobian_inverse(phi), np.eye(3)
        )

    def test_adjoint_moves_perturbation_from_right_to_left(self) -> None:
        delta = Vector([0.1, 0.2, -0.3])
        right = ORIENTATION.oplus(delta)
        left = (
            SO3[WorldFrame, WorldFrame].exp(Vector(ORIENTATION.adjoint() @ delta))
            @ ORIENTATION
        )
        assert np.allclose(right.ominus(left), 0.0, atol=1e-12)


class TestSE3Group:
    def test_compose_with_inverse_is_identity(self) -> None:
        assert np.allclose((POSE @ POSE.inverse()).log(), 0.0, atol=1e-12)

    def test_composition_chains_frames(self) -> None:
        point = Point3[SensorFrame](3.0, 1.0, -2.0)
        chained = (POSE @ EXTRINSIC).transform(point)
        stepwise = POSE.transform(EXTRINSIC.transform(point))
        assert np.allclose(chained.to_vector(), stepwise.to_vector())

    def test_transform_and_inverse_transform_round_trip(self) -> None:
        point = Point3[BodyFrame](0.5, -1.2, 2.0)
        there_and_back = POSE.inverse_transform(POSE.transform(point))
        assert np.allclose(there_and_back.to_vector(), point.to_vector())

    def test_vector_round_trip(self) -> None:
        again = SE3[WorldFrame, BodyFrame].from_vector(POSE.to_vector())
        assert np.allclose(again.ominus(POSE), 0.0, atol=1e-12)

    def test_exp_log_round_trip(self, tau: Vector) -> None:
        assert np.allclose(
            SE3[BodyFrame, BodyFrame].exp(tau).log(), tau, rtol=1e-9, atol=1e-12
        )

    def test_oplus_ominus_round_trip(self, tau: Vector) -> None:
        assert np.allclose(POSE.oplus(tau).ominus(POSE), tau, atol=1e-8)

    def test_adjoint_moves_perturbation_from_right_to_left(self) -> None:
        delta = Vector([0.1, 0.2, -0.3, 0.3, -0.1, 0.2])
        right = POSE.oplus(delta)
        left = SE3[WorldFrame, WorldFrame].exp(Vector(POSE.adjoint() @ delta)) @ POSE
        assert np.allclose(right.ominus(left), 0.0, atol=1e-12)

    def test_planar_motion_agrees_with_se2(self) -> None:
        x, y, turn = 0.4, -0.2, 0.9
        planar = SE2[WorldFrame, BodyFrame].exp(Vector([x, y, turn]))
        spatial = SE3[WorldFrame, BodyFrame].exp(Vector([x, y, 0.0, 0.0, 0.0, turn]))
        assert np.allclose(spatial.translation, [planar.x, planar.y, 0.0])
        assert np.allclose(spatial.rotation[:2, :2], planar.rotation)

    def test_angle_to_is_the_geodesic_angle(self) -> None:
        turned = POSE.oplus(Vector([5.0, 0.0, 1.0, *(0.8 * AXIS)]))
        assert turned.angle_to(POSE) == pytest.approx(0.8)
        assert POSE.angle_to(turned) == pytest.approx(0.8)


class TestSE3Jacobians:
    jacobian = NumericalJacobian()

    def test_right_jacobian(self, tau: Vector) -> None:
        base = SE3[BodyFrame, BodyFrame].exp(tau)
        columns: list[Vector] = []
        for direction in np.eye(6) * 1e-6:
            plus = SE3[BodyFrame, BodyFrame].exp(Vector(tau + direction)).ominus(base)
            minus = SE3[BodyFrame, BodyFrame].exp(Vector(tau - direction)).ominus(base)
            columns.append(Vector((plus - minus) / 2e-6))
        assert np.allclose(np.column_stack(columns), SE3.right_jacobian(tau), atol=1e-6)

    def test_right_jacobian_inverse(self, tau: Vector) -> None:
        product = SE3.right_jacobian(tau) @ SE3.right_jacobian_inverse(tau)
        assert np.allclose(product, np.eye(6))

    def test_transform_jacobians(self) -> None:
        point = Point3[BodyFrame](0.5, -1.2, 2.0)
        result = POSE.transform_with_jacobians(point)
        assert np.allclose(
            self.jacobian(lambda t: t.transform(point), POSE),
            result.wrt_transform,
            atol=1e-6,
        )
        assert np.allclose(
            self.jacobian(lambda p: POSE.transform(p), point),
            result.wrt_point,
            atol=1e-6,
        )

    def test_inverse_transform_jacobians(self) -> None:
        point = Point3[WorldFrame](3.0, 1.0, -1.0)
        result = POSE.inverse_transform_with_jacobians(point)
        assert np.allclose(
            self.jacobian(lambda t: t.inverse_transform(point), POSE),
            result.wrt_transform,
            atol=1e-6,
        )
        assert np.allclose(
            self.jacobian(lambda p: POSE.inverse_transform(p), point),
            result.wrt_point,
            atol=1e-6,
        )


class TestRay:
    def test_rays_meet_at_the_point_they_look_at(self) -> None:
        target = Point3[WorldFrame](3.0, 2.0, 1.0)
        origins = [Point3[WorldFrame](0.0, 0.0, 0.0), Point3[WorldFrame](0.0, 4.0, -1)]
        rays = [Ray(o, target.ominus(o)) for o in origins]
        met = Ray.closest_point(rays)
        assert met is not None
        assert np.allclose(met.to_vector(), target.to_vector())

    def test_parallel_rays_do_not_meet(self) -> None:
        up = Vector([0.0, 0.0, 1.0])
        rays = [Ray(Point3[WorldFrame](x, 0.0, 0.0), up) for x in (0.0, 1.0)]
        assert Ray.closest_point(rays) is None
