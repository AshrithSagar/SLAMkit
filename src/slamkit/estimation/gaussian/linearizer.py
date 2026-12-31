"""
Linearizers
===========
What actually distinguishes the EKF, the iterated EKF and the UKF.

A Gaussian filter needs, at each step, a *linear* model of the motion and of
each measurement: ``F, Q`` and ``H, R``. Everything after that -- covariance
propagation, Kalman gain, state augmentation -- is identical. So the
filters differ in exactly one decision, captured here:

* ``AnalyticLinearizer``  : first-order Taylor expansion at the mean, using
                            the models' analytic Jacobians (the EKF);
* ``IteratedLinearizer``  : the same, but a reading is expanded where the
                            estimate will be once it is taken into account
                            (the iterated EKF);
* ``UnscentedLinearizer`` : statistical linear regression through sigma
                            points spread over the current uncertainty (the
                            UKF). The regression residual -- how non-linear
                            the model is over that spread -- is added to the
                            noise, so the filter is honest about it.

Feeding regression-derived ``(H, R + Ω)`` to the standard Kalman equations
reproduces the UKF update exactly, while only ever drawing sigma points over
the few variables a model actually touches (the pose for motion; the pose and
one landmark for a measurement) rather than the whole growing map.
"""
# src/slamkit/estimation/gaussian/linearizer.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.geometry.mean import ManifoldMean
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.motion.controls import Control
from slamkit.motion.model import MotionLinearization, MotionModel
from slamkit.probability.covariance import Covariance
from slamkit.probability.unscented import SigmaPoints, UnscentedTransform
from slamkit.sensing.observation import MeasurementLinearization, Observation

__all__ = [
    "AnalyticLinearizer",
    "IteratedLinearizer",
    "Linearizer",
    "UnscentedLinearizer",
]


class Linearizer(ABC):
    """Produces the linear models a Gaussian filter consumes."""

    @abstractmethod
    def linearize_motion[S: Space, C: Control](
        self,
        model: MotionModel[S, C],
        pose: Pose[S, WorldFrame, BodyFrame],
        pose_covariance: Matrix,
        control: C,
    ) -> MotionLinearization[S]:
        """``(g(x, u), F, Q)`` for a pose belief ``N(pose, pose_covariance)``."""

    @abstractmethod
    def linearize_measurement[S: Space](
        self,
        observation: Observation[S],
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        covariance: Matrix,
    ) -> MeasurementLinearization:
        """``(z ⊖ ẑ, H, R)`` for a joint ``(pose, landmark)`` belief with the given ``covariance``."""


class AnalyticLinearizer(Linearizer):
    """Taylor expansion at the mean; the uncertainty is not consulted."""

    def linearize_motion[S: Space, C: Control](
        self,
        model: MotionModel[S, C],
        pose: Pose[S, WorldFrame, BodyFrame],
        pose_covariance: Matrix,
        control: C,
    ) -> MotionLinearization[S]:
        return model.linearize(pose, control)

    def linearize_measurement[S: Space](
        self,
        observation: Observation[S],
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        covariance: Matrix,
    ) -> MeasurementLinearization:
        return observation.linearize(pose, landmark)


@dataclass(frozen=True, slots=True)
class _Expansion:
    """A reading linearised at ``x ⊕ offset``, but written as a function of the
    correction of ``x``, the way a filter wants it."""

    offset: Vector
    weighted_offset: Vector
    """``P⁻¹ offset``. It is known without inverting ``P``, which may be singular."""
    linearization: MeasurementLinearization
    cost: float
    """``‖offset‖²_P + ‖z ⊖ h(x ⊕ offset)‖²_R``: how unlikely this state is."""

    @classmethod
    def at[S: Space](
        cls,
        weighted_offset: Vector,
        observation: Observation[S],
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        covariance: Matrix,
    ) -> Self:
        offset = Vector(covariance @ weighted_offset)
        in_pose, in_landmark = Vector(offset[: pose.DOF]), Vector(offset[pose.DOF :])
        there = observation.linearize(pose.oplus(in_pose), landmark.oplus(in_landmark))
        # ``x ⊕ (δ + ε) = (x ⊕ δ) ⊕ J_r(δ) ε``: from the axes there to those here.
        wrt_pose = Matrix(there.wrt_pose @ pose.right_jacobian(in_pose))
        moved = wrt_pose @ in_pose + there.wrt_landmark @ in_landmark
        residual, noise = there.innovation, there.noise_covariance
        return cls(
            offset,
            weighted_offset,
            MeasurementLinearization(
                Vector(residual + moved), wrt_pose, there.wrt_landmark, noise
            ),
            float(
                offset @ weighted_offset + residual @ np.linalg.solve(noise, residual)
            ),
        )

    def correction(self, covariance: Matrix) -> Vector:
        """``P⁻¹ δ`` for the correction ``δ`` that a Kalman update would now make."""
        lin = self.linearization
        jacobian = Matrix(np.hstack((lin.wrt_pose, lin.wrt_landmark)))
        spread = Covariance.propagate(jacobian, covariance) + lin.noise_covariance
        return Vector(jacobian.T @ np.linalg.solve(spread, lin.innovation))

    def squared_distance_to(self, other: _Expansion) -> float:
        """In standard deviations of the prediction."""
        return float(
            (self.offset - other.offset)
            @ (self.weighted_offset - other.weighted_offset)
        )


class IteratedLinearizer(AnalyticLinearizer):
    """Taylor expansion of a reading at the *corrected* estimate instead of the
    predicted one: the iterated EKF.

    The correction depends on where the reading is linearised, and the best place
    depends on the correction. So this repeats the two until they agree. That is
    Gauss-Newton on ``‖δ‖²_P + ‖z ⊖ h(x ⊕ δ)‖²_R``, and the filter's update then ends at
    the most likely state given the reading, not just near it (Bell & Cathey 1993).
    It pays when a reading is precise and the prediction is not.

    A reading touches the pose and one landmark, so the search runs over these alone.
    Its first step is that of the EKF. Any step that would lead to a less likely state
    is halved until it does not. The search knows nothing of a robust loss or of
    lasting errors: the filter applies those to the result.
    """

    _HALVINGS: ClassVar[int] = 10

    def __init__(self, max_iterations: int = 10, tolerance: float = 1e-12) -> None:
        """Settled if the next step is no longer, squared and in standard deviations,
        than ``tolerance``."""
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self._max_iterations = max_iterations
        self._tolerance = tolerance

    def linearize_measurement[S: Space](
        self,
        observation: Observation[S],
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        covariance: Matrix,
    ) -> MeasurementLinearization:
        def expand(weighted_offset: Vector) -> _Expansion:
            return _Expansion.at(
                weighted_offset, observation, pose, landmark, covariance
            )

        best = expand(Vector(np.zeros(covariance.shape[0])))
        for _ in range(self._max_iterations):
            attempt = expand(best.correction(covariance))
            if attempt.squared_distance_to(best) <= self._tolerance:
                break
            for _ in range(self._HALVINGS):
                if attempt.cost < best.cost:
                    break
                attempt = expand(
                    Vector(0.5 * (best.weighted_offset + attempt.weighted_offset))
                )
            else:
                break
            best = attempt
        return best.linearization


class UnscentedLinearizer(Linearizer):
    """Statistical linear regression through unscented sigma points.

    Only function *values* are evaluated (``predict`` and ``residual``), never
    Jacobians, so models need not be differentiable.
    """

    def __init__(
        self,
        transform: UnscentedTransform | None = None,
        mean: ManifoldMean | None = None,
    ) -> None:
        self._transform = transform if transform is not None else UnscentedTransform()
        self._mean = mean if mean is not None else ManifoldMean()

    def linearize_motion[S: Space, C: Control](
        self,
        model: MotionModel[S, C],
        pose: Pose[S, WorldFrame, BodyFrame],
        pose_covariance: Matrix,
        control: C,
    ) -> MotionLinearization[S]:
        points = self._transform.sigma_points(pose_covariance)
        outputs = [
            model.predict(pose.oplus(offset), control) for offset in points.offsets
        ]
        predicted = self._mean(outputs, points.mean_weights)
        deviations = Matrix(np.array([y.ominus(predicted) for y in outputs]))
        jacobian, nonlinearity = self._regress(points, pose_covariance, deviations)
        noise = Covariance.symmetrize(
            Matrix(model.increment_covariance(control) + nonlinearity)
        )
        return MotionLinearization(predicted, jacobian, noise)

    def linearize_measurement[S: Space](
        self,
        observation: Observation[S],
        pose: Pose[S, WorldFrame, BodyFrame],
        landmark: Point[S, WorldFrame],
        covariance: Matrix,
    ) -> MeasurementLinearization:
        in_pose = slice(0, pose.DOF)
        in_landmark = slice(pose.DOF, pose.DOF + landmark.DOF)
        points = self._transform.sigma_points(covariance)
        residuals = Matrix(
            np.array(
                [
                    observation.residual(
                        pose.oplus(Vector(offset[in_pose])),
                        landmark.oplus(Vector(offset[in_landmark])),
                    )
                    for offset in points.offsets
                ]
            )
        )
        innovation = points.weighted_mean(residuals)
        # z ⊖ h(xᵢ) - mean = -(h(xᵢ) - mean h): negate to regress h itself.
        deviations = Matrix(innovation - residuals)
        jacobian, nonlinearity = self._regress(points, covariance, deviations)
        return MeasurementLinearization(
            innovation=innovation,
            wrt_pose=Matrix(jacobian[:, in_pose]),
            wrt_landmark=Matrix(jacobian[:, in_landmark]),
            noise_covariance=Covariance.symmetrize(
                Matrix(observation.noise_covariance + nonlinearity)
            ),
        )

    @staticmethod
    def _regress(
        points: SigmaPoints, input_covariance: Matrix, output_deviations: Matrix
    ) -> tuple[Matrix, Matrix]:
        """Least-squares linear fit ``δy ≈ A δx`` over the sigma points.

        Returns ``A = P_yx P_xx⁻¹`` and the residual covariance
        ``Ω = P_yy - A P_xx Aᵀ`` (zero for an exactly linear model).
        """
        inputs = Matrix(np.array(points.offsets))
        cross = points.cross_covariance(inputs, output_deviations)
        output = points.cross_covariance(output_deviations, output_deviations)
        jacobian = Matrix((np.linalg.pinv(input_covariance, hermitian=True) @ cross).T)
        nonlinearity = Covariance.project_psd(
            Matrix(output - Covariance.propagate(jacobian, input_covariance))
        )
        return jacobian, nonlinearity
