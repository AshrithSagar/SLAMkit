"""
Observations
============
The estimator-facing view of a sensor reading.

Estimators receive observations from *many* sensors at once, each with its own
measurement type ``M``. ``Observation`` is the existential wrapper that makes
that possible without ``Any``: it hides ``M`` behind the operations estimators
need, all of which return plain vectors, matrices and geometry --

* ``residual``            : ``z ⊖ h(x, l)``, nothing else (sigma-point filters);
* ``linearize``           : the residual plus its Jacobians (EKF, graphs);
* ``initialize_landmark`` : the inverse model ``l = h⁻¹(x, z)``, if one reading
                            fixes the landmark (``None`` for bearing-only);
* ``ray``                 : the half-line the reading confines the landmark to
                            (delayed initialisation by triangulation);
* ``covers``              : whether the sensor that made the reading would also
                            have seen a landmark elsewhere (negative evidence).

So every estimator consumes range-bearing, cartesian, bearing-only, or any
future point sensor through this one interface.

The *identity* of the observed landmark (``tag``) is deliberately not part of
the measurement: deciding which landmark was seen is data association's job;
a tag, when present, is just evidence it may use.
"""
# src/slamkit/sensing/observation.py

from abc import ABC, abstractmethod
from dataclasses import dataclass

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.ids import LandmarkId
from slamkit.core.spaces import Space
from slamkit.geometry.point import Point
from slamkit.geometry.pose import Pose
from slamkit.geometry.ray import Ray
from slamkit.probability.covariance import Covariance

__all__ = [
    "LandmarkInitialization",
    "MeasurementLinearization",
    "Observation",
]


@dataclass(frozen=True, slots=True)
class MeasurementLinearization:
    """First-order model of one observation about ``(pose, landmark)``:
    ``z ⊖ h(x ⊕ δx, l ⊕ δl) ≈ innovation - wrt_pose δx - wrt_landmark δl``,
    with the remaining error distributed as ``N(0, noise_covariance)``."""

    innovation: Vector
    """``z ⊖ h(x, l)``, in the tangent space of ``h(x, l)``."""
    wrt_pose: Matrix
    """``∂h/∂x``, shape ``(k, pose DOF)``."""
    wrt_landmark: Matrix
    """``∂h/∂l``, shape ``(k, landmark DOF)``."""
    noise_covariance: Matrix
    """``R`` (plus any linearisation-error covariance), shape ``(k, k)``."""

    @property
    def dim(self) -> int:
        return self.innovation.shape[0]


@dataclass(frozen=True, slots=True)
class LandmarkInitialization[S: Space]:
    """A new landmark's position and the information to insert it into a belief.

    The landmark covariance splits into a part correlated with the *current*
    pose estimate (through ``wrt_pose``) and a part independent of it
    (``measurement_covariance``). A single invertible reading gives both; a
    triangulation over past poses gives only the latter.
    """

    position: Point[S, WorldFrame]
    wrt_pose: Matrix
    """``∂l/∂x`` for the current pose ``x``."""
    measurement_covariance: Matrix
    """The covariance ``l`` would have if the current pose were known exactly."""

    def covariance(self, pose_covariance: Matrix | None = None) -> Matrix:
        """``Σ_l = J_x Σ_x J_xᵀ + Σ_meas`` (just ``Σ_meas`` for a known pose)."""
        sigma = self.measurement_covariance
        if pose_covariance is not None:
            sigma = Matrix(sigma + Covariance.propagate(self.wrt_pose, pose_covariance))
        return Covariance.symmetrize(sigma)


class Observation[S: Space](ABC):
    """One reading about one (as yet unidentified) point landmark."""

    __slots__ = ()

    @property
    @abstractmethod
    def tag(self) -> LandmarkId | None:
        """An externally-known landmark identity (fiducial id, ground truth), if any."""

    @property
    @abstractmethod
    def sensor_name(self) -> str: ...

    @property
    @abstractmethod
    def noise_covariance(self) -> Matrix: ...

    @abstractmethod
    def residual(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> Vector:
        """``z ⊖ h(x, l)``, without Jacobians, along axes that depend only on the
        reading: residuals at different poses and landmarks can be averaged."""

    @abstractmethod
    def linearize(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> MeasurementLinearization: ...

    @abstractmethod
    def initialize_landmark(
        self, pose: Pose[S, WorldFrame, BodyFrame]
    ) -> LandmarkInitialization[S] | None:
        """The landmark this reading implies, or ``None`` if one reading cannot fix it."""

    @abstractmethod
    def ray(self, pose: Pose[S, WorldFrame, BodyFrame]) -> Ray[S, WorldFrame]:
        """The world-frame half-line from the sensor along which the landmark lies."""

    @abstractmethod
    def covers(
        self, pose: Pose[S, WorldFrame, BodyFrame], landmark: Point[S, WorldFrame]
    ) -> bool:
        """Whether the sensor, at ``pose``, has ``landmark`` in its field of view."""
