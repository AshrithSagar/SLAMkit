"""
Consistency figures
===================
Does an estimator know how wrong it is? Its error should stay inside the band its
own covariance predicts, and the squared error, measured in units of that
covariance, should be about the number of degrees of freedom.
"""
# src/slamkit/visualization/figures/consistency.py

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from slamkit.core.arrays import Matrix, Vector
from slamkit.core.spaces import Space
from slamkit.evaluation.metrics import Evaluator
from slamkit.pipeline.dataset import GroundTruth
from slamkit.probability.chi_square import ChiSquare
from slamkit.visualization.figure import Band, Chart, Column, Curve, Figure, Level
from slamkit.visualization.figures.base import FigureBuilder
from slamkit.visualization.recording import Recording
from slamkit.visualization.role import Role

__all__ = [
    "ConsistencyFigure",
    "PoseErrors",
]


@dataclass(frozen=True, slots=True)
class PoseErrors:
    """Pose errors over a run, with what the estimator thought of them.

    Errors are ``truth ⊖ estimate``: in the estimate's own tangent space, which is
    also where its covariance lives. One row per moment.
    """

    steps: Vector
    errors: Matrix
    deviations: Matrix
    """The standard deviation claimed for each error."""
    nees: Vector
    """Normalised estimation error squared, as ``Evaluator`` reports it."""

    @staticmethod
    def of[S: Space](recording: Recording[S], truth: GroundTruth[S]) -> PoseErrors:
        """Skips the first moment: the initial pose is given, not estimated."""
        steps: list[int] = []
        errors: list[Vector] = []
        deviations: list[Vector] = []
        nees: list[float] = []
        for moment in recording:
            covariance = moment.belief.pose_covariance
            if moment.step == 0 or covariance is None:
                continue
            pose, true = moment.belief.pose, truth.trajectory[moment.step]
            steps.append(moment.step)
            errors.append(true.ominus(pose))
            deviations.append(Vector(np.sqrt(np.diag(covariance))))
            nees.append(Evaluator.pose_nees(pose, covariance, true))
        if not steps:
            raise ValueError("the recording has no pose covariances to check")
        return PoseErrors(
            Vector(np.array(steps, dtype=np.float64)),
            Matrix(np.stack(errors)),
            Matrix(np.stack(deviations)),
            Vector(nees),
        )

    @property
    def dof(self) -> int:
        return self.errors.shape[1]


@dataclass(frozen=True, slots=True)
class ConsistencyFigure[S: Space](FigureBuilder):
    """Per estimator: each component of the pose error in its ±3σ band, and NEES."""

    truth: GroundTruth[S]
    recordings: Mapping[str, Recording[S]]
    title: str = "Does the filter know how wrong it is?"
    subtitle: str = ""
    size: tuple[float, float] = (9.6, 7.6)

    _DEVIATIONS: ClassVar[float] = 3.0
    _INTERVAL: ClassVar[float] = 0.95

    def build(self) -> Figure:
        errors = {
            name: PoseErrors.of(recording, self.truth)
            for name, recording in self.recordings.items()
        }
        reach = np.max(
            [
                np.maximum(np.abs(e.errors), self._DEVIATIONS * e.deviations).max(
                    axis=0
                )
                for e in errors.values()
            ],
            axis=0,
        )
        # Without a full-rank covariance there is no NEES, and nothing to draw.
        known = [v for e in errors.values() for v in e.nees if not math.isnan(v)]
        peak = float(max(known, default=0.0))
        return Figure(
            tuple(
                Column(
                    (
                        *(
                            self._component(name, e, i, 1.1 * float(reach[i]))
                            for i in range(e.dof)
                        ),
                        self._nees(e, 1.1 * peak),
                    )
                )
                for name, e in errors.items()
            ),
            self.title,
            self.subtitle,
            self.size,
        )

    def _component(self, name: str, errors: PoseErrors, i: int, reach: float) -> Chart:
        axis, unit, factor = self._axis(i, errors.dof)
        claimed = factor * self._DEVIATIONS * errors.deviations[:, i]
        return Chart(
            curves=(
                Curve(
                    Role.ESTIMATE, errors.steps, Vector(factor * errors.errors[:, i])
                ),
            ),
            bands=(
                Band(
                    Role.ESTIMATE,
                    errors.steps,
                    Vector(-claimed),
                    Vector(claimed),
                    f"±{self._DEVIATIONS:.0f}σ",
                ),
            ),
            levels=(Level(0.0),),
            title=f"{name}: {axis} error" if i == 0 else f"{axis.capitalize()} error",
            note=unit,
            y_range=(-factor * reach, factor * reach),
        )

    def _nees(self, errors: PoseErrors, peak: float) -> Chart:
        tail = (1.0 - self._INTERVAL) / 2.0
        ends = errors.steps[[0, -1]]
        low, high = (
            np.full(2, ChiSquare.quantile(p, errors.dof)) for p in (tail, 1.0 - tail)
        )
        return Chart(
            curves=(Curve(Role.ESTIMATE, errors.steps, errors.nees),),
            bands=(
                Band(
                    Role.REFERENCE,
                    Vector(ends),
                    Vector(low),
                    Vector(high),
                    f"{self._INTERVAL:.0%}",
                ),
            ),
            levels=(Level(float(errors.dof), "expected"),),
            title="NEES",
            note=self._share_inside(errors.nees, float(low[0]), float(high[0])),
            y_range=(0.0, max(peak, 1.1 * float(high[0]))),
        )

    def _share_inside(self, nees: Vector, low: float, high: float) -> str:
        """Steps without a NEES say nothing about consistency either way, so they are
        not counted, but the reader is told that there are some."""
        known = [value for value in nees if not math.isnan(value)]
        if not known:
            return "undefined: no covariance of full rank"
        inside = sum(low <= value <= high for value in known) / len(known)
        steps = "steps" if len(known) == len(nees) else f"{len(known)} defined steps"
        return f"{inside:.0%} of {steps} in the {self._INTERVAL:.0%} interval"

    @staticmethod
    def _axis(i: int, dof: int) -> tuple[str, str, float]:
        """Name, unit and conversion factor of a tangent component."""
        translations = 2 if dof == 3 else 3
        if i < translations:
            return ("forward", "left", "up")[i], "m", 1.0
        rotations = ("heading",) if dof == 3 else ("roll", "pitch", "yaw")
        return rotations[i - translations], "degrees", math.degrees(1.0)
