"""The resamplers alone, and each in a FastSLAM run."""

import math

import numpy as np
import pytest

from slamkit.association import KnownCorrespondence
from slamkit.core import Vector
from slamkit.estimation import FastSlam
from slamkit.estimation.particle import (
    MultinomialResampler,
    Resampler,
    ResidualResampler,
    StratifiedResampler,
    SystematicResampler,
)
from slamkit.evaluation import Evaluator
from slamkit.motion import OdometryMotionModel
from slamkit.pipeline import SlamRunner
from slamkit.sensing import PointSensor, RangeBearingModel, SensingRange
from slamkit.simulation import CircularPath, LandmarkWorld, Simulator

RESAMPLERS: dict[str, Resampler] = {
    "multinomial": MultinomialResampler(),
    "stratified": StratifiedResampler(),
    "systematic": SystematicResampler(),
    "residual": ResidualResampler(),
    "residual-systematic": ResidualResampler(SystematicResampler()),
}


def count_copies(
    resampler: Resampler, weights: Vector, draws: int, seed: int = 0
) -> np.ndarray:
    """How often each particle is copied, one row per draw of a whole set."""
    rng = np.random.default_rng(seed)
    n = len(weights)
    return np.array(
        [
            np.bincount(resampler.indices(weights, rng), minlength=n)
            for _ in range(draws)
        ]
    )


@pytest.mark.parametrize("name", RESAMPLERS)
class TestEveryResampler:
    def test_is_unbiased(self, name: str) -> None:
        """Within five standard errors, for weights that need not be normalised."""
        weights = Vector(3.0 * np.random.default_rng(1).dirichlet(np.ones(12)))
        copies = count_copies(RESAMPLERS[name], weights, draws=4000)
        assert np.all(copies.sum(axis=1) == 12)
        expected = 12 * weights / 3.0
        error = np.abs(copies.mean(axis=0) - expected)
        # No resampler here varies more than independent draws do.
        spread = np.sqrt(expected * (1.0 - weights / 3.0) / 4000)
        assert np.all(error < 5.0 * spread)

    def test_never_copies_what_has_no_weight(self, name: str) -> None:
        copies = count_copies(RESAMPLERS[name], Vector([0.0, 0.7, 0.0, 0.3]), 500)
        assert np.all(copies[:, [0, 2]] == 0)

    def test_rejects_weights_that_say_nothing(self, name: str) -> None:
        rng = np.random.default_rng(0)
        for weights in (Vector([]), Vector([0.0, 0.0])):
            with pytest.raises(ValueError):
                RESAMPLERS[name].indices(weights, rng)

    def test_runs_in_fastslam(self, name: str) -> None:
        motion = OdometryMotionModel(translation_noise=0.05, rotation_noise=0.05)
        sensor = PointSensor(
            "rb",
            RangeBearingModel(0.1, math.radians(1.0)),
            sensing_range=SensingRange(max_range=10.0),
        )
        dataset = Simulator(
            LandmarkWorld.ring(10, radius=9.0),
            motion,
            [sensor],
            np.random.default_rng(3),
        ).run(CircularPath(radius=6.0, steps_per_loop=24).odometry())
        assert dataset.ground_truth is not None
        slam = FastSlam(
            motion,
            KnownCorrespondence(),
            np.random.default_rng(1),
            num_particles=30,
            resampler=RESAMPLERS[name],
            resample_threshold=1.0,
        )
        result = SlamRunner(slam, runtime_checks=False).run(dataset)
        report = Evaluator().evaluate(result, dataset.ground_truth)
        assert report.landmarks_matched == 10
        assert report.position_rmse < 1.0


def test_residual_keeps_at_least_the_whole_copies() -> None:
    weights = Vector(np.random.default_rng(4).dirichlet(np.ones(50)))
    copies = count_copies(ResidualResampler(), weights, draws=200)
    assert np.all(copies >= np.floor(50 * weights))


def test_equal_weights_leave_the_particles_alone() -> None:
    """Nothing is left to chance, whatever the round-off in ``N · (1 / N)``."""
    for n in (3, 7, 49, 100):
        copies = count_copies(ResidualResampler(), Vector(np.full(n, 1.0 / n)), 5)
        assert np.all(copies == 1)


def test_variance_is_below_that_of_independent_draws() -> None:
    """Douc, Cappé & Moulines (2005) prove it for stratified and residual resampling:
    for any function of the particles, here the sum of a random one."""
    rng = np.random.default_rng(5)
    weights, function = Vector(rng.dirichlet(np.ones(30))), rng.normal(size=30)
    variance = {
        name: float(np.var(count_copies(resampler, weights, 4000) @ function))
        for name, resampler in RESAMPLERS.items()
    }
    assert variance["stratified"] < 0.8 * variance["multinomial"]
    assert variance["residual"] < 0.8 * variance["multinomial"]
