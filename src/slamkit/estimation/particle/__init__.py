"""
Particle-filter SLAM
====================
"""
# src/slamkit/estimation/particle/__init__.py

from slamkit.estimation.particle.fastslam import FastSlam
from slamkit.estimation.particle.gating import (
    OwnUncertainty,
    ParticleGating,
    SharedDrift,
)
from slamkit.estimation.particle.particle import Particle
from slamkit.estimation.particle.proposal import (
    LateMotionProposal,
    MotionProposal,
    ObservationProposal,
    PoseProposal,
)
from slamkit.estimation.particle.resampling import (
    MultinomialResampler,
    PositionalResampler,
    Resampler,
    ResidualResampler,
    StratifiedResampler,
    SystematicResampler,
)

__all__ = [
    "FastSlam",
    "LateMotionProposal",
    "MotionProposal",
    "MultinomialResampler",
    "ObservationProposal",
    "OwnUncertainty",
    "Particle",
    "ParticleGating",
    "PoseProposal",
    "PositionalResampler",
    "Resampler",
    "ResidualResampler",
    "SharedDrift",
    "StratifiedResampler",
    "SystematicResampler",
]
