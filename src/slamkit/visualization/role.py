"""
Roles
=====
What a mark in a picture *means*. Scenes and charts speak only of roles; which
colour, width or symbol a role gets is the business of a ``Theme``.
"""
# src/slamkit/visualization/role.py

from enum import StrEnum

__all__ = [
    "Role",
]


class Role(StrEnum):
    """The meaning of a mark. The value is its name in a legend."""

    TRUTH = "true path"
    ODOMETRY = "dead reckoning"
    ESTIMATE = "estimate"
    HYPOTHESIS = "particle"
    TRUE_LANDMARK = "true landmark"
    LANDMARK = "mapped landmark"
    OBSERVATION = "observation"
    ASSOCIATION = "landmark error"
    MOTION_CONSTRAINT = "odometry constraint"
    LANDMARK_CONSTRAINT = "observation constraint"
    STRAINED_CONSTRAINT = "strained constraint (beyond 3σ)"
    REFERENCE = "expected"
