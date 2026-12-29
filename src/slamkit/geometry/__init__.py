"""
Geometry
========
Manifold-valued, frame-typed geometric primitives.
"""
# src/slamkit/geometry/__init__.py

from slamkit.geometry.manifold import Manifold
from slamkit.geometry.mean import ManifoldMean
from slamkit.geometry.numerical import NumericalJacobian
from slamkit.geometry.point import Point, Point2
from slamkit.geometry.pose import Geometry, Pose, Situated, TransformedPoint
from slamkit.geometry.ray import Ray
from slamkit.geometry.se2 import SE2, InPlane, PlanarGeometry

__all__ = [
    "SE2",
    "Geometry",
    "InPlane",
    "Manifold",
    "ManifoldMean",
    "NumericalJacobian",
    "PlanarGeometry",
    "Point",
    "Point2",
    "Pose",
    "Ray",
    "Situated",
    "TransformedPoint",
]
