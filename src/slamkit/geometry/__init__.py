"""
Geometry
========
Manifold-valued, frame-typed geometric primitives.
"""
# src/slamkit/geometry/__init__.py

from slamkit.geometry.manifold import Manifold
from slamkit.geometry.mean import ManifoldMean
from slamkit.geometry.numerical import NumericalJacobian
from slamkit.geometry.point import Point, Point2, Point3
from slamkit.geometry.pose import Geometry, Pose, Situated, TransformedPoint
from slamkit.geometry.ray import Ray
from slamkit.geometry.se2 import SE2, InPlane, PlanarGeometry
from slamkit.geometry.se3 import SE3, InSpace, SpatialGeometry
from slamkit.geometry.so3 import SO3
from slamkit.geometry.sphere import Sphere

__all__ = [
    "SE2",
    "SE3",
    "SO3",
    "Geometry",
    "InPlane",
    "InSpace",
    "Manifold",
    "ManifoldMean",
    "NumericalJacobian",
    "PlanarGeometry",
    "Point",
    "Point2",
    "Point3",
    "Pose",
    "Ray",
    "Situated",
    "SpatialGeometry",
    "Sphere",
    "TransformedPoint",
]
