"""
Spaces
======
Phantom-typed ambient spaces: the plane and three-dimensional space.

Like the frame tags, these classes carry no data and are never instantiated.
They are the single extra type parameter that lets estimators, sensors and
motion models be written once: generic code says ``Pose[S, WorldFrame,
BodyFrame]`` and ``Point[S, WorldFrame]``, ``SE2`` and ``Point2`` are the
``Planar`` case, ``SE3`` and ``Point3`` the ``Spatial`` one. Handing a 3D sensor
to a 2D estimator is then a *static* error.

What a space means at run time -- which classes its values have -- is the
business of ``slamkit.geometry.Geometry``.
"""
# src/slamkit/core/spaces.py

from typing import final

from slamkit.core.namespace import Namespace

__all__ = [
    "Planar",
    "Space",
    "Spatial",
]


class Space(Namespace):
    """Base of all space tags; the bound of every ``S`` type parameter."""


@final
class Planar(Space):
    """The plane: points have 2 degrees of freedom, poses 3."""


@final
class Spatial(Space):
    """Three-dimensional space: points have 3 degrees of freedom, poses 6."""
