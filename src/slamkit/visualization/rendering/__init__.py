"""
Rendering
=========
Turning figures into pictures. The base classes are here. The renderers are in
modules named after their library and need the ``viz`` extra::

    from slamkit.visualization.rendering.matplotlib import MatplotlibRenderer
    from slamkit.visualization.rendering.plotly import PlotlyRenderer
"""
# src/slamkit/visualization/rendering/__init__.py

from slamkit.visualization.rendering.base import AnimationRenderer, Renderer

__all__ = [
    "AnimationRenderer",
    "Renderer",
]
