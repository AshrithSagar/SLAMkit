"""
Visualization
=============
Pictures of SLAM, in three steps that do not know about each other's insides:

* *record* a run: a ``BeliefSource`` takes snapshots of one kind of estimator;
* *describe* a figure: ``slamkit.visualization.figures`` arranges scenes and
  charts, which are plain values in terms of roles, not colours;
* *render* it: ``slamkit.visualization.rendering`` draws a figure in a ``Theme``.

Only the renderers need a plotting library (the ``viz`` extra). They are never
imported from here.
"""
# src/slamkit/visualization/__init__.py

from slamkit.visualization.belief import (
    Belief,
    BeliefSource,
    EstimateSource,
    GaussianSource,
    GraphBelief,
    GraphSource,
    ParticleBelief,
    ParticleSource,
)
from slamkit.visualization.bounds import Bounds
from slamkit.visualization.elements import (
    Cloud,
    LegendKey,
    Link,
    Links,
    Mark,
    Markers,
    Note,
    Painter,
    Path,
    Region,
    Robot,
    SceneElement,
)
from slamkit.visualization.ellipsoid import Ellipsoid
from slamkit.visualization.figure import (
    Animation,
    Band,
    Chart,
    Column,
    Curve,
    Event,
    Figure,
    Level,
    Panel,
    PanelVisitor,
    Scene,
)
from slamkit.visualization.recording import (
    BeliefRecorder,
    DeadReckoning,
    Moment,
    Recording,
)
from slamkit.visualization.role import Role
from slamkit.visualization.theme import Style, Symbol, Theme
from slamkit.visualization.view import Floor, OrbitView, Tick, TopView, View

__all__ = [
    "Animation",
    "Band",
    "Belief",
    "BeliefRecorder",
    "BeliefSource",
    "Bounds",
    "Chart",
    "Cloud",
    "Column",
    "Curve",
    "DeadReckoning",
    "Ellipsoid",
    "EstimateSource",
    "Event",
    "Figure",
    "Floor",
    "GaussianSource",
    "GraphBelief",
    "GraphSource",
    "LegendKey",
    "Level",
    "Link",
    "Links",
    "Mark",
    "Markers",
    "Moment",
    "Note",
    "OrbitView",
    "Painter",
    "Panel",
    "PanelVisitor",
    "ParticleBelief",
    "ParticleSource",
    "Path",
    "Recording",
    "Region",
    "Robot",
    "Role",
    "Scene",
    "SceneElement",
    "Style",
    "Symbol",
    "Theme",
    "Tick",
    "TopView",
    "View",
]
