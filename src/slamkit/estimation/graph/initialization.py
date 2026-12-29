"""
Initial poses
=============
Where to start optimising a pose graph that comes without an estimate, or with a
poor one.

Gauss-Newton only finds the nearest valley, so the start decides which optimum it
ends in.
"""
# src/slamkit/estimation/graph/initialization.py

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from typing import final

from slamkit.core.frames import BodyFrame, WorldFrame
from slamkit.core.spaces import Space
from slamkit.estimation.graph.factors import BetweenFactor
from slamkit.estimation.graph.values import PoseKey, Values
from slamkit.geometry.pose import Pose

__all__ = [
    "PoseInitializer",
    "SpanningTree",
]


class PoseInitializer(ABC):
    """Works out poses from the relative poses between them."""

    @abstractmethod
    def initialize[S: Space](
        self,
        edges: Sequence[BetweenFactor[S]],
        root: PoseKey,
        pose: Pose[S, WorldFrame, BodyFrame],
    ) -> Values[S]:
        """A value for every pose in ``edges``, with ``root`` at ``pose``.

        Raises ``ValueError`` if the edges do not connect them all to ``root``.
        """


@final
class SpanningTree(PoseInitializer):
    """Chains the edges along the path with the fewest of them to each pose.

    Loop closures are shortcuts, so errors add up over far fewer steps than along
    the odometry. The price is that one wrong closure misplaces all that is reached
    through it. How precise an edge is plays no part.
    """

    def initialize[S: Space](
        self,
        edges: Sequence[BetweenFactor[S]],
        root: PoseKey,
        pose: Pose[S, WorldFrame, BodyFrame],
    ) -> Values[S]:
        neighbours: dict[
            PoseKey, list[tuple[PoseKey, Pose[S, BodyFrame, BodyFrame]]]
        ] = {root: []}
        for edge in edges:
            first, second, measured = edge.first, edge.second, edge.measured
            neighbours.setdefault(first, []).append((second, measured))
            neighbours.setdefault(second, []).append((first, measured.inverse()))

        values = Values[S]()
        values.set_pose(root, pose)
        queue = deque([root])
        while queue:
            key = queue.popleft()
            for neighbour, relative in neighbours[key]:
                if neighbour not in values:
                    values.set_pose(neighbour, values[key] @ relative)
                    queue.append(neighbour)
        if unreached := neighbours.keys() - values.poses.keys():
            raise ValueError(
                f"{len(unreached)} poses are not connected to {root}, "
                f"such as {min(unreached)}"
            )
        return values
