"""
Optimise a g2o pose graph
=========================
Reads a 2D or 3D pose graph, optimises it and reports the error before and after::

    uv run --extra sparse python examples/optimize_g2o.py PATH [--output OUT]

``--start edges`` ignores the poses in the file and chains them along the edges.
``--start chordal`` solves for them, the rotations first. Both help when the file's own
estimate is too far off to optimise from.
"""
# examples/optimize_g2o.py

import argparse
import time
from pathlib import Path
from typing import ClassVar

from typingkit.core import RuntimeOptions

from slamkit.core import Space
from slamkit.datasets import (
    G2oFile,
    PlanarG2oFormat,
    PoseGraph,
    SpatialG2oFormat,
)
from slamkit.estimation.graph import (
    BetweenFactor,
    ChordalRelaxation,
    DenseSolver,
    Dogleg,
    GaussNewton,
    LevenbergMarquardt,
    LinearSolver,
    Optimizer,
    PoseInitializer,
    SpanningTree,
    Values,
)
from slamkit.estimation.graph.sparse import SparseSolver


class OptimizeG2o:
    SOLVERS: ClassVar[dict[str, type[LinearSolver]]] = {
        "sparse": SparseSolver,
        "dense": DenseSolver,
    }
    OPTIMIZERS: ClassVar[dict[str, type[Optimizer]]] = {
        "lm": LevenbergMarquardt,
        "gn": GaussNewton,
        "dogleg": Dogleg,
    }

    STARTS: ClassVar[dict[str, PoseInitializer | None]] = {
        "file": None,
        "edges": SpanningTree(),
        "chordal": ChordalRelaxation(SparseSolver()),
    }

    def __init__(self) -> None:
        parser = argparse.ArgumentParser(description="Optimise a g2o pose graph.")
        parser.add_argument("path", type=Path, help="a .g2o file, SE2 or SE3")
        parser.add_argument(
            "--output", type=Path, help="write the optimised graph here"
        )
        parser.add_argument("--solver", choices=self.SOLVERS, default="sparse")
        parser.add_argument("--optimizer", choices=self.OPTIMIZERS, default="lm")
        parser.add_argument("--start", choices=self.STARTS, default="file")
        parser.add_argument("--iterations", type=int, default=50)
        self._arguments = parser.parse_args()

    def run(self) -> None:
        path: Path = self._arguments.path
        with RuntimeOptions.scoped(validate=False):
            match G2oFile.detect_format(path):
                case PlanarG2oFormat() as planar:
                    self._optimize(G2oFile(planar), path)
                case SpatialG2oFormat() as spatial:
                    self._optimize(G2oFile(spatial), path)

    def _optimize[S: Space](self, file: G2oFile[S], path: Path) -> None:
        pose_graph = file.read(path)
        graph, values = pose_graph.graph, pose_graph.values
        initializer = self.STARTS[self._arguments.start]
        if initializer is not None:
            values = self._from_edges(pose_graph, initializer)
        print(f"{len(values)} poses, {len(graph)} factors")
        solver = self.SOLVERS[self._arguments.solver]()
        optimizer = self.OPTIMIZERS[self._arguments.optimizer](
            max_iterations=self._arguments.iterations, solver=solver
        )
        start = time.perf_counter()
        result = optimizer.optimize(graph, values)
        elapsed = time.perf_counter() - start
        print(
            f"error {result.initial_error:.6g} -> {result.final_error:.6g} "
            f"in {result.iterations} iterations, {elapsed:.1f} s "
            f"({'converged' if result.converged else 'not converged'})"
        )
        output: Path | None = self._arguments.output
        if output is not None:
            file.write(output, PoseGraph(graph, result.values))
            print(f"wrote {output}")

    @staticmethod
    def _from_edges[S: Space](
        pose_graph: PoseGraph[S], initializer: PoseInitializer
    ) -> Values[S]:
        edges = [f for f in pose_graph.graph if isinstance(f, BetweenFactor)]
        root = min(pose_graph.values.poses)
        return initializer.initialize(edges, root, pose_graph.values[root])


if __name__ == "__main__":
    OptimizeG2o().run()
