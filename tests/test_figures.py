"""The ready-made figures, checked as data."""

from dataclasses import replace

import numpy as np
import pytest
from recorded_runs import MOTION, MOTION3, STEPS, climb, drive

from slamkit.association import KnownCorrespondence
from slamkit.core import Matrix, Planar, Spatial
from slamkit.estimation import EkfSlam, GraphSlam
from slamkit.motion import (
    Odometry,
    Odometry3,
)
from slamkit.pipeline import Dataset
from slamkit.probability import ChiSquare
from slamkit.visualization import (
    BeliefRecorder,
    Chart,
    Figure,
    GaussianSource,
    GraphSource,
    OrbitView,
    Recording,
    Role,
    Scene,
    TopView,
)
from slamkit.visualization.figures import (
    ComparisonFigure,
    ConsistencyFigure,
    OptimizationFigure,
    PoseErrors,
    RunAnimation,
    Setting,
    SnapshotFigure,
    TrajectoryFigure,
)


@pytest.fixture(scope="module")
def plane() -> Dataset[Planar, Odometry]:
    return drive()


@pytest.fixture(scope="module")
def ekf(plane: Dataset[Planar, Odometry]) -> Recording[Planar]:
    source = GaussianSource(EkfSlam(MOTION, KnownCorrespondence()))
    return BeliefRecorder[Planar, Odometry].record(source, plane)


@pytest.fixture(scope="module")
def setting(plane: Dataset[Planar, Odometry]) -> Setting[Planar]:
    return Setting[Planar].of(plane, MOTION, TopView())


class TestFigures:
    def test_consistency_of_a_known_error(self, ekf: Recording[Planar]) -> None:
        truth = drive().ground_truth
        assert truth is not None
        errors = PoseErrors.of(ekf, truth)
        assert errors.dof == 3
        assert errors.steps.tolist() == list(range(1, STEPS + 1))
        belief = ekf.at(4).belief
        error = truth.trajectory[4].ominus(belief.pose)
        assert belief.pose_covariance is not None
        expected = error @ np.linalg.inv(belief.pose_covariance) @ error
        assert float(errors.nees[3]) == pytest.approx(float(expected))
        np.testing.assert_allclose(
            errors.deviations[3], np.sqrt(np.diag(belief.pose_covariance))
        )

    def test_consistency_figure(self, ekf: Recording[Planar]) -> None:
        truth = drive().ground_truth
        assert truth is not None
        figure = ConsistencyFigure(truth, {"a": ekf, "b": ekf}).build()
        assert [len(column.panels) for column in figure.columns] == [4, 4]
        panels = [panel for panel in figure if isinstance(panel, Chart)]
        assert [p.title for p in panels[1:4]] == ["Left error", "Heading error", "NEES"]
        for panel in panels:
            assert panel.y_range is not None
            low, high = panel.y_range
            for curve in panel.curves:
                assert low <= float(curve.y.min())
                assert float(curve.y.max()) <= high

    def test_consistency_figure_skips_a_singular_covariance(
        self, ekf: Recording[Planar]
    ) -> None:
        """As a particle filter has once all its particles share one pose."""
        truth = drive().ground_truth
        assert truth is not None
        first, second, *rest = ekf.moments
        certain = replace(second.belief, pose_covariance=Matrix(np.zeros((3, 3))))
        moments = (first, replace(second, belief=certain), *rest)
        recording = replace(ekf, moments=moments)
        assert np.isnan(PoseErrors.of(recording, truth).nees).tolist() == [
            True,
            *[False] * (STEPS - 1),
        ]
        figure = ConsistencyFigure(truth, {"a": recording}).build()
        for panel in figure:
            assert isinstance(panel, Chart)
            assert panel.y_range is not None
            assert np.all(np.isfinite(panel.y_range))

    @pytest.mark.parametrize(
        ("singular", "expected"),
        [
            (0, "of steps in the 95% interval"),
            (4, f"of {STEPS - 4} defined steps in the 95% interval"),
            (STEPS, "undefined: no covariance of full rank"),
        ],
    )
    def test_undefined_nees_counts_neither_way(
        self, ekf: Recording[Planar], singular: int, expected: str
    ) -> None:
        truth = drive().ground_truth
        assert truth is not None
        nees = PoseErrors.of(ekf, truth).nees[singular:]
        low, high = (ChiSquare.quantile(p, 3) for p in (0.025, 0.975))
        share = f"{np.mean((nees >= low) & (nees <= high)):.0%} " if len(nees) else ""
        nothing = Matrix(np.zeros((3, 3)))
        start, *moments = ekf.moments
        certain = [
            replace(m, belief=replace(m.belief, pose_covariance=nothing))
            for m in moments[:singular]
        ]
        recording = replace(ekf, moments=(start, *certain, *moments[singular:]))
        panel = ConsistencyFigure(truth, {"a": recording}).build().columns[0].panels[-1]
        assert isinstance(panel, Chart)
        assert panel.note == share + expected

    def test_legends_explain_each_mark_once(
        self, setting: Setting[Planar], ekf: Recording[Planar]
    ) -> None:
        figure = TrajectoryFigure(setting, ekf).build()
        labels = [key.label for key in figure.legend()]
        assert len(labels) == len(set(labels))
        assert {"true path", "dead reckoning", "estimate"} <= set(labels)
        assert labels[-1] == "95% confidence region"
        assert labels[:-1] == [role.value for role in Role if role.value in labels]

    def test_compared_scenes_show_the_same_area(
        self, setting: Setting[Planar], ekf: Recording[Planar]
    ) -> None:
        figure = ComparisonFigure(setting, {"one": ekf, "two": ekf}, columns=2).build()
        assert [len(column.panels) for column in figure.columns] == [2, 1]
        assert len(self._extents(figure)) == 1

    def test_snapshots_zoom_in_on_the_robot(
        self, setting: Setting[Planar], ekf: Recording[Planar]
    ) -> None:
        moments = {3: "early", 9: "late"}
        figure = SnapshotFigure(setting, ekf, moments, window=5.0).build()
        for panel in figure:
            assert isinstance(panel, Scene)
            np.testing.assert_allclose(panel.extent.size, 5.0)

    def test_snapshots_only_show_steps_that_were_recorded(
        self, plane: Dataset[Planar, Odometry], setting: Setting[Planar]
    ) -> None:
        """Otherwise a panel called "step 8" would show step 5."""
        source = GaussianSource(EkfSlam(MOTION, KnownCorrespondence()))
        thinned = BeliefRecorder[Planar, Odometry].record(source, plane, every=5)
        SnapshotFigure(setting, thinned, {5: "step 5", STEPS: "the end"}).build()
        with pytest.raises(ValueError, match=r"step 8 was not recorded.* 5 and 10"):
            SnapshotFigure(setting, thinned, {8: "step 8"}).build()

    def test_snapshots_do_not_state_an_unknown_deviation(
        self, plane: Dataset[Planar, Odometry], setting: Setting[Planar]
    ) -> None:
        slam = GraphSlam(MOTION, KnownCorrespondence(), optimize_every=STEPS)
        source = GraphSource(slam, covariances=True)
        recording = BeliefRecorder[Planar, Odometry].record(source, plane)
        moments = {STEPS - 1: "before", STEPS: "after"}
        before, after = SnapshotFigure(setting, recording, moments).build()
        assert isinstance(before, Scene) and isinstance(after, Scene)
        assert before.note == ""
        assert after.note.startswith("σ 0.")

    def test_animations_end_at_the_end(
        self, setting: Setting[Planar], ekf: Recording[Planar]
    ) -> None:
        animation = RunAnimation(setting, ekf, stride=5).build()
        assert len(animation.frames) == 4  # steps 0, 5, 10 and the last
        # Nothing has been mapped in the first frame, yet its legend is complete.
        assert len({frame.legend() for frame in animation.frames}) == 1
        labels = [key.label for key in animation.frames[0].legend()]
        assert "mapped landmark" in labels
        assert len(set[str]().union(*map(self._extents, animation.frames))) == 1

    @staticmethod
    def _extents(figure: Figure) -> set[str]:
        """The distinct areas shown by the figure's scenes."""
        extents: set[str] = set()
        for panel in figure:
            if isinstance(panel, Scene):
                extents.add(str(panel.extent))
        return extents

    def test_figures_are_the_same_in_space(self) -> None:
        dataset = climb()
        setting = Setting[Spatial].of(dataset, MOTION3, OrbitView())
        source = GraphSource(GraphSlam(MOTION3, KnownCorrespondence()))
        recording = BeliefRecorder[Spatial, Odometry3].record(source, dataset)
        belief = source.snapshot()
        for figure in (
            TrajectoryFigure(setting, recording).build(),
            OptimizationFigure(setting, belief, belief).build(),
        ):
            for panel in figure:
                assert isinstance(panel, Scene)
                assert panel.extent.size.shape == (3,)

    def test_truth_is_required(self, plane: Dataset[Planar, Odometry]) -> None:
        blind = Dataset(plane.initial_pose, plane.steps)
        with pytest.raises(ValueError, match="ground truth"):
            Setting[Planar].of(blind, MOTION, TopView())
