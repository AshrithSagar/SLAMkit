"""
Compare estimators
==================
Runs EKF-, UKF-, FastSLAM 1.0/2.0- and Graph-SLAM through four scenarios --
known correspondence, nearest-neighbour association, joint-compatibility
association, and a bearing-only camera -- and prints their accuracy against
ground truth.

Every run is assembled from the *same* motion model, sensors, associators and
landmark initialiser; only the estimator differs. This is one seed; run
``benchmark.py`` before drawing conclusions.
"""
# examples/compare_estimators.py

from comparison import Comparison
from suites import PlanarSuite

if __name__ == "__main__":
    Comparison(PlanarSuite(), seed=7).run()
