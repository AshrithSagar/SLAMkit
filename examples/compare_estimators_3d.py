"""
Compare estimators in 3D
========================
The estimators of ``compare_estimators.py``, unchanged, on a robot that climbs a
helix: a 3D lidar with known correspondence, one that sees less far and has to
tell landmarks apart itself, and a camera that only measures directions.
"""
# examples/compare_estimators_3d.py

from comparison import Comparison
from suites import SpatialSuite

if __name__ == "__main__":
    Comparison(SpatialSuite(), seed=7).run()
