"""
SLAMkit
=======
A strongly-typed, composable SLAM toolkit.

Subpackages, in dependency order:

* ``core``        -- typed arrays, frame and space tags, ids, angles
* ``geometry``    -- manifolds: ``SE2[To, From]``, ``Point2[F]``, and their 3D siblings
* ``probability`` -- Gaussians, innovations, noise models
* ``sensing``     -- measurements, measurement models, sensors, observations
* ``motion``      -- controls and motion models
* ``association``    -- data association: known, nearest-neighbour, JCBB
* ``initialization`` -- when and where new landmarks enter the map
* ``estimation``     -- SLAM backends: EKF/UKF, FastSLAM 1.0/2.0, GraphSLAM
* ``simulation``, ``pipeline``, ``evaluation`` -- data, running, scoring
* ``visualization``  -- figures and films of runs; rendering needs the ``viz`` extra
"""
# src/slamkit/__init__.py

__version__ = "0.1.0"
