"""SkyVision: multi-spectral perception, planning and safety stack for autonomous UAVs.

Layers (top to bottom, matching the design spec):
    core         - shared types, config, time synchronisation
    calibration  - camera models, RGB-thermal reprojection, online refinement
    perception   - stereo depth, depth fusion, thermal processing, quality,
                   3D lifting, multi-object tracking
    models       - PyTorch multi-spectral fusion network + export
    mapping      - voxel occupancy map and ESDF
    planning     - speed governor, local planner, exploration, MPC
    safety       - CBF safety filter, geofence, integrity supervisor
    vehicle      - flight-controller adapters (PX4, ArduPilot, DJI, sim)
    fixedwing    - turn-or-climb avoidance for fixed-wing airframes
    learning     - rewards, navigation env, replay, continual learning gates
    runtime      - pipeline orchestration and event logging
"""

__version__ = "0.1.0"
