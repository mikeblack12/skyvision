# SkyVision

Multi-spectral (RGB + thermal + NIR) perception, planning and safety stack for
autonomous UAVs, implementing the *Multi-Spectral Autonomous UAV Vision System*
design spec. Target compute: Jetson Orin NX 16 GB at 25 W. Target airframes:
PX4 / ArduPilot multirotors, DJI enterprise (Payload SDK), and a fixed-wing
variant for unmanned light-aircraft conversions (A22 Foxbat class).

```
sensors ─► time sync ─┬─► SAFETY PATH (30 Hz)      stereo depth ─► raw points ───────────────┐
                      │                            VIO, thermal-only detector (DLA)          │
                      └─► SEMANTIC PATH (15 Hz)    RGB+thermal fusion net ─► depth/seg/det    │
                                   │                                                        │
                    world model:   voxel map + ESDF, 3D tracks, pose                         │
                                   │                                                        │
                    planning:      speed governor ─► global cost-to-go ─► local planner      │
                                   ─► tracking MPC                                           │
                                   │                                                        ▼
                    safety:        supervisor (integrity levels) ─► geofence + CBF filter ◄─ raw points
                                   │
                    vehicle:       PX4 (DDS/MAVLink) │ ArduPilot │ DJI PSDK │ simulator
```

## Quick start

```bash
pip install -e .                      # numpy, scipy, pyyaml
python -m unittest discover -s tests  # 59 unit tests (5 need PyTorch) + 2 end-to-end SIL tests (~2 min)
python sim/run_sil.py --trees 40 --seed 3 -v
python sim/run_sil.py --fault depth_blackout   # watch NOMINAL -> SAFE_STOP -> recovery
```

Training and export need `pip install -e ".[train]"` (PyTorch); the aircraft
runtime needs `".[runtime]"` plus JetPack's TensorRT.

## Windows executable

Two ways to ship SkyVision as an `.exe`:

| | `skyvision.exe` (launcher) | `skyvision-standalone.exe` (PyInstaller) |
| --- | --- | --- |
| Size | ~3 MB | ~60-90 MB |
| Needs Python on the target PC | Yes, 3.10+ (installs its own libraries on first run) | No |
| How to build | `python tools/build_exe.py` on any OS with Go 1.22+ (cross-compiles) | `packaging\windows\build_standalone.bat` on Windows, or the GitHub workflow |
| Also builds | Windows ARM64 and Linux versions | Windows x64 only |

Usage is the same for both:

```bat
skyvision.exe selftest            :: built-in tests (add --full for the end-to-end SIL missions)
skyvision.exe sil --trees 40      :: obstacle-avoidance mission in the built-in simulator
skyvision.exe sar                 :: search-and-rescue scenario suite -> sar_results\
skyvision.exe px4 --anchor origin :: fly against PX4 SITL / Gazebo over MAVLink (UDP 14540)
skyvision.exe export-world forest.sdf
skyvision.exe info
```

On first run the launcher unpacks the app to `%LOCALAPPDATA%\SkyVision`, finds Python
(`py -3.13` ... `py -3.10`, then `python`), and if numpy/scipy/matplotlib/pyyaml/pymavlink
are missing it asks once and installs them into a private environment there. Options:
`--sv-yes` (no prompt), `--sv-reinstall`, `--sv-info`, `--sv-python PATH`, `--sv-private`.

Both executables are unsigned, so Windows SmartScreen will say "Windows protected your PC"
the first time: click **More info → Run anyway**, or sign them with your code-signing
certificate (`signtool sign /fd SHA256 /a skyvision.exe`).

`.github/workflows/build-windows.yml` builds both on GitHub and tests them on a real
Windows runner (run it from the Actions tab, or push a `v*` tag).

## Route memory: faster repeat flights (teach and repeat)

The first flight between two points explores. After it succeeds, SkyVision
saves the obstacle map and the flown path. Later flights between the same
points:

1. load the remembered map as a prior (live sensing always overrides it);
2. straighten the path and relax it like an elastic band into smooth curves,
   keeping at least 1.3 m (target 1.6 m) from remembered obstacles;
3. plan the fastest speed profile: limited by turn radius (4.5 m/s² lateral),
   acceleration/braking (3 m/s²) and the live sensing-range speed cap;
4. follow that route, but check the next 3 s against the **live** map and
   tracked people every cycle. If something new blocks it, the normal planner
   takes over until the route is clear, and the updated map is remembered.

The safety filter and the sensing-range speed cap are never bypassed: a new
obstacle can only be seen within the camera's range, so memory cannot raise
the top speed past what the drone could stop for. It removes the other
slowdowns (exploring unknown space, hesitant turns, detours).

```bash
skyvision sil --repeat 3                 # learn, then fly the same route twice more
skyvision sil --repeat 3 --block-route   # a new tree appears on the learned route
skyvision sil --memory route.npz         # keep the memory between program runs
skyvision px4 --anchor origin --memory-dir routes   # with PX4 (one file per start/goal pair)
```

Measured (third flight vs first; zero collisions in all 47 flights):

| Setup | Faster by | Notes |
| --- | --- | --- |
| Built-in simulator, 35 m course, 5 forests | 11-23 % (typ. 20 %) | 100 % of repeat flights on the remembered route |
| Built-in simulator, 60 m course, 4 dense forests | 3-26 % (avg. 15 %) | peak 10.3 m/s |
| New tree placed on the learned route, 2 forests | -12 % to +29 % | detected and avoided every time; the next flight routes around it |
| PX4 SITL, 35 m out and back, 8 m/s cap | 5-8 % | PX4's default 3 m/s² acceleration limit dominates; raise `MPC_ACC_HOR` (ArduPilot: `WPNAV_ACCEL`) within your airframe's limits |

Known gaps: one 40-tree forest where the *first* (exploring) flight stalls, so
nothing is learned; repeat flights need the same local frame (same GPS/EKF
origin). GPS-denied repeat flights would need visual relocalisation, which is
not implemented yet.

## Repository map

| Path | What it does | Spec section |
| --- | --- | --- |
| `skyvision/core/` | Types, YAML config, time sync with gyro motion compensation | Sensor pipeline, temporal alignment |
| `skyvision/calibration/camera.py` | Pinhole model, depth-correct RGB↔thermal reprojection, temperature-indexed thermal intrinsics, bounded online rotation refinement (NMI on edges) | Calibration |
| `skyvision/perception/stereo.py` | Stereo matcher (OpenCV SGBM or NumPy SAD + LR check), depth + σ | Stereo depth |
| `skyvision/perception/depth_fusion.py` | Mono→metric scale/shift fit, inverse-variance stereo/mono fusion | Depth |
| `skyvision/perception/thermal.py` | Fixed radiometric normalisation, FFC freeze detection | Thermal pre-processing |
| `skyvision/perception/quality.py` | Per-modality quality vector for the gate and health, blur-limited exposure | Modality gating, motion blur |
| `skyvision/perception/lifting.py` | Fused ∪ thermal-only detection merge, 2D→3D lifting | 3D detection, redundancy |
| `skyvision/perception/tracker.py` | 3D Kalman tracker, Mahalanobis gating, Hungarian assignment | Tracking |
| `skyvision/models/` | **PyTorch** fusion network (gated cross-modal attention, modality dropout, depth/seg/det heads, LoRA), losses, dataset with synthetic degradations, trainer with replay + distillation, ONNX export | Fusion, learning |
| `skyvision/mapping/voxel_map.py` | Log-odds voxel map, windowed ESDF, semantic cost, frontiers (CPU stand-in for nvblox) | Mapping |
| `skyvision/planning/speed_governor.py` | Speed cap from live sensing range | Speed follows sensing |
| `skyvision/planning/global_planner.py` | Dijkstra cost-to-go field + route | Global route |
| `skyvision/planning/local_planner.py` | Risk-aware primitive + route-following planner, CVaR on agent predictions | Local trajectory |
| `skyvision/planning/mpc.py` | Linear tracking MPC (acados NMPC in production) | MPC |
| `skyvision/planning/exploration.py` | Frontier scoring, 2-opt tour, breadcrumbs | Exploration |
| `skyvision/safety/cbf.py` | CBF velocity filter on raw depth, exact QP projection | Safety filter |
| `skyvision/safety/geofence.py` | Keep-in / no-fly prisms, uncertainty-shrunk margins, CBF half-planes, signed zone files | Geofencing |
| `skyvision/safety/supervisor.py` | Integrity-level state machine with hysteresis and timed fallbacks | Safety and fallback |
| `skyvision/vehicle/` | Adapter interface; PX4 + ArduPilot (MAVLink), DJI PSDK, point-mass simulator | Vehicle abstraction |
| `skyvision/fixedwing/avoidance.py` | Turn radius, required detection range, escape selection, glide-reachable landing sites | Fixed-wing variant |
| `skyvision/learning/` | Reward, Gym-style nav env, PPO + BC + KL anchor, stratified replay, promotion gate, shadow mode, rollout, active-learning triggers | Learning architecture |
| `skyvision/runtime/` | Autonomy pipeline, event ring-buffer logger, TensorRT engine runner | Runtime |
| `ros2/skyvision_node.py` | ROS 2 node for PX4 over uXRCE-DDS | Integration |
| `deploy/` | Jetson setup, ONNX export, TensorRT engine builds (FP16 GPU / INT8 DLA) | Deployment |
| `tools/` | FLIR ADAS → YOLO conversion, thermal detector training | Training data |
| `configs/` | Multirotor and fixed-wing parameters, thermal dataset file | — |

## Testing against a real PX4 flight stack

`sim/px4_sitl_mission.py` flies SkyVision against PX4 over MAVLink (offboard,
UDP 14540). PX4 provides physics, EKF2, controllers, geofence and failsafes;
SkyVision provides perception, planning and the safety filter. Obstacles are a
virtual forest that a virtual depth sensor ray-casts at PX4's *estimated* pose.
The same forest can be exported as a Gazebo world so you see the trees too.

**With Gazebo + QGroundControl (your machine, needs X11 and Docker):**

```bash
pip install -r sim/px4/requirements-sim.txt
./sim/px4/run_gazebo_qgc.sh          # xhost +local:docker, docker run px4io/px4-sitl-gazebo,
                                     # QGC via flatpak, then 4 missions; results in sitl_results/
```

**Headless, no GPU (PX4's built-in SIH physics):**

```bash
cd ~/PX4-Autopilot && make px4_sitl_default          # once
PX4_DIR=~/PX4-Autopilot ./sim/px4/start_px4_sih.sh
python sim/px4_sitl_mission.py --anchor origin                     # outbound
python sim/px4_sitl_mission.py --anchor origin                     # and back
python sim/px4_sitl_mission.py --anchor origin --fault depth_blackout
python sim/px4_sitl_mission.py --anchor origin --fault companion_loss
```

Results from PX4 main (commit 22229cd) with SIH, quadrotor airframe 10040,
30 virtual trees (plots and traces in `docs/sitl_results/`):

| Mission | Result | Min. clearance to trees | Notes |
| --- | --- | --- | --- |
| Outbound, 35 m through forest | Reached, landed, disarmed | 1.69 m | 14.6 s, peak 3.6 m/s |
| Return leg | Reached, landed, disarmed | 1.58 m | 16.0 s |
| 2 s depth blackout mid-flight | Reached, no collision | 1.67 m | NOMINAL → CONSERVATIVE → SAFE_STOP in 0.38 s; PX4 braked to hover; resumed after hysteresis |
| Companion computer crash | PX4 failsafe took over in 0.9 s, RTL, landed | 2.57 m | Return altitude above tree tops, below fence ceiling |

Bugs this testing found and fixed (each now has a regression test):

1. **Camera not facing travel direction.** With velocity-only setpoints the
   autopilot holds its take-off heading, so the forward depth camera looked
   sideways and the drone flew into an unseen tree. The controller now yaws
   toward travel and limits speed to 0.5 m/s outside the sensed cone. The pure
   Python simulator had hidden this by turning the vehicle automatically.
2. **Velocity setpoints too timid** for an autopilot with its own velocity
   loop; now the MPC's predicted velocity at the inner-loop response time.
3. **Layer clearances disagreed** (planner 0.8 m, filter 1.0 m): the planner
   picked gaps the safety filter would not enter and the vehicle hovered at the
   boundary. All planner clearances now derive from the filter's margin.
4. **Plan dithering** between near-equal options; added switch hysteresis.
5. PX4 operational details: arm from Hold (not Land); upload the fence relative
   to PX4 home in its local frame; keep `RTL_RETURN_ALT` above obstacles but
   below the fence ceiling.

Known observation: PX4 main's new geofence-avoidance RTL planner logs "Return
destination breaches geofence, will fly directly" although home is 20 m inside
the fence and PX4's main geofence check agrees. RTL still works (flies directly).
Worth re-checking on a PX4 release tag.

## Validation status

Be clear about what has and has not been exercised before anything flies.

| Component | Status |
| --- | --- |
| Core, calibration, perception (NumPy), mapping, planning, safety, supervisor, fixed-wing maths, learning utilities, logger, tools | **Unit-tested** (51 tests) |
| Full loop: map → global + local planning → MPC → geofence + CBF → simulated vehicle | **SIL-tested**: 14/14 missions (12 random 45-tree forests + 2 fault cases) reached the goal, zero collisions, worst clearance 1.33 m |
| Same loop against **PX4 SITL** (EKF2, controllers, failsafes) via the MAVLink adapter | **Tested** (SIH physics): 4/4 missions incl. depth blackout and companion crash; see table above |
| PyTorch fusion network, losses, trainer, PPO | Written and statically checked; **not executed here** (PyTorch was not installable in the build sandbox). `tests/test_models.py` runs automatically once torch is installed: run it first. |
| PX4 MAVLink adapter | **Tested against PX4 SITL** (arming, offboard, fence upload, params, failsafe) |
| TensorRT runner, ROS 2 node, ArduPilot adapter, DJI PSDK adapter, Gazebo/QGC script | Written against the documented APIs; **not yet run** (needs hardware, GPU/display or the vendor SDK). The DJI adapter also needs a small native PSDK bridge. |
| Trained weights | **None included.** Train with `skyvision/models/train.py` on your paired data. |

The NumPy stereo matcher, voxel map and linear MPC are portable reference
implementations. On the Jetson they are replaced by VPI/ESS stereo, nvblox and
acados NMPC behind the same interfaces. The simulator's depth sensor is ideal
ray casting, so SIL results show logic and safety-layer behaviour, not
perception accuracy.

## Safety notes

* The CBF filter consumes raw depth points directly. Keep it independent of the
  map and planner when integrating.
* Configure the flight controller's own failsafes (PX4 `COM_OF_LOSS_T`,
  ArduPilot `FS_GCS`) and upload the same geofence to it: it is the last line of
  defence if the companion computer fails.
* Field-test progression: SIL → HIL → tethered → safety pilot with takeover →
  supervised autonomy. Collision tests use heated mannequins, never people.
* The fixed-wing variant concerns an unmanned conversion of a crewed aircraft,
  which requires aviation-authority approval before flight.

## Licences to check before shipping

Ultralytics YOLOv8 is AGPL-3.0; OpenVINS and VINS-Fusion are GPL-3.0. Apache/BSD
alternatives: D-FINE / RT-DETR / YOLOX for detection, Basalt for VIO, NVIDIA
cuVSLAM under NVIDIA's licence.
