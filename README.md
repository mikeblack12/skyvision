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

## Sorter-inspired decisions: change, material, active light

An optical rice sorter makes thousands of reliable decisions a second with
three tricks: compare every grain to a known-good reference, look at colours
the eye cannot see (NIR), and control the lighting. SkyVision borrows all three.

### 1. Change detection against the remembered map

On a repeat flight, live depth returns that land in space the memory says was
free (away from remembered obstacles, above the ground) are counted; once a
voxel has been hit twice, neighbouring voxels are grouped into a **change**
with a position, size and first-seen time. A remembered object only counts as
**gone** when most of what is seen of it again is free (grazing rays that
erode a trunk's edge are not a disappearance). If a new object sits within
the next 25 m of the remembered route, the drone leaves the route early and
lets the planner go around it in good time.

| Test (35 m course, 30-tree forests, new tree placed on the learned route) | Result |
| --- | --- |
| New tree detected | 5 / 5 forests, position error 0.13–0.53 m, first seen 0.24–2.46 s into the flight |
| False changes, unchanged world | 0 in 5 forests (was 135+ per flight before ground and edge filtering) |
| False changes, changed world | 0 in 5 forests |
| Early reaction vs reacting only when blocked | equal or faster in 5 / 5 (one forest 10.7 s vs 13.3 s); no collisions; safety-filter interventions fewer in 1, more in 3, equal in 1, so the early detour is not yet smoother |

### 2. Spectral material classifier

Each depth return gets a material from the RGB, NIR and thermal pixels at that
point: foliage, wood, soil, concrete, metal or **warm body** (person or
animal). The physics: living leaves are bright in NIR and dark in red, people
are 5–15 K warmer than the air day and night, bare metal mirrors the cold sky
in thermal. Fog is removed using each pixel's depth; at night the visible
channels are dropped and the NIR lamp's range limit is modelled.

The decision is cost-based, like a sorter's sensitivity setting: missing a
person costs far more than a detour. `hazard_cost` is the knob. Results then
feed safety directly:

* **people / animals: +2.0 m** clearance; **metal (poles, masts): +0.6 m**;
* the extra margin goes into the safety filter (per point), the local planner,
  the global route and the route-memory check;
* evidence is combined per 0.5 m cell over several looks (the sorter's
  second look), so one noisy pixel cannot block a gap.

Per-object test on held-out synthetic objects, 2–20 m range:

| Condition | People given full clearance | Metal given full clearance | Other materials given unnecessary extra |
| --- | --- | --- | --- |
| Day | 97 % | 96 % | 25 % |
| Night (no visible light) | 100 % | 65 % | 5 % |
| Fog (visibility ~ 25 m) | 97 % | 90 % | 27 % |

Night metal is the weak spot: painted metal at night looks like everything
else. Sun-heated concrete looks like a person in daytime thermal, so concrete
gets extra room (a detour, not a risk).

Missions with two people and two metal poles placed 2 m beside the direct
line (25-tree forests, 4 seeds per condition, zero collisions everywhere):

| | Closest pass to a person | Closest pass to a pole | Flight time |
| --- | --- | --- | --- |
| Materials off | 2.04 m | 1.46 m | 9.2–18.8 s |
| Materials on, day | 5.46 m | 1.51 m | 10.7–13.1 s |
| Materials on, night | 3.40 m | 2.02 m | 11.5–14.2 s |
| Materials on, fog | 5.31 m | 2.83 m | 11.5–12.1 s |

Target clearance with materials on: 3.15 m from people, 1.75 m from metal.
(These figures predate the sun/shade thermal model of section 4, which
replaced the simpler one; section 4's "single temperature" column is the
current baseline.)
The simulated cameras use idealised noise and a fixed fog model, so these
numbers show the decision logic working, not field accuracy; the classifier
needs training on real RGB/NIR/thermal pixels from your cameras.

```bash
skyvision sil --hazards                                  # people and poles, materials off
skyvision sil --hazards --materials --conditions night   # classifier on, at night
```

### 3. Active NIR on/off differencing

Fire the NIR lamp on alternate frames, align the unlit frame to the lit one
(phase correlation) and subtract. Sunlight and the far scene cancel; what is
left came back from our lamp, so it is near. A Hessian ridge filter, grouped
by orientation, then finds long thin lines: **wires**. Range follows from
the return strength (1/r²); the safety layer uses the near end of that
interval.

Synthetic test: a 1.2 px wire painted exactly the brightness of the overcast
sky behind it (invisible to a normal camera):

| Wire distance | 2 m | 3 m | 4 m | 5 m | 6 m |
| --- | --- | --- | --- | --- | --- |
| Found with lamp differencing | 100 % | 100 % | 100 % | 85 % | 0 % |
| Found in a normal frame | 0 % | 0 % | 0 % | 0 % | 0 % |

No false wires in 40 wire-free frames. Range scales with the square root of
lamp power. `OakDFloodToggler` drives the OAK-D Pro flood light for this; it
is written against the DepthAI API but **not yet run on a camera**. The
reference implementation takes ~0.7 s per 320×240 frame in NumPy, so it needs
a GPU or C port before it runs at frame rate.

### 4. Learning from temperature patterns

One thermal reading ("8 K above air") fits a person and sun-baked concrete
alike. Where the heat comes from separates them, and that shows as a pattern
across an object and across views:

* **sun vs shade:** a person's shaded side is as warm as the sunlit side
  (internal heat); concrete, soil and painted metal are warm only where the
  sun hits. Sunlight per pixel comes from the sun direction, the surface
  normal and a shadow test through the drone's own map;
* **viewing angle:** bare metal is a mirror in thermal, so it shows cold sky
  above eye level and warm ground below, changing as the drone moves.

Each object (touching map columns) collects these readings, and every
material is scored by how well its physics (internal heat, sun gain,
emissivity) explains them (Bayesian marginal likelihood). One extra rule: if
the temperature pattern alone says "person" with at least 50 % probability,
colour cannot overrule it.

Fly-by test: 65 m corridor past people, concrete pillars, metal poles, trunks
and bushes, with real tree shadows; both methods see the same frames
(5 layouts per condition):

| Condition | Harmless objects given a person's clearance (single temperature → patterns) | People given full clearance |
| --- | --- | --- |
| Day | 14 → 1 of 45 | 14 → 15 of 15 |
| Overcast | 12 → 8 of 45 | 14 → 15 of 15 |
| Dusk (low sun) | 4 → 0 of 45 | 13 → 15 of 15 |
| Night | 2 → 2 of 45 | 15 → 15 of 15 |
| Fog | 12 → **18** of 45 (worse) | 15 → 15 of 15 |

Metal is unchanged: bare metal was already always found; painted metal
(5 of 8 by day, 2 of 10 at night) looks like concrete in every channel and
needs a shape cue (thin and tall), not temperature. In fog patterns are worse,
so `ThermalContext.recommended()` turns them off there.

Missions (25-tree forests with people, poles and concrete pillars beside the
direct line, 4 forests by day and 4 at night): with patterns 16 of 16 reached
the goal, with single temperatures 14 of 16 (two night flights stalled beside
a concrete pillar mistaken for a person). Zero collisions, people passed at
3.5 m or more, flight times within about 1 s.

**Thermal teacher** (`skyvision/learning/thermal_teacher.py`). Where temperature
is sure, it labels what the colour/NIR cameras see, and ground is labelled
soil by geometry. The colour model then gains new components for the local
look of harmless things; people and metal are never relearned from
self-labels. Test at a red-clay site (red soil, terracotta brick, unlike the
training data), 3 teaching flights by day/overcast:

* in held-out flights at that site, brick-pillar cells given a person's
  clearance fell from 90 % to 28 %; people and metal unchanged; a normal
  site unchanged;
* **the promotion gate rejected it every time**: on the generic safety check,
  2–4 of 400 hazard objects lost protection (red-painted poles and one person
  whose temperature pattern was ambiguous now look like "local brick"). The
  gate allows no drop at all in hazard protection, so the drone keeps the
  original classifier. The shape cue for thin poles is the next step before
  this can pass.

Not built: watching heating and cooling **over time**. Within a 10–20 s pass
surfaces barely change; it needs hovering for a minute or comparing repeat
flights at different times of day. Sun vs shade gives the same information
(where heat comes from) in a single pass.

```bash
skyvision sil --hazards --patterns --conditions day   # mission with temperature patterns
python sim/material_pass.py --conditions day,night --seeds 0,1   # fly-by comparison
python sim/teach_site.py                              # thermal teacher + promotion gate
```

## Survey LiDAR, real-time LiDAR, birds and the all-sensor speed limit

### Survey map (e.g. Phoenix LiDAR Systems) as the first flight's memory

A survey scanner's processed, classified LAS/LAZ point cloud becomes the
same kind of remembered map a successful flight leaves behind
(`skyvision/mapping/survey_import.py`). The first autonomous flight then
gets a straightened, speed-planned route through known space, and surveyed
wires (classes 13, 14, 16) and towers (15) become standing hazards that
live sensing cannot erase.

```bash
skyvision survey site.las --home E N H --start 0 0 2 --goal 35 0 2 --resolution 0.25 --out route.npz
skyvision sil --trees 30 --seed 1 --cable --memory route.npz      # fly it (simulator)
skyvision sil --cable --survey                                    # simulated survey + flight in one go
```

`--home` is the drone's local origin (home or EKF origin) in the survey's
projected coordinates; `--yaw` corrects grid north. LAZ needs
`pip install "laspy[lazrs]"` (plain LAS is read without it).

Simulated airborne survey (50 m altitude, ±37° scan, LAS written and read
back), 6 forests of 30 trees, first flight each time:

| | Exploring (no map) | Survey, exact alignment | Survey, 0.3 m off | Survey, 1 m off | Second flight after teaching |
| --- | --- | --- | --- | --- | --- |
| Mean time, 35 m course | 11.5 s | **9.9 s (−14 %)** | 10.3 s (−11 %) | 12.1 s (+5 %) | 9.7 s |
| Collisions | 0 | 0 | 0 | 0 | 0 |

With a **cable strung across the route at 2.2 m** (invisible to the depth
camera): exploring hit the cable in **4 of 6** forests; with the survey map
all **18 of 18** flights (three alignment errors) reached the goal, at least
1.6 m from the cable. Survey alignment must be within about 0.3 m; at 1 m
the map misleads more than it helps. The drone followed the survey route 45-100 % of
the time (79 % on average); where the live view disagreed with the survey,
the live planner took over, as designed.

Notes: Phoenix payloads are survey instruments (3-5 m minimum range,
55-75 W, 2-5 kg, usually nadir-mounted), so they build the map rather than
avoid obstacles live. A survey only vouches for space above the highest
return, so free space under a closed canopy stays unknown. Building the
optimiser for planned (not flown) routes also exposed a fallback that threw
away smoothing; it now picks the fastest route that keeps clearance.

### Real-time LiDAR and the all-sensor speed limit

`skyvision/perception/lidar.py` adds a perception LiDAR (Livox Mid-360-like,
360 x 59 deg, 10 Hz): a noise filter for insects, rain and dust (a return
must have a neighbour in the same scan or near the previous scan, radius
growing with range), moving-object detection, and a Livox SDK2 UDP driver
(written from the protocol, **not run on a sensor**).

The speed limit (`suite_cap` in `planning/speed_governor.py`) now asks every
sensor what it can see: for each class that must be seen (obstacles; birds
when present) the best sensor sets that class's speed from its live range,
its frame rate (frames needed x frame time is added to the reaction time)
and, for cameras, motion blur (an obstacle near the flight path at range R
smears by f·v·X/R² px/s). The slowest class sets the cap, and the telemetry
names the sensor and reason ("stereo camera: motion blur").

Motor speeds (PX4 `ESC_STATUS`, ArduPilot `ESC_TELEMETRY_*`) are read, not
commanded: the hover rpm says how much thrust is left for braking (heavy
payload, wind, thin air), which lowers the braking value the limit uses;
`vibration_exposure()` picks exposures that do not smear propeller
vibration. The flight controller keeps sole control of the motors.

60 m course, 8 trees, 2 layouts each:

| Conditions | Stereo camera only | Stereo + LiDAR |
| --- | --- | --- |
| Day | 11.1-12.9 s | 11.5-12.4 s (no consistent change: the planner, not the sensing range, sets the pace) |
| Night (30 ms exposure, 6 m camera range) | 23.3-23.4 s, limited by motion blur to 2.7 m/s | **11.5-12.4 s** |
| Fog (8 m camera range, LiDAR 16 m) | 12.8-13.4 s | 12.5-13.0 s |

Zero collisions. Bear in mind the simulated depth camera is ideal at night;
the "stereo only" night figures are what the speed limit allows, not what
a real camera would deliver.

### Birds and insects

Returns in space the map has seen empty several times, above the ground,
grouped and bird-sized, become tracked "flying animal" detections. The drone
then **gives way**: speed drops to 1.5 m/s while a bird's predicted path
comes within 6 m, and if a bird would pass within 2.5 m in the next 2 s it
sidesteps out of the bird's path (downward only when there is height to
spare). The safety filter still keeps it off trees during the manoeuvre.
Insects, rain and dust are removed by the LiDAR noise filter; the drone
cannot dodge insects and does not need to, it only must not brake for them.

30-tree forest, birds at 8 m/s (head-on, crossing, a flock of 5), 2 layouts each:

| | Without LiDAR (depth camera only) | With LiDAR |
| --- | --- | --- |
| Closest bird pass | 0.27, 0.40, 0.93, 1.46, 1.72, 6.3 m | 0.77, 1.45, 1.69, 3.13, 6.53, 6.95 m |
| Passes under 1 m | 3 of 6 | 1 of 6 (a flock) |
| Bird strikes | 0 | 0 |
| Flight time | 9.4-14.3 s | 10.0-17.3 s (giving way costs about 2 s) |
| Bird tracks never near a real bird | n/a | 3 of 25 |

Insect swarm (30 spurious returns per scan): with the noise filter 2 of 2
flights reached the goal (14-20 s instead of 10-12 s); without it 0 of 2
(the drone kept braking for insects and stalled).

A head-on bird closes at 10+ m/s and the simulated LiDAR sees a 40 cm bird
reliably only within about 10-15 m, so the margin is about a second; this is
the hard case. Testing this found and fixed a planner trap: after an escape
had taken the drone close to the ground, every plan started inside the
clearance and was rejected, so it hovered there; plans that do not get
closer are now allowed.
## Reliability, robustness and latency

`sim/stress.py` measures all three (`python sim/stress.py all --out stress.json`).
Times are milliseconds of CPU on the build machine (x86, one core, NumPy);
on a Jetson the map and planner run on the GPU (nvblox, CUDA), so treat
these as relative numbers and as an upper bound for the Python reference.

### Latency (p99 per call; budget = the stage's cycle time)

| Stage | Budget | Before | After |
| --- | --- | --- | --- |
| Safety filter + control (100 Hz) | 10 ms | 12.4 ms (max 37.5) | **1.4 ms** (max 2.7) |
| Planning (20 Hz) | 50 ms | 219 ms | **27 ms** |
| Perception / mapping | 50 ms | 41 ms | **33 ms** |
| Full stack: LiDAR scan (10 Hz) | 100 ms | 352 ms | **71-107 ms** |
| Full stack: perception with materials + temperature patterns | 50 ms | 80 ms | **38 ms** |
| Full stack: planning with birds tracked | 50 ms | 69 ms | **44 ms** |

What changed:

* **Distance queries** use a k-d tree over occupied voxels that is rebuilt
  only when the occupied set changes, instead of a full distance transform
  after every depth frame. Results are identical to the distance transform
  (tested to 0 m difference).
* **Local planner** rolls out and scores all ~100 candidates in batched
  array operations (one map query instead of ~100). Same decisions, 8x faster.
* **Safety filter QP** is solved exactly by an active-set step (0.1 ms),
  with an exact bounded-time face enumeration and the old iterative solver
  as fallbacks; constraints are thinned to the closest point per direction
  (15 deg x 30 deg) instead of the 64 closest points (often all on one trunk).
* **Global route** searches a window around start and goal (4x less work)
  and reuses its field while the map is unchanged.
* **Map updates** no longer de-duplicate voxel indices (duplicates are
  harmless); LiDAR carves free space along 1500 rays per scan at voxel
  steps while every return is still marked (full-stack flights were not
  slower: 12.7 s vs 13.2 s mean over 10 forests).
* **Material map** is stored in arrays and updated in one vectorised step.

### Reliability (40 random forests, 20-50 trees, first flight, no memory)

| | Previous release | Now |
| --- | --- | --- |
| Reached the goal | 39 / 40 | **40 / 40** |
| Collisions | 0 | 0 |
| Mean flight time (paired) | 12.0 s | 12.2 s (same missions: -0.3 s mean) |
| Closest pass to a tree | 1.04 m | 1.07 m |
| Compute per mission | 50 s | **9.7 s** |

Full sensor stack (materials, temperature patterns, LiDAR, all-sensor speed
limit), 10 forests: 10 / 10, no collisions.

The one failure of the previous release (40 trees, seed 0, a known gap) was
a planner deadlock: "stop" kept winning through the plan-switch hysteresis
although a way forward was feasible. Fixed two ways: standing still never
benefits from hysteresis, and a **stall watchdog** (no progress toward the
goal for 4 s) penalises standing still and accepts tighter (still
hard-clearance-safe) gaps until the drone moves again. That forest now
completes in 32 s; another 40-tree forest that the intermediate build stalled
in completes in 12 s.

### Robustness (fault injection, 5 forests each)

| Fault | Reached | Collisions | Crashes |
| --- | --- | --- | --- |
| None | 5 / 5 | 0 | 0 |
| 2 s depth blackout | 5 / 5 | 0 | 0 |
| Thermal camera lost | 5 / 5 | 0 | 0 |
| 3x depth noise | 5 / 5 | 0 | 0 |
| 30 % depth dropout | 5 / 5 | 0 | 0 |
| 3x actuator latency (150 ms) | 5 / 5 | 0 | 0 |
| Wind gusts (3 m/s² side gusts + 3x turbulence) | 5 / 5 | 0 | 0 |
| NaN / inf / absurd points from the driver | 5 / 5 | 0 | 0 |
| CPU overruns (30 % of perception, 20 % of control cycles missed) | 5 / 5 | 0 | 0 |
| Estimator freezes 0.5 s every 5 s | 5 / 5 | 0 | 0 |
| Timestamp jitter (30 ms) | 5 / 5 | 0 | 0 |
| LiDAR lost mid-flight | 5 / 5 | 0 | 0 |
| Noise + dropout; latency + gusts; NaN + overruns + jitter | 15 / 15 | 0 | 0 |
| **5x VIO drift** (GPS-denied) | 0 / 5 | 0 | 0 |

Under 5x VIO drift the reported position uncertainty reaches 0.6-0.85 m and
the integrity monitor does what it is designed to do: slow down, scan, fly
back along the breadcrumbs, then hold position. Safe, but not mission
complete; finishing would need relocalisation (GNSS, or matching live depth
to the remembered / survey map), which is the next robustness step.

Every entry point is now guarded: point clouds are cleaned (non-finite,
wrongly shaped, beyond 200 m), side data that no longer lines up is dropped,
a stage that raises is skipped and counted in `Autonomy.faults` (the safety
filter keeps running on raw depth), and a non-finite vehicle state commands
a hold.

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
| `skyvision/mapping/change_detection.py` | New and removed objects vs the remembered map | Sorter: reference background |
| `skyvision/perception/materials.py`, `skyvision/mapping/material_map.py` | Spectral material classifier (RGB+NIR+thermal, fog/night aware, cost-based), per-cell evidence, hazard clearances | Sorter: spectral fingerprint |
| `skyvision/perception/active_nir.py` | NIR lamp on/off differencing, wire detection, OAK-D flood-light toggler | Sorter: controlled lighting |
| `skyvision/perception/thermal_physics.py`, `thermal_patterns.py` | Thermal forward model (sun, shade, emissivity, sky/ground reflection); per-object temperature-pattern evidence | Temperature patterns |
| `skyvision/learning/thermal_teacher.py` | Thermal self-labelling of colour/NIR pixels, site components, promotion gate | Continual learning |
| `skyvision/mapping/survey_import.py` | LAS/LAZ survey import, georeferencing, survey map prior, wire hazards, survey-only route memory | Survey LiDAR |
| `skyvision/perception/lidar.py` | LiDAR noise filter, moving-object (bird) detection, Livox Mid-360 UDP driver | Real-time LiDAR |
| `sim/stress.py` | Reliability (Monte Carlo), robustness (fault injection) and latency bench | Verification |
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
| Core, calibration, perception (NumPy), mapping, planning, safety, supervisor, fixed-wing maths, learning utilities, logger, tools, change detection, material classifier, NIR differencing, temperature patterns, thermal teacher | **Unit-tested** (`skyvision selftest`) |
| Full loop: map → global + local planning → MPC → geofence + CBF → simulated vehicle | **SIL-tested**: 14/14 missions (12 random 45-tree forests + 2 fault cases) reached the goal, zero collisions, worst clearance 1.33 m |
| Same loop against **PX4 SITL** (EKF2, controllers, failsafes) via the MAVLink adapter | **Tested** (SIH physics): 4/4 missions incl. depth blackout and companion crash; see table above |
| PyTorch fusion network, losses, trainer, PPO | Written and statically checked; **not executed here** (PyTorch was not installable in the build sandbox). `tests/test_models.py` runs automatically once torch is installed: run it first. |
| PX4 MAVLink adapter | **Tested against PX4 SITL** (arming, offboard, fence upload, params, failsafe) |
| TensorRT runner, ROS 2 node, ArduPilot adapter, DJI PSDK adapter, Gazebo/QGC script, OAK-D flood-light toggler, Livox Mid-360 driver, motor-rpm telemetry | Written against the documented APIs; **not yet run** (needs hardware, GPU/display or the vendor SDK). The DJI adapter also needs a small native PSDK bridge. |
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
