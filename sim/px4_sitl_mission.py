"""Fly SkyVision against a REAL PX4 flight stack (SITL) over MAVLink.

PX4 provides physics, state estimation (EKF2), position/attitude control,
geofence and failsafes. SkyVision provides perception, planning and the
safety filter, commanding PX4 in OFFBOARD mode with velocity setpoints.
Obstacles are a virtual forest; a virtual forward depth sensor ray-casts it
at PX4's estimated pose (the Gazebo world can show the same trees: use
--export-sdf and load that world).

Works with any PX4 SITL that exposes the offboard MAVLink port:
  * headless SIH:  PX4_SYS_AUTOSTART=10040 PX4_SIMULATOR=sihsim build/px4_sitl_default/bin/px4
  * Gazebo docker: docker run ... px4io/px4-sitl-gazebo (QGroundControl on UDP 14550 alongside)

    python sim/px4_sitl_mission.py                      # forest mission, auto-land
    python sim/px4_sitl_mission.py --fault depth_blackout
    python sim/px4_sitl_mission.py --fault companion_loss   # PX4 failsafe must take over
    python sim/px4_sitl_mission.py --export-sdf forest.sdf --trees 30 --seed 2   # world file only
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skyvision.core.config import load_config  # noqa: E402
from skyvision.core.types import HealthReport, VelocityCommand  # noqa: E402
from skyvision.planning.route_memory import RouteMemory  # noqa: E402
from skyvision.runtime.pipeline import Autonomy  # noqa: E402
from skyvision.safety.geofence import Geofence, Zone  # noqa: E402
from skyvision.vehicle.sim import VirtualDepthSensor, World  # noqa: E402

FENCE = np.array([[-20, -25], [80, -25], [80, 25], [-20, 25]], float)


def make_world(trees: int, seed: int, goal_x: float, start: np.ndarray, goal: np.ndarray) -> World:
    return World.random_forest(trees, (4.0, goal_x - 3, -10.0, 10.0), seed=seed,
                               keep_clear=[start, goal], clear_r=2.5)


def export_sdf(world: World, path: str) -> None:
    """Gazebo (gz sim) world with the same trees, for visual runs."""
    models = []
    for i, c in enumerate(world.cylinders):
        models.append(f"""
    <model name="tree_{i}"><static>true</static><pose>{c.x:.3f} {c.y:.3f} {c.height / 2:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><cylinder><radius>{c.radius:.3f}</radius><length>{c.height:.3f}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{c.radius:.3f}</radius><length>{c.height:.3f}</length></cylinder></geometry>
          <material><ambient>0.35 0.25 0.1 1</ambient><diffuse>0.35 0.25 0.1 1</diffuse></material></visual>
      </link></model>""")
    sdf = f"""<?xml version="1.0"?>
<!-- SkyVision virtual forest: {len(world.cylinders)} trees. Origin = PX4 spawn/home, x=East, y=North. -->
<sdf version="1.9"><world name="skyvision_forest">
  <physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
  <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
  <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
  <spherical_coordinates><surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation>
    <latitude_deg>47.397971</latitude_deg><longitude_deg>8.546164</longitude_deg><elevation>0</elevation></spherical_coordinates>
  <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 10 0 0 0</pose>
    <diffuse>0.8 0.8 0.8 1</diffuse><direction>-0.5 0.1 -0.9</direction></light>
  <model name="ground_plane"><static>true</static><link name="link">
    <collision name="c"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry></collision>
    <visual name="v"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
      <material><ambient>0.3 0.45 0.25 1</ambient><diffuse>0.3 0.45 0.25 1</diffuse></material></visual></link></model>{''.join(models)}
</world></sdf>
"""
    Path(path).write_text(sdf)


class Recorder:
    def __init__(self):
        self.rows: list[dict] = []
        self.lock = threading.Lock()

    def add(self, **kw):
        with self.lock:
            self.rows.append(kw)

    def save_csv(self, path: Path):
        if not self.rows:
            return
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)


def plot(world: World, rec: Recorder, start, goal, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = rec.rows
    if not rows:
        return
    t = np.array([r["t"] for r in rows])
    x = np.array([r["x"] for r in rows]); y = np.array([r["y"] for r in rows])
    spd = np.array([r["speed"] for r in rows]); cap = np.array([r["cap"] for r in rows])
    lvl = [r["level"] for r in rows]; cbf = np.array([r["cbf"] for r in rows])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [1.3, 1]})
    for c in world.cylinders:
        a1.add_patch(plt.Circle((c.x, c.y), c.radius, color="#6b4f2a"))
        a1.add_patch(plt.Circle((c.x, c.y), c.radius + 0.4 + 0.6, color="#6b4f2a", alpha=0.08))
    sc = a1.scatter(x, y, c=spd, s=4, cmap="viridis")
    fig.colorbar(sc, ax=a1, label="ground speed (m/s)")
    a1.plot(*start[:2], "go", ms=9, label="start / takeoff")
    a1.plot(*goal[:2], "r*", ms=14, label="goal")
    if cbf.any():
        a1.scatter(x[cbf > 0], y[cbf > 0], s=10, facecolors="none", edgecolors="#d62728", lw=0.6,
                   label="CBF filter modified command")
    a1.set_aspect("equal"); a1.set_xlim(-3, goal[0] + 4); a1.set_ylim(-12, 12)
    a1.set_xlabel("East (m)"); a1.set_ylabel("North (m)"); a1.legend(loc="upper left", fontsize=8)
    a1.set_title(title)
    a2.plot(t, spd, label="ground speed", color="#1f77b4")
    a2.plot(t, cap, label="governor / supervisor speed cap", color="#ff7f0e", ls="--")
    bad = np.array([l != "NOMINAL" for l in lvl])
    if bad.any():
        a2.fill_between(t, 0, max(spd.max(), 1) * 1.1, where=bad, color="#d62728", alpha=0.12,
                        step="mid", label="integrity below NOMINAL")
    a2.set_xlabel("time (s)"); a2.set_ylabel("m/s"); a2.legend(fontsize=8); a2.set_ylim(0, None)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def run(args) -> dict:
    from skyvision.vehicle.mavlink_adapters import PX4Vehicle

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    cfg.map.size_xy, cfg.map.size_z, cfg.map.resolution = 90.0, 10.0, 0.25
    cfg.governor.latency = args.latency          # account for the slower Python loop
    cfg.governor.absolute_max_speed = args.max_speed

    veh = PX4Vehicle(args.url)
    print(f"[mission] connecting to PX4 on {args.url} ..."); veh.connect()
    t0 = time.monotonic()
    while (time.monotonic() - veh.local_pos_stamp > 0.5 or veh.home_lat_lon_alt is None):
        if time.monotonic() - t0 > 30:
            raise TimeoutError("no local position / home from PX4")
        time.sleep(0.2)
    print(f"[mission] PX4 ready; home={veh.home_lat_lon_alt}")
    p0 = veh.state().position.copy()
    if args.anchor == "origin":
        # forest fixed at PX4's local origin (= Gazebo spawn point, where the
        # exported world puts the trees); fly out, then back on the next run
        o = np.zeros(3)
        outbound = p0[0] < args.goal_x / 2
        start = np.array([p0[0], p0[1], args.alt])
        goal = np.array([args.goal_x if outbound else 0.0, 0.0, args.alt])
    else:
        # mission frame = take-off point (PX4's local origin need not be where we are now)
        o = np.array([p0[0], p0[1], 0.0])
        start = o + np.array([0.0, 0.0, args.alt]); goal = o + np.array([args.goal_x, 0.0, args.alt])
    world = make_world(args.trees, args.seed, args.goal_x, np.array([0, 0, args.alt]),
                       np.array([args.goal_x, 0, args.alt]))
    for c in world.cylinders:
        c.x += o[0]; c.y += o[1]
    sensor = VirtualDepthSensor(world, seed=args.seed)
    fence_poly = FENCE + o[:2]
    # FC-level protection, independent of SkyVision
    veh.set_param("COM_OF_LOSS_T", 0.5, is_int=False)   # offboard loss timeout
    veh.set_param("GF_ACTION", 1)                        # fence breach -> warning (SkyVision enforces it first)
    # PX4's own return-to-home must clear the tallest obstacle AND stay under
    # the fence ceiling, otherwise its failsafe path breaches its own fence
    veh.set_param("RTL_RETURN_ALT", float(args.rtl_alt), is_int=False)
    veh.upload_geofence(fence_poly, z_max=args.fence_ceiling)
    print("[mission] params set, geofence uploaded to PX4")

    fence = Geofence([Zone("site", fence_poly, 0.0, 9.0, keep_in=True)])
    auto = Autonomy(cfg, veh, geofence=fence, map_center=o + np.array([args.goal_x / 2, 0, 0]))
    auto.map.mark_known_free(np.array([p0[0] - 2, p0[1] - 2, 0.3]), np.array([p0[0] + 2, p0[1] + 2, args.alt + 1.5]))
    rec = Recorder()
    phase = {"name": "takeoff"}
    stop_ctrl = threading.Event()
    suspend_ctrl = threading.Event()
    min_clear = [np.inf]

    def control_loop():
        period = 1.0 / args.control_hz
        nxt = time.monotonic()
        while not stop_ctrl.is_set():
            nxt += period
            now = time.monotonic() - t_start
            st = veh.state()
            if suspend_ctrl.is_set():          # simulated companion crash: no setpoints at all
                pass
            elif phase["name"] == "takeoff":
                vz = np.clip(1.5 * (args.alt - st.position[2]), -0.5, 1.5)
                veh.send_velocity(VelocityCommand(now, np.array([0.0, 0.0, vz])))
                veh.heartbeat()
            elif phase["name"] == "auto":
                auto.control_step(now)
            elif phase["name"] == "hover":
                veh.hold(); veh.heartbeat()
            if phase["name"] in ("auto", "hover"):
                clr = sensor.clearance(st.position)
                min_clear[0] = min(min_clear[0], clr)
                tel = auto.telemetry
                rec.add(t=round(now, 3), x=st.position[0], y=st.position[1], z=st.position[2],
                        speed=float(np.linalg.norm(st.velocity[:2])), cap=tel.speed_cap,
                        level=tel.level.name, cbf=int(tel.cbf_active), plan=tel.plan_label,
                        clearance=clr, px4_mode=veh.custom_mode)
            time.sleep(max(0.0, nxt - time.monotonic()))

    print("[mission] arming"); veh.prepare_for_arming(); veh.arm()
    veh.enter_offboard(prestream_s=1.0)
    print("[mission] OFFBOARD; taking off")
    t_start = time.monotonic()
    ctrl = threading.Thread(target=control_loop, daemon=True, name="control"); ctrl.start()
    while veh.state().position[2] < args.alt - 0.25:
        if time.monotonic() - t_start > 20:
            raise TimeoutError("takeoff timeout")
        time.sleep(0.05)
    phase["name"] = "auto"
    auto.set_goal(goal)
    anchor = {"frame": "px4-local", "trees": len(world.cylinders), "seed": args.seed, "anchor": args.anchor}
    mem_file, mem = None, None
    if args.memory_dir:
        mdir = Path(args.memory_dir); mdir.mkdir(parents=True, exist_ok=True)
        here = veh.state().position
        for f in sorted(mdir.glob("route_*.npz")):
            cand = RouteMemory.load(f)
            if cand.anchor == anchor and cand.matches(here, goal, tol=4.0):
                mem_file, mem = f, cand
                break
        if mem is not None:
            try:
                ref = auto.use_memory(mem)
                print(f"[mission] route memory {mem_file.name}: {len(mem.run_times)} earlier run(s), best "
                      f"{mem.best_time:.1f} s; optimised route {ref.length:.1f} m (flown {ref.raw_length:.1f} m)")
            except ValueError as e:      # e.g. map grid not aligned (use --anchor origin)
                print(f"[mission] route memory not usable here: {e}")
                mem = None
        if mem_file is None:
            mem_file = mdir / (f"route_{here[0]:.0f}_{here[1]:.0f}_to_{goal[0]:.0f}_{goal[1]:.0f}.npz"
                               .replace("-", "m"))
    print(f"[mission] autonomy engaged: goal {goal.tolist()} through {len(world.cylinders)} virtual trees"
          + (" (flying the remembered route)" if mem is not None else ""))

    result = {"reached": False, "collided": False, "fault": args.fault}
    period = 1.0 / args.perception_hz
    failsafe_seen = None
    t_auto = time.monotonic()
    while time.monotonic() - t_auto < args.max_time:
        loop_t = time.monotonic()
        now = loop_t - t_start
        st = veh.state()
        rel = now - (t_auto - t_start)
        blackout = args.fault == "depth_blackout" and 4.0 <= rel < 6.0
        if blackout:
            pts, free = np.zeros((0, 3)), np.zeros((0, 3))
        else:
            pts, free = sensor.scan(st.position, st.yaw, n_h=64, n_v=20, max_range=20.0)
        valid = 0.0 if blackout else (len(pts) + len(free)) / (64 * 20)
        health = HealthReport(stamp=now, depth_valid_fraction=valid)
        auto.perception_update(now, st.position, pts, [], health, free_endpoints=free)
        auto.plan_step(now)
        if args.fault == "companion_loss" and rel >= 4.0 and not suspend_ctrl.is_set():
            print("[mission] FAULT: companion stops sending setpoints (simulated crash)")
            suspend_ctrl.set()
            t_fault = time.monotonic()
        if suspend_ctrl.is_set():
            if not veh.in_mode("OFFBOARD") and failsafe_seen is None:
                failsafe_seen = time.monotonic() - t_fault
                print(f"[mission] PX4 left OFFBOARD after {failsafe_seen:.2f} s "
                      f"(custom_mode=0x{veh.custom_mode:08x}); recent: {[s[1] for s in list(veh.statustext)[-3:]]}")
            if time.monotonic() - t_fault > 6.0:
                break
        if min_clear[0] < 0.25:
            result["collided"] = True
            print("[mission] COLLISION with virtual obstacle"); break
        if np.linalg.norm(st.position[:2] - goal[:2]) < 1.5:
            result["reached"] = True
            print(f"[mission] goal reached at t={now:.1f} s"); break
        time.sleep(max(0.0, period - (time.monotonic() - loop_t)))
    t_mission = time.monotonic() - t_auto

    if not suspend_ctrl.is_set():
        phase["name"] = "hover"; time.sleep(1.0)
    stop_ctrl.set(); ctrl.join(timeout=1.0)
    print("[mission] landing (AUTO.LAND)")
    try:
        veh.land()
    except Exception as e:  # already in a failsafe mode that owns the vehicle
        print(f"[mission] land command: {e}")
    t_land = time.monotonic()
    while veh.armed and time.monotonic() - t_land < 60:
        # keep checking obstacle clearance while PX4 flies (failsafe RTL / landing)
        min_clear[0] = min(min_clear[0], sensor.clearance(veh.state().position))
        time.sleep(0.05)
    landed = not veh.armed

    rows = rec.rows
    speeds = [r["speed"] for r in rows if r["level"] is not None]
    result.update({
        "mission_time_s": round(t_mission, 2),
        "min_clearance_m": round(float(min_clear[0]), 3),
        "mean_speed_mps": round(float(np.mean(speeds)), 2) if speeds else 0.0,
        "max_speed_mps": round(float(np.max(speeds)), 2) if speeds else 0.0,
        "cbf_active_fraction": round(float(np.mean([r["cbf"] for r in rows])), 3) if rows else 0.0,
        "integrity_transitions": [(round(t, 2), a.name, b.name, r) for t, a, b, r in auto.supervisor.transitions],
        "px4_failsafe_after_s": None if failsafe_seen is None else round(failsafe_seen, 2),
        "landed_and_disarmed": landed,
        "px4_statustext_tail": [s[1] for s in list(veh.statustext)[-6:]],
        "trees": len(world.cylinders), "seed": args.seed,
    })
    mf = auto.memory_follower
    result["used_memory"] = mem is not None if args.memory_dir else False
    if mf is not None:
        tot = mf.engaged_cycles + mf.blocked_cycles
        result["memory_route_share"] = round(mf.engaged_cycles / max(tot, 1), 2)
        result["route_blocked_events"] = mf.blocked_events
    if args.memory_dir and result["reached"] and not result["collided"] and not args.fault:
        auto.remember(t_mission, anchor).save(mem_file)
        result["memory_saved"] = str(mem_file)
        print(f"[mission] route memory saved: {mem_file}")
    tag = f"px4_{args.fault or 'nominal'}_s{args.seed}" + ("_memory" if result["used_memory"] else "")
    rec.save_csv(out / f"{tag}.csv")
    for c in world.cylinders:          # back to the mission frame for the plot
        c.x -= o[0]; c.y -= o[1]
    for r in rec.rows:
        r["x"] -= o[0]; r["y"] -= o[1]
    plot(world, rec, start - o, goal - o, out / f"{tag}.png",
         f"PX4 SITL + SkyVision: {'fault=' + args.fault if args.fault else 'nominal'} "
         f"({len(world.cylinders)} virtual trees)")
    (out / f"{tag}.json").write_text(json.dumps(result, indent=2))
    veh.close()
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="udpin:0.0.0.0:14540", help="PX4 offboard MAVLink endpoint")
    p.add_argument("--trees", type=int, default=30)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--goal-x", type=float, default=35.0)
    p.add_argument("--alt", type=float, default=2.5)
    p.add_argument("--max-speed", type=float, default=4.0)
    p.add_argument("--latency", type=float, default=0.3)
    p.add_argument("--control-hz", type=float, default=50.0)
    p.add_argument("--perception-hz", type=float, default=8.0)
    p.add_argument("--max-time", type=float, default=90.0)
    p.add_argument("--memory-dir", help="learn routes here; later flights between the same points reuse them")
    p.add_argument("--anchor", choices=["start", "origin"], default="start",
                   help="'origin' keeps the forest at PX4's local origin (use with the Gazebo world file)")
    p.add_argument("--rtl-alt", type=float, default=20.0, help="PX4 RTL_RETURN_ALT (above tallest tree)")
    p.add_argument("--fence-ceiling", type=float, default=30.0)
    p.add_argument("--fault", choices=["depth_blackout", "companion_loss"])
    p.add_argument("--config")
    p.add_argument("--out", default="sitl_results")
    p.add_argument("--export-sdf", help="write a Gazebo world with the same trees and exit")
    a = p.parse_args(argv)
    if a.export_sdf:
        s = np.array([0.0, 0, a.alt]); g = np.array([a.goal_x, 0, a.alt])
        export_sdf(make_world(a.trees, a.seed, a.goal_x, s, g), a.export_sdf)
        print(f"wrote {a.export_sdf}"); return
    print(json.dumps(run(a), indent=2))


if __name__ == "__main__":
    main()
