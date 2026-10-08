"""Software-in-the-loop mission: fly through a random forest to a goal.

    python sim/run_sil.py --trees 40 --seed 3
    python sim/run_sil.py --fault depth_blackout   # inject a 2 s depth loss mid-flight
    python sim/run_sil.py --fault thermal_loss      # lose one modality

Prints a JSON summary: reached, time, collisions, minimum clearance, mean
speed, CBF interventions, integrity transitions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skyvision.core.config import load_config  # noqa: E402
from skyvision.core.types import HealthReport  # noqa: E402
from skyvision.runtime.pipeline import Autonomy  # noqa: E402
from skyvision.safety.geofence import Geofence, Zone  # noqa: E402
from skyvision.vehicle.sim import SimVehicle, World  # noqa: E402


def run(trees: int = 40, seed: int = 0, fault: str | None = None, max_time: float = 60.0,
        goal_x: float = 35.0, config: str | None = None, verbose: bool = False) -> dict:
    cfg = load_config(config)
    cfg.map.size_xy = 90.0
    cfg.map.size_z = 8.0
    cfg.map.resolution = 0.25
    start = np.array([0.0, 0.0, 2.0])
    goal = np.array([goal_x, 0.0, 2.0])
    world = World.random_forest(trees, (4.0, goal_x - 3, -10.0, 10.0), seed=seed,
                                keep_clear=[start, goal], clear_r=2.5)
    veh = SimVehicle(world, start, seed=seed)
    fence = Geofence([Zone("site", np.array([[-20, -25], [80, -25], [80, 25], [-20, 25]], float),
                           0.0, 7.5, keep_in=True)])
    auto = Autonomy(cfg, veh, geofence=fence)
    auto.map.mark_known_free(start - np.array([2, 2, 1.5]), start + np.array([2, 2, 1.5]))
    auto.set_goal(goal)

    dt = 0.01
    t = 0.0
    cbf_count = 0
    speeds = []
    n_rays = 64 * 20
    while t < max_time:
        k = int(round(t / dt))
        if k % 6 == 0:   # ~16 Hz perception
            blackout = fault == "depth_blackout" and 6.0 <= t < 8.0
            if blackout:
                pts, free = np.zeros((0, 3)), np.zeros((0, 3))
            else:
                pts, free = veh.depth_scan(n_h=64, n_v=20, max_range=20.0)
            st = veh.state()
            # valid = rays that produced a measurement: a hit or a cleared no-return
            valid_frac = 0.0 if blackout else (len(pts) + len(free)) / n_rays
            health = HealthReport(stamp=t, vio=max(0.0, 1.0 - st.position_sigma() / 1.0),
                                  depth_valid_fraction=valid_frac,
                                  thermal_ok=not (fault == "thermal_loss" and t > 5.0))
            auto.perception_update(t, st.position, pts, [], health, free_endpoints=free)
        if k % 5 == 0:   # 20 Hz planning
            auto.plan_step(t)
        auto.control_step(t)
        cbf_count += int(auto.cbf.last_active)
        veh.step(dt)
        speeds.append(np.linalg.norm(veh.v))
        t += dt
        if verbose and k % 100 == 0:
            print(f"t={t:5.1f} p={np.round(veh.true_position(), 1)} v={np.linalg.norm(veh.v):4.1f} "
                  f"cap={auto.telemetry.speed_cap:4.1f} lvl={auto.telemetry.level.name} "
                  f"plan={auto.telemetry.plan_label}")
        if veh.collided or np.linalg.norm(veh.true_position() - goal) < 1.5:
            break
    reached = bool(np.linalg.norm(veh.true_position() - goal) < 1.5)
    return {
        "reached": reached,
        "collided": veh.collided,
        "time_s": round(t, 2),
        "min_clearance_m": round(float(veh.min_clearance), 3),
        "mean_speed_mps": round(float(np.mean(speeds)), 2),
        "max_speed_mps": round(float(np.max(speeds)), 2),
        "cbf_active_cycles": cbf_count,
        "transitions": [(round(tt, 2), a.name, b.name, r) for tt, a, b, r in auto.supervisor.transitions],
        "trees": trees,
        "seed": seed,
        "fault": fault,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trees", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fault", choices=["depth_blackout", "thermal_loss"])
    p.add_argument("--config")
    p.add_argument("--max-time", type=float, default=60.0)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    print(json.dumps(run(a.trees, a.seed, a.fault, a.max_time, config=a.config, verbose=a.verbose), indent=2))


if __name__ == "__main__":
    main()
