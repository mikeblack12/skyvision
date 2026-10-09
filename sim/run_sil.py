"""Software-in-the-loop mission: fly through a random forest to a goal.

    python sim/run_sil.py --trees 40 --seed 3
    python sim/run_sil.py --fault depth_blackout   # inject a 2 s depth loss mid-flight
    python sim/run_sil.py --fault thermal_loss      # lose one modality
    python sim/run_sil.py --repeat 3               # teach and repeat: run 2+ reuse the learned route
    python sim/run_sil.py --repeat 3 --block-route # ...and a new tree appears on the learned route
    python sim/run_sil.py --memory route.npz       # load memory if present, save it after success
    python sim/run_sil.py --hazards --materials --conditions night   # people/poles + spectral classifier
    python sim/run_sil.py --hazards --patterns --conditions day      # ...plus temperature patterns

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
from skyvision.planning.route_memory import RouteMemory  # noqa: E402
from skyvision.safety.geofence import Geofence, Zone  # noqa: E402
from skyvision.vehicle.sim import Cylinder, SimVehicle, SpectralCamera, World  # noqa: E402
from skyvision.perception.thermal_patterns import ThermalContext  # noqa: E402
from skyvision.perception.materials import NAMES as MAT_NAMES, EXTRA, Conditions, correct, default_classifier  # noqa: E402


def run(trees: int = 40, seed: int = 0, fault: str | None = None, max_time: float = 60.0,
        goal_x: float = 35.0, config: str | None = None, verbose: bool = False,
        memory: RouteMemory | None = None, extra_obstacles: list | None = None,
        early_change_reaction: bool = True, materials: bool = False, conditions: str = "day",
        hazard_objects: list | None = None, thermal_patterns: bool = False) -> dict:
    cfg = load_config(config)
    cfg.map.size_xy = 90.0
    cfg.map.size_z = 8.0
    cfg.map.resolution = 0.25
    start = np.array([0.0, 0.0, 2.0])
    goal = np.array([goal_x, 0.0, 2.0])
    world = World.random_forest(trees, (4.0, goal_x - 3, -10.0, 10.0), seed=seed,
                                keep_clear=[start, goal] + [np.array([c.x, c.y]) for c in (hazard_objects or [])],
                                clear_r=2.5)
    world.cylinders += list(extra_obstacles or [])
    world.cylinders += list(hazard_objects or [])
    veh = SimVehicle(world, start, seed=seed)
    cam = None
    fence = Geofence([Zone("site", np.array([[-20, -25], [80, -25], [80, 25], [-20, 25]], float),
                           0.0, 7.5, keep_in=True)])
    # long courses: centre the map on the course (the default map spans +-45 m around the start)
    auto = Autonomy(cfg, veh, geofence=fence,
                    map_center=np.array([goal_x / 2, 0.0, 0.0]) if goal_x > 40 else None)
    auto.map.mark_known_free(start - np.array([2, 2, 1.5]), start + np.array([2, 2, 1.5]))
    auto.set_goal(goal)
    auto.early_change_reaction = early_change_reaction
    ref = auto.use_memory(memory) if memory is not None else None
    cond = Conditions.preset(conditions)
    if materials:
        auto.enable_materials(_classifier(), ground_z=world.ground_z,
                              thermal_context=ThermalContext.from_conditions(cond) if thermal_patterns else None)
        cam = SpectralCamera(world, cond, seed=seed)
    hz_min: dict[str, float] = {}
    mat_scores = {"hazard_pts": 0, "hazard_ok": 0, "other_pts": 0, "other_extra": 0}
    min_new = float("inf")
    min_tree = float("inf")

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
            post = None
            th_obs = None
            if cam is not None and len(pts):
                ids, rng_m = veh.last_hit_ids, veh.last_hit_ranges
                x, sg, ok = correct(cam.observe(ids, rng_m, veh.last_origin, veh.last_hit_dirs), rng_m, cond)
                if thermal_patterns:      # temperature enters through the object-level patterns instead
                    ok_nt = ok.copy()
                    ok_nt[:, 3] = False
                    post = auto.materials.classifier.posterior(x, sg, ok_nt, cond.time_of_day)
                    th_obs = np.c_[np.where(ok[:, 3], x[:, 3], np.nan), sg[:, 3]]
                else:
                    post = auto.materials.classifier.posterior(x, sg, ok, cond.time_of_day)
            auto.perception_update(t, st.position, pts, [], health, free_endpoints=free, material_posterior=post,
                                   thermal_obs=th_obs if (cam is not None and thermal_patterns and len(pts)) else None,
                                   normals=cam.last_normals_est if (cam is not None and thermal_patterns) else None)
            if cam is not None and len(pts) and auto.raw_extra is not None:
                tm = cam.truth(veh.last_hit_ids)
                true_extra = EXTRA[tm]
                above = pts[:, 2] >= world.ground_z + 0.3      # the ground band never gets extra (by design)
                hz = (true_extra > 0) & above
                for mi in np.unique(tm[hz]):
                    sel = hz & (tm == mi)
                    rec = mat_scores.setdefault(MAT_NAMES[mi], [0, 0])
                    rec[0] += int(sel.sum())
                    rec[1] += int((auto.raw_extra[sel] >= true_extra[sel] - 1e-9).sum())
                mat_scores["hazard_pts"] += int(hz.sum())
                mat_scores["hazard_ok"] += int((auto.raw_extra[hz] >= true_extra[hz] - 1e-9).sum())
                oth = (true_extra == 0) & above
                mat_scores["other_pts"] += int(oth.sum())
                mat_scores["other_extra"] += int((auto.raw_extra[oth] > 0).sum())
        if k % 5 == 0:   # 20 Hz planning
            auto.plan_step(t)
        auto.control_step(t)
        cbf_count += int(auto.cbf.last_active)
        veh.step(dt)
        speeds.append(np.linalg.norm(veh.v))
        min_tree = min(min_tree, world.obstacle_distance(veh.p))
        for c in (extra_obstacles or []):
            min_new = min(min_new, float(np.hypot(veh.p[0] - c.x, veh.p[1] - c.y) - c.radius))
        for c in (hazard_objects or []):
            dd = float(np.hypot(veh.p[0] - c.x, veh.p[1] - c.y) - c.radius) if veh.p[2] <= c.height else \
                float(np.hypot(max(np.hypot(veh.p[0] - c.x, veh.p[1] - c.y) - c.radius, 0), veh.p[2] - c.height))
            hz_min[c.material] = min(hz_min.get(c.material, np.inf), dd)
        t += dt
        if verbose and k % 100 == 0:
            print(f"t={t:5.1f} p={np.round(veh.true_position(), 1)} v={np.linalg.norm(veh.v):4.1f} "
                  f"cap={auto.telemetry.speed_cap:4.1f} lvl={auto.telemetry.level.name} "
                  f"plan={auto.telemetry.plan_label}")
        if veh.collided or np.linalg.norm(veh.true_position() - goal) < 1.5:
            break
    reached = bool(np.linalg.norm(veh.true_position() - goal) < 1.5)
    mf = auto.memory_follower
    out = {
        "reached": reached,
        "collided": veh.collided,
        "time_s": round(t, 2),
        "min_clearance_m": round(float(veh.min_clearance), 3),
        "mean_speed_mps": round(float(np.mean(speeds)), 2),
        "max_speed_mps": round(float(np.max(speeds)), 2),
        "cbf_active_cycles": cbf_count,
        "transitions": [(round(tt, 2), a.name, b.name, r) for tt, a, b, r in auto.supervisor.transitions],
        "min_tree_clearance_m": round(min_tree, 3),
        "trees": trees,
        "seed": seed,
        "fault": fault,
        "used_memory": memory is not None,
    }
    if hazard_objects:
        out["min_clearance_by_material_m"] = {k: round(v, 2) for k, v in hz_min.items()}
    if materials:
        out["conditions"] = conditions
        out["hazard_points_protected"] = round(mat_scores["hazard_ok"] / max(mat_scores["hazard_pts"], 1), 3)
        out["other_points_given_extra"] = round(mat_scores["other_extra"] / max(mat_scores["other_pts"], 1), 3)
        out["protected_by_material"] = {k: round(v[1] / max(v[0], 1), 3) for k, v in mat_scores.items()
                                        if isinstance(v, list)}
        out["material_cells"] = auto.materials.label_counts()
    if ref is not None:
        tot = mf.engaged_cycles + mf.blocked_cycles
        out.update({"route_length_m": round(ref.length, 1), "remembered_path_length_m": round(ref.raw_length, 1),
                    "route_clearance_m": round(ref.clearance, 2),
                    "memory_route_share": round(mf.engaged_cycles / max(tot, 1), 2),
                    "route_blocked_events": mf.blocked_events,
                    "change_reactions": auto.change_reactions,
                    "changes": [c.as_dict() for c in auto.changes.changes] if auto.changes else [],
                    "appeared_changes": len(auto.changes.appeared()) if auto.changes else 0})
        if extra_obstacles:
            out["min_clearance_to_new_obstacle_m"] = round(min_new, 3)
            app = [c for c in auto.changes.appeared()] if auto.changes else []
            truth = extra_obstacles[0]
            if app:
                best = min(app, key=lambda c: np.hypot(c.centroid[0] - truth.x, c.centroid[1] - truth.y))
                out["new_obstacle_detected"] = bool(np.hypot(best.centroid[0] - truth.x, best.centroid[1] - truth.y) < 1.5)
                out["new_obstacle_position_error_m"] = round(float(np.hypot(best.centroid[0] - truth.x,
                                                                            best.centroid[1] - truth.y)), 2)
                out["new_obstacle_first_seen_s"] = round(best.first_seen, 2)
                out["false_changes"] = len(app) - 1
            else:
                out["new_obstacle_detected"] = False
    if reached and not veh.collided:
        out["_memory"] = auto.remember(t, anchor={"frame": "sil", "trees": trees, "seed": seed, "goal_x": goal_x})
    return out


_CLASSIFIER = None


def _classifier():
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = default_classifier()
    return _CLASSIFIER


def hazard_scene(goal_x: float = 35.0, seed: int = 0, lateral: float = 2.2, concrete: bool = False) -> list:
    """People and metal poles standing next to the direct line to the goal
    (alternating sides), the situations where material-aware clearance matters."""
    rng = np.random.default_rng(seed + 31)
    objs = []
    for k, x in enumerate(np.linspace(8.0, goal_x - 6.0, 4)):
        side = 1 if k % 2 == 0 else -1
        y = side * (lateral + rng.uniform(-0.3, 0.3))
        if k % 2 == 0:
            objs.append(Cylinder(float(x), float(y), 0.3, 1.8, material="warm_body"))
        else:
            objs.append(Cylinder(float(x), float(y), 0.08, 8.0, material="metal"))
    if concrete:      # harmless pillars on the opposite side: a detour around them is wasted time
        for k, x in enumerate(np.linspace(11.5, goal_x - 9.5, 3)):
            side = -1 if k % 2 == 0 else 1
            objs.append(Cylinder(float(x), float(side * (lateral + rng.uniform(-0.3, 0.3))), 0.35, 2.5,
                                 material="concrete"))
    return objs


def obstacle_on_route(mem: RouteMemory, cfg_path: str | None = None, frac: float = 0.5) -> Cylinder:
    """A new tree placed exactly on the remembered route (changed-world test)."""
    p = mem.path[int(len(mem.path) * frac)]
    return Cylinder(float(p[0]), float(p[1]), 0.4, 10.0)


def repeat(n: int, trees: int, seed: int, block_route: bool = False, memory: RouteMemory | None = None,
           max_time: float = 60.0, config: str | None = None, verbose: bool = False,
           goal_x: float = 35.0) -> list[dict]:
    runs = []
    extra: list = []
    for k in range(n):
        if block_route and memory is not None and not extra:
            extra = [obstacle_on_route(memory)]
        r = run(trees, seed, max_time=max_time, goal_x=goal_x, config=config, verbose=verbose, memory=memory,
                extra_obstacles=extra)
        r["run"] = k + 1
        r["new_obstacle_on_route"] = bool(extra)
        new_mem = r.pop("_memory", None)
        if new_mem is not None:
            memory = new_mem
        runs.append(r)
    runs[-1]["_memory"] = memory
    return runs


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trees", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fault", choices=["depth_blackout", "thermal_loss"])
    p.add_argument("--config")
    p.add_argument("--max-time", type=float, default=60.0)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--repeat", type=int, default=1, help="fly the same mission N times, reusing the learned route")
    p.add_argument("--block-route", action="store_true", help="place a new tree on the learned route for repeat runs")
    p.add_argument("--memory", help="route memory file: loaded if present, saved after a successful run")
    p.add_argument("--materials", action="store_true",
                   help="spectral material classifier on (extra clearance for people and metal)")
    p.add_argument("--patterns", action="store_true",
                   help="with --materials: learn from temperature patterns (sun vs shade, viewing angle)")
    p.add_argument("--conditions", choices=["day", "overcast", "dusk", "night", "fog"], default="day",
                   help="lighting / weather for the simulated RGB+NIR+thermal cameras")
    p.add_argument("--hazards", action="store_true", help="add people and metal poles next to the direct line")
    a = p.parse_args(argv)
    mem = None
    if a.memory and Path(a.memory).exists():
        mem = RouteMemory.load(a.memory)
        want = {"frame": "sil", "trees": a.trees, "seed": a.seed}
        if any(mem.anchor.get(k) != v for k, v in want.items()):
            print(f"note: {a.memory} was learned in a different world {mem.anchor}; ignoring it", file=sys.stderr)
            mem = None
    if a.repeat > 1 or a.block_route:
        runs = repeat(max(a.repeat, 2 if a.block_route else 1), a.trees, a.seed, a.block_route, mem,
                      a.max_time, a.config, a.verbose)
        final = runs[-1].pop("_memory", None)
        for r in runs:
            print(json.dumps({k: r.get(k) for k in ("run", "used_memory", "reached", "collided", "time_s",
                                                      "mean_speed_mps", "max_speed_mps", "min_tree_clearance_m",
                                                      "route_length_m", "remembered_path_length_m",
                                                      "memory_route_share", "route_blocked_events",
                                                      "new_obstacle_on_route") if k in r}))
    else:
        r = run(a.trees, a.seed, a.fault, a.max_time, config=a.config, verbose=a.verbose, memory=mem,
                materials=a.materials or a.patterns, conditions=a.conditions, thermal_patterns=a.patterns,
                hazard_objects=hazard_scene(seed=a.seed) if a.hazards else None)
        final = r.pop("_memory", None)
        print(json.dumps(r, indent=2))
    if a.memory and final is not None:
        final.save(a.memory)
        print(f"route memory saved to {a.memory} (runs: {final.run_times}, best {final.best_time:.1f} s)",
              file=sys.stderr)


if __name__ == "__main__":
    main()
