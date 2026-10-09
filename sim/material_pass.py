"""Material recognition fly-by: single-temperature vs temperature-pattern.

The drone flies a straight 65 m corridor at 2 m height and 3 m/s past test
objects on both sides (people, concrete pillars, metal poles, tree trunks,
bushes), with taller trees beyond the corridor casting real shadows. Two
perception stacks see exactly the same frames:

  snapshot  : spectral classifier using each pixel's temperature as is
  patterns  : spectral classifier without temperature + object-level
              temperature patterns (sun vs shade, viewing angle)

    python sim/material_pass.py --conditions day,overcast,dusk,night,fog --seeds 0,1,2,3,4

Per object at the end: a hazard (person, metal) is PROTECTED when most of its
map cells carry its full extra clearance; anything else is OVER-PROTECTED
when any of its cells carries extra clearance (that causes a detour).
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
from skyvision.perception import materials as M  # noqa: E402
from skyvision.perception.thermal_patterns import ThermalContext  # noqa: E402
from skyvision.runtime.pipeline import Autonomy  # noqa: E402
from skyvision.vehicle.sim import Cylinder, SimVehicle, SpectralCamera, World  # noqa: E402

SPECS = {"warm_body": (0.30, 1.8), "concrete": (0.35, 2.5), "metal": (0.08, 6.0), "wood": (0.25, 8.0),
         "foliage": (0.60, 1.5)}


def build_world(seed: int, per_class: int = 3, length: float = 65.0) -> tuple[World, list[Cylinder]]:
    rng = np.random.default_rng(seed)
    names = [n for n in SPECS for _ in range(per_class)]
    rng.shuffle(names)
    xs = np.linspace(8.0, length - 6.0, len(names))
    tests = []
    for k, (x, n) in enumerate(zip(xs, names)):
        side = 1 if k % 2 == 0 else -1
        r, h = SPECS[n]
        tests.append(Cylinder(float(x + rng.uniform(-0.5, 0.5)), float(side * rng.uniform(3.0, 5.5)), r, h, material=n))
    shade = []
    while len(shade) < 18:     # tall trees beyond the corridor: shadows only
        x, y = rng.uniform(0, length), rng.choice([-1, 1]) * rng.uniform(8.0, 14.0)
        if all(np.hypot(x - c.x, y - c.y) > 2.0 for c in tests + shade):
            shade.append(Cylinder(float(x), float(y), float(rng.uniform(0.2, 0.5)), float(rng.uniform(6, 15))))
    return World(shade + tests), tests


def run(conditions: str, seed: int, classifier: M.MaterialClassifier | None = None, speed: float = 3.0,
        length: float = 65.0, modes=("snapshot", "patterns"), site: str = "default", teacher=None) -> dict:
    cfg = load_config(None)
    cfg.map.size_xy, cfg.map.size_z, cfg.map.resolution = 90.0, 8.0, 0.25
    cond = M.Conditions.preset(conditions)
    cond.site = site
    world, tests = build_world(seed, length=length)
    veh = SimVehicle(world, np.array([0.0, 0.0, 2.0]), seed=seed, wind_std=0.0, vio_drift_per_m=0.0)
    cam = SpectralCamera(world, cond, seed=seed)
    mc = classifier or M.default_classifier()
    stacks = {}
    for mode in modes:
        a = Autonomy(cfg, veh, map_center=np.array([length / 2, 0.0, 0.0]))
        a.enable_materials(mc, ground_z=0.0,
                           thermal_context=ThermalContext.from_conditions(cond) if mode == "patterns" else None)
        a._last_prune = 1e18      # keep every cell so objects passed early can still be scored at the end
        stacks[mode] = a
    t, dt = 0.0, 1 / 16
    while veh.p[0] < length:
        pts, free = veh.depth_scan(n_h=64, n_v=20, max_range=20.0)
        if len(pts):
            ids, rng_m = veh.last_hit_ids, veh.last_hit_ranges
            raw = cam.observe(ids, rng_m, veh.last_origin, veh.last_hit_dirs)
            x, sg, ok = M.correct(raw, rng_m, cond)
            post_full = mc.posterior(x, sg, ok, cond.time_of_day)
            ok_nt = ok.copy()
            ok_nt[:, 3] = False
            post_nt = mc.posterior(x, sg, ok_nt, cond.time_of_day)
            th = np.c_[np.where(ok[:, 3], x[:, 3], np.nan), sg[:, 3]]
            h = HealthReport(stamp=t, vio=1.0, depth_valid_fraction=1.0)
            if "snapshot" in stacks:
                stacks["snapshot"].perception_update(t, veh.p.copy(), pts, [], h, free_endpoints=free,
                                                     material_posterior=post_full)
            if "patterns" in stacks:
                stacks["patterns"].perception_update(t, veh.p.copy(), pts, [], h, free_endpoints=free,
                                                     material_posterior=post_nt, thermal_obs=th,
                                                     normals=cam.last_normals_est)
                if teacher is not None:
                    teacher.observe(stacks["patterns"].materials, pts, x, ok, post_nt, cond.time_of_day)
        veh.p = veh.p + np.array([speed * dt, 0.0, 0.0])
        t += dt
    out = {"conditions": conditions, "seed": seed, "site": site, "objects": []}
    for c in tests:
        need = M.EXTRA[M.INDEX[c.material]]
        painted = None
        oid = world.cylinders.index(c)
        if c.material == "metal" and oid in cam._obj:
            painted = bool(cam._obj[oid][1][2].eps > 0.5)
        row = {"material": c.material, "painted": painted}
        for mode, a in stacks.items():
            ex = [rec[4] for rec in a.materials._cells.values()
                  if np.hypot(rec[2][0] - c.x, rec[2][1] - c.y) <= c.radius + 0.35 and rec[2][2] >= 0.55]
            ex = np.array(ex)
            if not len(ex):
                row[mode] = None
                continue
            row[mode] = {"cells": len(ex), "protected": bool(np.mean(ex >= need - 1e-9) >= 0.5) if need > 0 else None,
                         "over": bool(np.any(ex > 0)) if need == 0 else None,
                         "share_full": round(float(np.mean(ex >= need - 1e-9)), 2) if need > 0 else None,
                         "extra_values": {str(v): int(np.sum(ex == v)) for v in np.unique(ex)}}
        out["objects"].append(row)
    return out


def summarise(results: list[dict]) -> dict:
    agg: dict = {}
    for r in results:
        for o in r["objects"]:
            for mode in ("snapshot", "patterns", "before", "after"):
                v = o.get(mode)
                if v is None:
                    continue
                key = (r["conditions"], mode)
                a = agg.setdefault(key, {})
                name = o["material"] + ("_painted" if o["painted"] else "_bare" if o["painted"] is False else "")
                rec = a.setdefault(name, [0, 0])
                rec[0] += 1
                rec[1] += int(v["protected"] if v["protected"] is not None else v["over"])
    return {f"{k[0]}/{k[1]}": {n: f"{v[1]}/{v[0]}" for n, v in sorted(d.items())} for k, d in sorted(agg.items())}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", default="day")
    p.add_argument("--seeds", default="0")
    p.add_argument("--out")
    a = p.parse_args(argv)
    mc = M.default_classifier()
    res = []
    for cn in a.conditions.split(","):
        for sd in [int(s) for s in a.seeds.split(",")]:
            r = run(cn, sd, mc)
            res.append(r)
            print(json.dumps(r), flush=True)
    print(json.dumps(summarise(res), indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
