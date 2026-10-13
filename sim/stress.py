"""Reliability, robustness and latency test bench.

    python sim/stress.py reliability --seeds 0-9 --trees 20,30,40,50     # many random missions
    python sim/stress.py robustness  --seeds 0-4                          # fault-injection matrix
    python sim/stress.py latency                                          # per-stage compute time
    python sim/stress.py all --out stress.json

reliability: success / collision / stall rates, clearance distribution and
             time over random forests (plain stack and full sensor stack).
robustness:  every fault in run_sil.FAULTS (and a few combinations) on the
             same forests: does the stack stay crash-free, collision-free and
             (where possible) still finish?
latency:     milliseconds per call of every pipeline stage (p50/p95/p99/max)
             against the budgets (control 10 ms at 100 Hz, planning 50 ms at
             20 Hz, perception 50 ms end to end). Measured on THIS computer's
             CPU; on a Jetson the heavy stages run on the GPU instead.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_sil import FAULTS, bird_flyby, run  # noqa: E402

BUDGET_MS = {"control_step (total)": 10.0, "plan_step (total)": 50.0, "perception_update (total)": 50.0,
             "lidar_update (total)": 100.0}


def _seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _one(**kw) -> dict:
    t0 = time.time()
    try:
        r = run(**kw)
        r.pop("_memory", None)
        r["exception"] = None
    except Exception as e:                       # a crash is a result, not the end of the test
        r = {"reached": False, "collided": False, "exception": f"{type(e).__name__}: {e}",
             "trace": traceback.format_exc(limit=3)}
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def _summ(rows: list[dict]) -> dict:
    n = len(rows)
    ok = [r for r in rows if r.get("reached") and not r.get("collided")]
    col = [r for r in rows if r.get("collided")]
    exc = [r for r in rows if r.get("exception")]
    stall = n - len(ok) - len(col) - len(exc)
    clr = [r["min_tree_clearance_m"] for r in rows if r.get("min_tree_clearance_m") is not None and not r.get("exception")]
    times = [r["time_s"] for r in ok]
    return {"missions": n, "success": len(ok), "collisions": len(col), "stalls": stall, "crashes": len(exc),
            "success_rate": round(len(ok) / max(n, 1), 3),
            "min_clearance_m": round(float(np.min(clr)), 3) if clr else None,
            "clearance_p05_m": round(float(np.percentile(clr, 5)), 3) if clr else None,
            "time_median_s": round(float(np.median(times)), 2) if times else None}


def reliability(seeds: list[int], trees: list[int], full: bool = True, log=print) -> dict:
    out = {}
    configs = {"plain": {}}
    if full:
        configs["full_stack"] = {"materials": True, "thermal_patterns": True, "hazard_objects": None,
                                 "lidar": True, "sensor_suite": True}
    for name, extra in configs.items():
        rows = []
        for tr in trees:
            for sd in seeds:
                r = _one(trees=tr, seed=sd, max_time=60.0, **extra)
                r.update({"trees": tr, "seed": sd})
                rows.append(r)
                log(json.dumps({"config": name, "trees": tr, "seed": sd, "reached": r.get("reached"),
                                "collided": r.get("collided"), "time_s": r.get("time_s"),
                                "clear": r.get("min_tree_clearance_m"), "exc": r.get("exception")}))
        out[name] = {"summary": _summ(rows), "failures": [
            {k: r.get(k) for k in ("trees", "seed", "reached", "collided", "time_s", "exception")}
            for r in rows if not (r.get("reached") and not r.get("collided"))]}
    return out


ROBUST = [f for f in FAULTS if f not in ("lidar_loss",)] + ["lidar_loss", "noise3x,dropout30",
                                                              "latency,gusts", "nan_points,cpu_overrun,clock_jitter",
                                                              "vio_drift5x,stale_state"]


def robustness(seeds: list[int], trees: int = 30, log=print) -> dict:
    out = {}
    for fault in [None] + ROBUST:
        rows = []
        for sd in seeds:
            extra = {"lidar": True, "sensor_suite": True} if fault and "lidar" in fault else {}
            if fault and "thermal" in fault:
                extra.update({"materials": True})
            r = _one(trees=trees, seed=sd, fault=fault, max_time=60.0, **extra)
            rows.append(r)
            log(json.dumps({"fault": fault, "seed": sd, "reached": r.get("reached"), "collided": r.get("collided"),
                            "time_s": r.get("time_s"), "clear": r.get("min_tree_clearance_m"),
                            "exc": r.get("exception")}))
        out[fault or "none"] = _summ(rows)
    return out


def latency(log=print) -> dict:
    out = {}
    for name, kw in {"plain": {"trees": 30, "seed": 1},
                     "full_stack": {"trees": 30, "seed": 1, "materials": True, "thermal_patterns": True,
                                    "lidar": True, "sensor_suite": True,
                                    "birds": bird_flyby("crossing")}}.items():
        r = _one(max_time=40.0, profile=True, **kw)
        lat = r.get("latency_ms", {})
        verdict = {k: ("ok" if lat[k]["p99"] <= b else "over budget") for k, b in BUDGET_MS.items() if k in lat}
        out[name] = {"latency_ms": lat, "budget_ms": {k: b for k, b in BUDGET_MS.items() if k in lat},
                     "p99_vs_budget": verdict, "reached": r.get("reached"), "time_s": r.get("time_s")}
        log(json.dumps({name: verdict}))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["reliability", "robustness", "latency", "all"])
    p.add_argument("--seeds", default="0-4")
    p.add_argument("--trees", default="20,30,40")
    p.add_argument("--plain-only", action="store_true", help="reliability: skip the full sensor stack")
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = {}
    if a.mode in ("latency", "all"):
        res["latency"] = latency()
    if a.mode in ("reliability", "all"):
        res["reliability"] = reliability(_seeds(a.seeds), [int(t) for t in a.trees.split(",")], not a.plain_only)
    if a.mode in ("robustness", "all"):
        res["robustness"] = robustness(_seeds(a.seeds))
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
