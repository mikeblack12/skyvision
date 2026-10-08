"""Run the SAR / inspection scenario suite and score it against ground truth.

    python sim/sar_scenarios.py                    # all scenarios, plots + summary in sar_results/
    python sim/sar_scenarios.py --only night_forest_hiker --seed 3

Kinematic multirotors with wind and an energy model; the anonymous footprint
sensor (thermal + RGB, night, canopy, smoke, decoys); the SAR mission state
machine; relief drones launched from the dock through signed hand-off
packages; no-fly zones enforced with the same geofence + QP projection used
by the flight stack.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skyvision.safety.cbf import solve_qp_projection  # noqa: E402
from skyvision.safety.geofence import Geofence, Zone  # noqa: E402
from skyvision.sar import scenarios as S  # noqa: E402
from skyvision.sar.follow import BeaconMessage, CooperativeFollow  # noqa: E402
from skyvision.sar.handoff import HandoffPackage  # noqa: E402
from skyvision.sar.mission import SarMission  # noqa: E402
from skyvision.sar.probability import ProbabilityMap  # noqa: E402
from skyvision.sar.sensing import FootprintSensor  # noqa: E402

KEY = b"demo-mission-key-replace-in-production-32b"


class SimDrone:
    def __init__(self, name: str, dock: np.ndarray, capacity_wh: float, max_air: float = 15.0, a_max: float = 4.0):
        self.name = name
        self.pos = np.array([dock[0], dock[1], 0.0], float)
        self.v = np.zeros(3)
        self.wh = capacity_wh
        self.capacity = capacity_wh
        self.max_air = max_air
        self.a_max = a_max
        self.path: list[tuple] = []
        self.depleted = False
        self.landed_wh: float | None = None

    def apply(self, cmd: dict, wind: np.ndarray, dt: float, power, fence: Geofence | None) -> None:
        sub = 10
        h = dt / sub
        for _ in range(sub):
            d = np.asarray(cmd["target"], float) - self.pos[:2]
            dist = float(np.linalg.norm(d))
            spd = min(cmd["speed"], np.sqrt(2 * self.a_max * 0.6 * dist)) if dist > 0.3 else 0.0
            v_des = d / dist * spd if dist > 1e-6 else np.zeros(2)
            air = v_des - wind
            if np.linalg.norm(air) > self.max_air:      # cannot out-fly the wind: ground speed drops
                air = air / np.linalg.norm(air) * self.max_air
                v_des = air + wind
            if fence is not None and self.pos[2] > 1.0:
                cons = fence.constraints(np.r_[self.pos[:2], 20.0], sigma_xy=1.0, gamma=0.5)
                cons = [c for c in cons if c.tag.startswith("fence_xy")]
                u, _ = solve_qp_projection(np.r_[v_des, 0.0], cons)
                v_des = u[:2]
            dv = v_des - self.v[:2]
            n = np.linalg.norm(dv)
            if n > self.a_max * h:
                dv *= self.a_max * h / n
            self.v[:2] += dv
            self.v[2] = float(np.clip(1.0 * (cmd["alt"] - self.pos[2]), -2.5, 3.0))
            if self.pos[2] < 0.3 and cmd["alt"] <= 0.0:
                self.v[:] = 0.0
            self.pos += self.v * h
            self.pos[2] = max(self.pos[2], 0.0)
            airborne = self.pos[2] > 0.3
            if airborne:
                self.wh -= power.power(float(np.linalg.norm(self.v[:2] - wind)), self.v[2]) * h / 3600.0
                if self.wh <= 0:
                    self.depleted = True
        self.path.append((self.pos[0], self.pos[1], self.pos[2]))


def wander(o, spec, terrain, rng, dt):
    if o.wander_speed <= 0:
        return
    if not hasattr(o, "_hdg"):
        o._hdg = rng.uniform(0, 2 * np.pi)
    o._hdg += rng.normal(0, 0.25)
    # a lost hiker drifts toward denser canopy (seeks shelter) -> contact can be lost
    if o.kind == "person":
        best = None
        for dh in (-0.6, 0.0, 0.6):
            p = o.pos + 20 * np.array([np.cos(o._hdg + dh), np.sin(o._hdg + dh)])
            if spec.contains(p):
                c = terrain.at("canopy", p)
                if best is None or c > best[0]:
                    best = (c, dh)
        if best is not None:
            o._hdg += 0.15 * best[1]
    step = o.wander_speed * dt * np.array([np.cos(o._hdg), np.sin(o._hdg)])
    nxt = o.pos + step
    if not spec.contains(nxt) or (terrain.water.any() and terrain.at("water", nxt) > 0 and not o.on_roof):
        o._hdg += np.pi
        return
    o.pos = nxt


def run_search(sc: S.Scenario, seed: int, out: Path | None) -> dict:
    rng = np.random.default_rng(seed)
    sensor = FootprintSensor(sc.terrain, sc.cond, nav_sigma=1.0, rng=rng)
    pmap = ProbabilityMap(sc.spec)
    if "lkp" in sc.prior:
        pmap.init_lkp(np.asarray(sc.prior["lkp"]), sc.prior["sigma"],
                      avoid=sc.terrain.nofly if sc.terrain.nofly is not None and sc.terrain.nofly.any() else None)
    else:
        w = np.asarray(sc.prior["weights"], float)
        if sc.terrain.nofly is not None:
            w = np.where(sc.terrain.nofly, 0.0, w)
        pmap.init_from_weights(w)
    zones = [Zone("area", np.array([[sc.spec.x0 - 40, sc.spec.y0 - 40], [sc.spec.x0 + sc.spec.width + 40, sc.spec.y0 - 40],
                                    [sc.spec.x0 + sc.spec.width + 40, sc.spec.y0 + sc.spec.height + 40],
                                    [sc.spec.x0 - 40, sc.spec.y0 + sc.spec.height + 40]], float), 0, 150, True)]
    for k, poly in enumerate(sc.nofly):
        zones.append(Zone(f"nofly{k}", np.asarray(poly, float), 0, 500, False))
    fence = Geofence(zones, sigma_k=3.0)

    def keepout(p):
        if not sc.spec.contains(p):
            return True
        if sc.terrain.nofly is not None and sc.terrain.nofly.any():
            return not fence.check(np.r_[p, 20.0], sigma_xy=0.0, speed=0.0)[0] or \
                fence.signed_margin(np.r_[p, 20.0], zones[-1]) < 25.0
        return False

    truths = [o for o in sc.objects if o.kind in ("person", "vehicle")]
    drones, missions = [], []
    d0 = SimDrone("drone-1", sc.dock, sc.power.capacity_wh)
    m0 = SarMission(sc.mission, pmap, sensor, sc.dock, "drone-1", power=sc.power, keepout=keepout)
    active = [(d0, m0)]
    drones.append(d0); missions.append(m0)
    relief_left = sc.relief_drones
    relayed: set[int] = set()
    found_log: list[dict] = []
    seen_finds: set = set()
    t, dt = 0.0, 1.0
    first_truth_detect = None
    while active and t < sc.max_time_s:
        wind = sc.wind(t)
        for o in sc.objects:
            wander(o, sc.spec, sc.terrain, rng, dt)
        for d, m in list(active):
            dets = sensor.observe(d.pos, d.pos[2], sc.objects, confirm_mode=(m.state == "CONFIRM"))
            if first_truth_detect is None and any(x["truth_kind"] in ("person", "vehicle") for x in dets):
                first_truth_detect = t
            cmd = m.step(t, d.pos, dets, wind, {"wh": d.wh}, dt)
            d.apply(cmd, wind, dt, sc.power, fence)
            for f in m.finds:
                if id(f) in seen_finds:
                    continue
                seen_finds.add(id(f))
                cands = [o for o in truths if o.kind == f.kind]
                err = min((float(np.linalg.norm(np.asarray(f.pos) - o.pos)) for o in cands), default=np.inf)
                found_log.append({"t": t, "kind": f.kind, "drone": m.drone_id, "err_m": round(err, 2),
                                  "correct": err < 12.0, "pos": [round(x, 1) for x in f.pos]})
            if m.handoff is not None and id(m) not in relayed and relief_left > 0:
                relayed.add(id(m))
                relief_left -= 1
                text = m.handoff.to_signed_json(KEY)            # what goes over the datalink
                pkg = HandoffPackage.from_signed_json(text, KEY)
                name = f"drone-{len(drones) + 1}"
                nd = SimDrone(name, sc.dock, sc.power.capacity_wh)
                nm = SarMission.resume_from(pkg, sc.mission, sensor, sc.dock, name, power=sc.power, keepout=keepout)
                nm.state_since = t
                nm.t0 = t
                for e in nm.events:
                    e.t = t
                for f in nm.finds:
                    seen_finds.add(id(f))      # already counted on the previous drone
                active.append((nd, nm)); drones.append(nd); missions.append(nm)
            if m.state == "LANDED" or d.depleted:
                d.landed_wh = d.wh
                active.remove((d, m))
        t += dt

    persons = [o for o in truths if o.kind == "person"]
    vehicles = [o for o in truths if o.kind == "vehicle"]
    correct = [f for f in found_log if f["correct"]]
    res = {
        "scenario": sc.name, "seed": seed, "title": sc.title,
        "duration_s": t,
        "drones_used": len(drones),
        "handoffs": len(relayed),
        "persons_true": len(persons), "vehicles_true": len(vehicles),
        "persons_found": len({tuple(f["pos"]) for f in correct if f["kind"] == "person"}),
        "vehicles_found": len({tuple(f["pos"]) for f in correct if f["kind"] == "vehicle"}),
        "false_confirmations": len([f for f in found_log if not f["correct"]]),
        "decoys_rejected": sum(1 for m in missions for e in m.events if e.kind == "candidate_rejected"),
        "first_true_detection_s": first_truth_detect,
        "first_confirm_s": min((f["t"] for f in correct), default=None),
        "mean_location_error_m": round(float(np.mean([f["err_m"] for f in correct])), 2) if correct else None,
        "pos_cumulative": round(missions[-1].pmap.pos_cum, 3),
        "battery_at_landing_pct": [float(round(100 * (d.landed_wh if d.landed_wh is not None else d.wh) / d.capacity, 1)) for d in drones],
        "any_battery_depleted": any(d.depleted for d in drones),
        "all_landed": all(m.state == "LANDED" for m in missions),
        "rtd_reasons": [m.rtd_reason for m in missions],
        "events": [(e.t, m.drone_id, e.kind, e.detail) for m in missions for e in m.events
                   if not e.kind.startswith("state:SEARCH->CONFIRM") and not e.kind.startswith("state:CONFIRM->SEARCH")],
        "finds": found_log,
    }
    if out is not None:
        plot_search(sc, drones, missions, found_log, res, out / f"{sc.name}_s{seed}.png")
    return res


def run_follow(sc: S.Scenario, seed: int, out: Path | None) -> dict:
    walker = sc.objects[0]
    fol = CooperativeFollow(sc.follow, sc.dock)
    d = SimDrone("drone-1", sc.dock, sc.power.capacity_wh)
    t, dt = 0.0, 1.0
    min_sep = np.inf
    walker_path, searched = [], False
    while t < sc.max_time_s and fol.state != "LANDED":
        if 150 < t < 200:
            walker.vel = np.array([0.6, 1.1])
        walker.pos = walker.pos + walker.vel * dt
        walker_path.append(walker.pos.copy())
        dropped = any(a <= t < a + L for a, L in sc.beacon_dropouts)
        if not dropped:
            fol.on_beacon(BeaconMessage(t, walker.pos.copy(), walker.vel.copy(), consent=True))
        cmd = fol.step(t, d.pos)
        if cmd["state"] == "HOLD" and np.linalg.norm(np.asarray(cmd["target"]) - d.pos[:2]) > 2.0 and cmd["speed"] > 0:
            searched = True
        d.apply(cmd, np.array([2.0, 0.0]), dt, sc.power, None)
        if d.pos[2] > 2.0:
            min_sep = min(min_sep, float(np.linalg.norm(d.pos[:2] - walker.pos)))
        t += dt
    res = {"scenario": sc.name, "seed": seed, "title": sc.title, "duration_s": t,
           "events": fol.events, "min_horizontal_separation_m": round(min_sep, 1),
           "searched_for_subject": searched, "final_state": fol.state,
           "battery_at_landing_pct": [round(100 * d.wh / d.capacity, 1)]}
    if out is not None:
        plot_follow(sc, d, walker_path, fol, res, out / f"{sc.name}_s{seed}.png")
    return res


# --------------------------------------------------------------------- plots
def plot_search(sc, drones, missions, found_log, res, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    s = sc.spec
    fig, ax = plt.subplots(figsize=(9, 9 * s.height / s.width + 1.2))
    ext = [s.x0, s.x0 + s.width, s.y0, s.y0 + s.height]
    bg = np.ones(s.shape + (3,))
    bg[..., 0] -= 0.55 * sc.terrain.canopy; bg[..., 2] -= 0.55 * sc.terrain.canopy; bg[..., 1] -= 0.15 * sc.terrain.canopy
    bg -= 0.45 * sc.terrain.building[..., None]
    if sc.terrain.water.any():
        bg[sc.terrain.water] = [0.75, 0.85, 0.97]
    ax.imshow(np.transpose(np.clip(bg, 0, 1), (1, 0, 2)), origin="lower", extent=ext)
    pm = missions[-1].pmap.p
    ax.imshow(pm.T, origin="lower", extent=ext, cmap="magma", alpha=0.35)
    for poly in sc.nofly:
        ax.add_patch(Polygon(poly, closed=True, fc="#d62728", alpha=0.25, ec="#d62728", label="no-fly (active fire)"))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for k, d in enumerate(drones):
        p = np.array(d.path)
        if len(p):
            ax.plot(p[:, 0], p[:, 1], "-", lw=1.1, color=colors[k % 4], label=f"{d.name} path")
    for o in sc.objects:
        if o.kind == "person":
            ax.plot(*o.pos, "o", ms=7, mfc="none", mec="k", mew=1.6)
        elif o.kind == "vehicle":
            ax.plot(*o.pos, "s", ms=7, mfc="none", mec="k", mew=1.6)
        else:
            ax.plot(*o.pos, "x", ms=6, color="#7f7f7f")
    for f in found_log:
        ax.plot(*f["pos"], "*", ms=15, color="#2ca02c" if f["correct"] else "#d62728", mec="k", mew=0.6)
    for m in missions:
        for e in m.events:
            if e.kind == "contact_lost":
                ax.plot(*e.detail["last_known"], "D", ms=9, mfc="#ffbf00", mec="k")
            if e.kind == "candidate_rejected":
                ax.plot(*e.detail["at"], "+", ms=9, color="#d62728", mew=1.5)
    ax.plot(*sc.dock[:2], "^", ms=12, color="k", label="dock")
    ax.plot([], [], "o", mfc="none", mec="k", label="true person (end position)")
    if res["vehicles_true"]:
        ax.plot([], [], "s", mfc="none", mec="k", label="true vehicle")
    ax.plot([], [], "x", color="#7f7f7f", label="decoy (rock/animal/hotspot)")
    ax.plot([], [], "*", color="#2ca02c", mec="k", label="confirmed find")
    ax.plot([], [], "+", color="#d62728", label="candidate rejected (SPRT)")
    if any(e.kind == "contact_lost" for m in missions for e in m.events):
        ax.plot([], [], "D", mfc="#ffbf00", mec="k", label="contact lost (last known)")
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.85)
    summ = (f"persons {res['persons_found']}/{res['persons_true']}"
            + (f", vehicles {res['vehicles_found']}/{res['vehicles_true']}" if res["vehicles_true"] else "")
            + f", false confirms {res['false_confirmations']}, drones {res['drones_used']}, "
            f"battery at landing {res['battery_at_landing_pct']}%")
    ax.set_title(f"{sc.title}\n{summ}", fontsize=10)
    ax.set_xlabel("East (m)"); ax.set_ylabel("North (m)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_follow(sc, d, walker_path, fol, res, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    w = np.array(walker_path); p = np.array(d.path)
    ax.plot(w[:, 0], w[:, 1], "k--", lw=1, label="beacon carrier (opted in)")
    ax.plot(p[:, 0], p[:, 1], "-", color="#1f77b4", label="drone")
    for t, ev in fol.events:
        k = int(min(t, len(p) - 1))
        ax.annotate(ev.replace("_", " "), p[k, :2], fontsize=8, xytext=(5, 5), textcoords="offset points")
        ax.plot(*p[k, :2], "o", color="#d62728", ms=4)
    ax.plot(*sc.dock[:2], "^", ms=12, color="k", label="dock")
    ax.set_aspect("equal"); ax.legend(fontsize=8)
    ax.set_title(f"{sc.title}\nmin separation {res['min_horizontal_separation_m']} m, final state {res['final_state']}, "
                 f"searched for subject: {res['searched_for_subject']}", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="sar_results")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    results = []
    for fn in S.ALL:
        sc = fn() if a.seed is None else fn(a.seed)
        if a.only and sc.name != a.only:
            continue
        seed = a.seed if a.seed is not None else 0
        r = run_follow(sc, seed, out) if sc.follow is not None else run_search(sc, seed, out)
        results.append(r)
        brief = {k: v for k, v in r.items() if k not in ("events", "finds", "title")}
        print(json.dumps(brief, default=str))
    (out / "summary.json").write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
