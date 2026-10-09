"""Route memory ("teach and repeat"): fly a learned route faster next time.

Run 1 explores: the map is unknown, so the planner is cautious and the path
wanders. After a successful run the map and the flown path are saved.

Run 2+ reuses them:
  1. the remembered map is loaded as a prior (live sensing still overrides it);
  2. the flown path is straightened ("string pulling") wherever the whole
     corridor keeps a safe clearance, then corners are rounded;
  3. a speed profile is planned along it: limited by lateral acceleration in
     turns, by braking/acceleration along the path, and stopping at the goal;
  4. each control cycle the drone follows that reference, but only after
     checking the next few seconds of it against the LIVE map and tracked
     people/vehicles. If something new blocks it, the normal planner takes
     over until the route is clear again. The safety filter and the
     sensing-range speed cap are never bypassed.
  5. after another success, the memory is updated (fresher map, faster path).

Frames: positions are in the vehicle's local frame. Repeat flights must use
the same origin (same home / take-off point, or GNSS); `anchor` metadata is
stored and checked.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.types import Trajectory
from ..mapping.voxel_map import VoxelMap


# ------------------------------------------------------------------- memory
@dataclass
class RouteMemory:
    start: np.ndarray
    goal: np.ndarray
    path: np.ndarray                     # (N,3) best flown path (local frame)
    map_snapshot: dict
    anchor: dict = field(default_factory=dict)       # e.g. {"home_lat":.., "home_lon":..} or {"frame": "sim"}
    run_times: list = field(default_factory=list)    # seconds, every successful run
    best_time: float = float("inf")
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)

    def matches(self, start: np.ndarray, goal: np.ndarray, tol: float = 3.0) -> bool:
        return (float(np.linalg.norm(np.asarray(start)[:2] - self.start[:2])) <= tol and
                float(np.linalg.norm(np.asarray(goal)[:2] - self.goal[:2])) <= tol)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"anchor": self.anchor, "run_times": self.run_times, "best_time": self.best_time,
                "created": self.created, "updated": self.updated, "version": 1}
        snap = self.map_snapshot
        with open(path, "wb") as fh:
            np.savez_compressed(fh, start=self.start, goal=self.goal, path=self.path,
                                map_origin=snap["origin"], map_res=np.array(snap["res"]),
                                map_shape=snap["shape"], map_occupied=snap["occupied"],
                                map_observed=snap["observed"], meta=np.array(json.dumps(meta)))
        return path

    @staticmethod
    def load(path: str | Path) -> "RouteMemory":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        snap = {"origin": d["map_origin"], "res": float(d["map_res"]), "shape": d["map_shape"],
                "occupied": d["map_occupied"], "observed": d["map_observed"]}
        return RouteMemory(d["start"], d["goal"], d["path"], snap, meta.get("anchor", {}),
                           meta.get("run_times", []), meta.get("best_time", float("inf")),
                           meta.get("created", 0.0), meta.get("updated", 0.0))

    def updated_with(self, flown_path: np.ndarray, run_time: float, vmap: VoxelMap) -> "RouteMemory":
        """Memory after another successful run: fresh map, faster path kept."""
        better = run_time < self.best_time
        return RouteMemory(self.start, self.goal, np.asarray(flown_path) if better else self.path,
                           vmap.snapshot(), self.anchor, self.run_times + [round(float(run_time), 2)],
                           min(self.best_time, float(run_time)), self.created, time.time())

    @staticmethod
    def first(start, goal, flown_path, run_time: float, vmap: VoxelMap, anchor: dict | None = None) -> "RouteMemory":
        return RouteMemory(np.asarray(start, float), np.asarray(goal, float), np.asarray(flown_path, float),
                           vmap.snapshot(), anchor or {}, [round(float(run_time), 2)], float(run_time))


# ---------------------------------------------------------------- optimiser
@dataclass
class OptimizerConfig:
    clearance: float = 1.6         # m target clearance from remembered obstacles
    min_clearance: float = 1.3     # m the final route must keep everywhere (>= live check threshold)
    sample: float = 0.25           # m spacing for clearance checks
    a_lat: float = 4.5             # m/s^2 lateral acceleration allowed in turns
    a_long: float = 3.0            # m/s^2 along the path (planning value, below the airframe limit)
    band_iters: int = 400          # elastic-band smoothing iterations
    v_max: float = 14.0            # m/s, upper bound (the live governor cap still applies)
    resample: float = 0.5          # m spacing of the final reference
    smooth_iters: int = 3


def _segment_clear(a: np.ndarray, b: np.ndarray, dist_fn, clearance: float, step: float) -> bool:
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
    pts = a[None] + (b - a)[None] * np.linspace(0, 1, n)[:, None]
    return bool(np.all(dist_fn(pts) >= clearance))


def shortcut(path: np.ndarray, dist_fn, clearance: float, step: float = 0.25) -> np.ndarray:
    """Greedy string pulling: from each kept point jump to the farthest later
    point whose straight segment stays `clearance` away from obstacles."""
    path = np.asarray(path, float)
    out = [path[0]]
    i = 0
    n = len(path)
    while i < n - 1:
        j = n - 1
        while j > i + 1 and not _segment_clear(path[i], path[j], dist_fn, clearance, step):
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)


def chaikin(path: np.ndarray, dist_fn, clearance: float, iters: int = 3, step: float = 0.25) -> np.ndarray:
    """Round the corners (Chaikin corner cutting), keeping each new segment
    clear; corners whose cut would violate clearance stay sharp."""
    p = np.asarray(path, float)
    for _ in range(iters):
        if len(p) < 3:
            break
        new = [p[0]]
        for k in range(len(p) - 1):
            a, b = p[k], p[k + 1]
            q, r = 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b
            new += [q, r]
        new.append(p[-1])
        new = np.array(new)
        ok = all(_segment_clear(new[k], new[k + 1], dist_fn, clearance * 0.9, step) for k in range(len(new) - 1))
        if not ok:
            break
        p = new
    return p


class GridDistance:
    """Distance-to-obstacle over the whole remembered map, computed ONCE,
    with trilinear-free nearest lookup and a central-difference gradient."""

    def __init__(self, vmap: VoxelMap):
        from scipy import ndimage
        occ = vmap.occupied
        self.res = vmap.res
        self.origin = vmap.origin
        self.shape = vmap.shape
        self.d = (ndimage.distance_transform_edt(~occ) * self.res).astype(np.float32) if occ.any() \
            else np.full(vmap.shape, 1e3, dtype=np.float32)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        idx = np.floor((np.atleast_2d(pts) - self.origin) / self.res).astype(int)
        ok = np.all((idx >= 0) & (idx < self.shape), axis=1)
        out = np.zeros(len(idx), dtype=np.float32)
        out[ok] = self.d[tuple(idx[ok].T)]
        return out

    def grad_xy(self, pts: np.ndarray) -> np.ndarray:
        h = self.res
        ex, ey = np.array([h, 0, 0]), np.array([0, h, 0])
        gx = (self(pts + ex) - self(pts - ex)) / (2 * h)
        gy = (self(pts + ey) - self(pts - ey)) / (2 * h)
        g = np.stack([gx, gy, np.zeros_like(gx)], axis=1)
        n = np.linalg.norm(g, axis=1, keepdims=True)
        return np.where(n > 1e-6, g / np.maximum(n, 1e-6), 0.0)


def elastic_band(path: np.ndarray, dist: GridDistance, clearance: float, iters: int = 400,
                 spacing: float = 0.5, alpha: float = 0.35) -> np.ndarray:
    """Pull the path taut (minimises curvature/length) while obstacles push it
    away to `clearance`. Endpoints stay fixed; altitude is kept."""
    p, _ = resample(np.asarray(path, float), spacing)
    for it in range(iters):
        if len(p) < 3:
            break
        mid = 0.5 * (p[:-2] + p[2:])
        p[1:-1, :2] += alpha * (mid[:, :2] - p[1:-1, :2])
        d = dist(p[1:-1])
        push = np.clip(clearance - d, 0.0, None)
        if np.any(push > 0):
            p[1:-1] += dist.grad_xy(p[1:-1]) * push[:, None] * 0.6
        if it % 25 == 24:
            p, _ = resample(p, spacing)
    return p


def relax(path: np.ndarray, dist: GridDistance, min_clearance: float, iters: int = 300,
          alpha: float = 0.5) -> np.ndarray:
    """Remove kinks: move each interior point toward the middle of its
    neighbours, but only where it stays at least `min_clearance` from
    obstacles (or does not get closer than it already is)."""
    p = np.asarray(path, float).copy()
    for _ in range(iters):
        if len(p) < 3:
            break
        mid = 0.5 * (p[:-2] + p[2:])
        cand = p[1:-1].copy()
        cand[:, :2] += alpha * (mid[:, :2] - cand[:, :2])
        d_new, d_old = dist(cand), dist(p[1:-1])
        ok = (d_new >= min_clearance) | (d_new >= d_old)
        p[1:-1][ok] = cand[ok]
    return p


def resample(path: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-6]
    path = path[keep]
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return path[:1], np.zeros(1)
    ss = np.r_[np.arange(0.0, s[-1], spacing), s[-1]]
    out = np.stack([np.interp(ss, s, path[:, k]) for k in range(3)], axis=1)
    return out, ss


def curvature(path: np.ndarray) -> np.ndarray:
    """Discrete curvature (1/m) at each point from its neighbours (horizontal)."""
    k = np.zeros(len(path))
    for i in range(1, len(path) - 1):
        a, b, c = path[i - 1, :2], path[i, :2], path[i + 1, :2]
        ab, bc, ac = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(c - a)
        if ab * bc * ac < 1e-9:
            continue
        cross = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        k[i] = 2.0 * cross / (ab * bc * ac)
    return k


def speed_profile(path: np.ndarray, s: np.ndarray, cfg: OptimizerConfig, v_start: float | None = 0.0,
                  v_end: float = 0.0) -> np.ndarray:
    """Time-optimal speeds under turn, acceleration and braking limits
    (forward/backward pass)."""
    from scipy import ndimage
    kappa = curvature(path)
    if len(kappa) >= 5:
        # max-filter: slow down BEFORE the tightest part of a bend. No median /
        # averaging: those would erase a genuine sharp corner and let the drone
        # take it at full speed (a noisy point only costs a brief slowdown)
        kappa = ndimage.maximum_filter1d(kappa, 5)
    v = np.minimum(cfg.v_max, np.sqrt(cfg.a_lat / np.maximum(kappa, 1e-6)))
    if v_start is not None:                          # e.g. 0 = starting from a hover
        v[0] = min(v[0], v_start)
    v[-1] = min(v[-1], v_end)
    for i in range(1, len(v)):                       # acceleration limit
        ds = s[i] - s[i - 1]
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * cfg.a_long * ds))
    for i in range(len(v) - 2, -1, -1):              # braking limit
        ds = s[i + 1] - s[i]
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * cfg.a_long * ds))
    return v


@dataclass
class RouteReference:
    points: np.ndarray        # (N,3)
    s: np.ndarray             # (N,) arc length
    v: np.ndarray             # (N,) planned speed
    raw_length: float
    clearance: float

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def nominal_time(self) -> float:
        v = np.maximum(self.v, 0.3)
        return float(np.sum(np.diff(self.s) / (0.5 * (v[1:] + v[:-1]))))

    def locate(self, p: np.ndarray, near_s: float | None = None, window: float = 15.0) -> tuple[float, float]:
        """Arc length of the closest reference point and lateral distance.
        Searches near the previous location to avoid jumping across loops."""
        idx = np.arange(len(self.points))
        if near_s is not None:
            idx = idx[np.abs(self.s - near_s) <= window]
            if len(idx) == 0:
                idx = np.arange(len(self.points))
        d = np.linalg.norm(self.points[idx, :2] - p[:2], axis=1)
        k = idx[int(np.argmin(d))]
        return float(self.s[k]), float(np.min(d))

    def at(self, s: float) -> tuple[np.ndarray, np.ndarray, float]:
        s = float(np.clip(s, 0.0, self.s[-1]))
        p = np.array([np.interp(s, self.s, self.points[:, k]) for k in range(3)])
        v = float(np.interp(s, self.s, self.v))
        j = int(np.clip(np.searchsorted(self.s, s), 1, len(self.s) - 1))
        t = self.points[j] - self.points[j - 1]
        n = np.linalg.norm(t)
        return p, (t / n if n > 1e-9 else np.zeros(3)), v


def optimise_route(mem: RouteMemory, vmap: VoxelMap, cfg: OptimizerConfig | None = None) -> RouteReference:
    """Smooth and time-parameterise the remembered path against the remembered
    map: string-pull it straight, then relax it as an elastic band that keeps
    `clearance` from obstacles, then plan the speed profile."""
    cfg = cfg or OptimizerConfig()
    dist = GridDistance(vmap)
    raw = np.asarray(mem.path, float)
    raw = np.vstack([raw, mem.goal[None]]) if np.linalg.norm(raw[-1] - mem.goal) > 0.5 else raw
    raw_len = float(np.sum(np.linalg.norm(np.diff(raw, axis=0), axis=1)))
    # 1. push the flown path out to the target clearance (it may have brushed closer)
    pushed = elastic_band(raw, dist, cfg.clearance, iters=60, alpha=0.0)
    # 2. straighten where the corridor allows, 3. relax into smooth curves
    straight = shortcut(pushed, dist, cfg.min_clearance, cfg.sample)
    band = elastic_band(straight, dist, cfg.clearance, iters=cfg.band_iters)
    band, _ = resample(band, cfg.resample)
    # candidates: the relaxed curve (again with slightly more clearance if resampling
    # cut a corner too close) and the pushed path itself; fly the fastest that keeps
    # `min_clearance` everywhere. A smooth flown path often wins as is; a planned
    # grid path (survey map) needs the smoothing.
    cands = []
    for extra in (0.0, 0.1, 0.2, 0.35):
        p_, s_ = resample(relax(band, dist, cfg.min_clearance + extra), cfg.resample)
        c_ = float(np.min(dist(p_)))
        if c_ >= cfg.min_clearance:
            cands.append((p_, s_, c_))
            break
    p_, s_ = resample(pushed, cfg.resample)
    cands.append((p_, s_, float(np.min(dist(p_)))))
    best = None
    for p_, s_, c_ in cands:
        v_ = speed_profile(p_, s_, cfg)
        ref = RouteReference(p_, s_, v_, raw_len, c_)
        ok = c_ >= cfg.min_clearance
        key = (not ok, ref.nominal_time() if ok else -c_)
        if best is None or key < best[0]:
            best = (key, ref)
    return best[1]


class MemoryFollower:
    """Turns the reference into a short time-parameterised trajectory for the
    MPC each planning cycle, after validating it against the live world."""

    def __init__(self, ref: RouteReference, horizon: float = 3.0, dt: float = 0.1,
                 rejoin_distance: float = 2.0):
        self.ref = ref
        self.horizon = horizon
        self.dt = dt
        self.rejoin = rejoin_distance
        self.lookahead = 1.0
        self.s_now = 0.0
        self.engaged_cycles = 0
        self.blocked_cycles = 0
        self.blocked_events = 0
        self._was_blocked = False

    def trajectory(self, p: np.ndarray, v_now: np.ndarray, speed_cap: float, t0: float) -> Trajectory | None:
        s0, lateral = self.ref.locate(p, near_s=self.s_now)
        if lateral > self.rejoin:
            return None
        self.s_now = s0
        n = int(round(self.horizon / self.dt))
        P = np.zeros((n, 3))
        V = np.zeros((n, 3))
        s = s0
        sp = float(np.linalg.norm(v_now))
        for k in range(n):
            # read the profile a little ahead: at the start it is 0 (standing
            # still) and reading it in place would never get the drone moving
            _, _, v_ref = self.ref.at(s + self.lookahead)
            target = min(v_ref, speed_cap)
            # accelerate/brake toward the profile with the planning limits
            dv = np.clip(target - sp, -2.5 * self.dt * 1.5, 2.5 * self.dt)
            sp = max(0.0, sp + dv)
            s = min(s + sp * self.dt, self.ref.length)
            pk, tk, _ = self.ref.at(s)
            P[k], V[k] = pk, tk * sp
        tr = Trajectory(t0, self.dt, P, V, label="memory_route")
        tr.meta_target = V[0]  # type: ignore[attr-defined]
        return tr

    def validate(self, tr: Trajectory, vmap: VoxelMap, hard_clearance: float, tracks: list,
                 people_clearance: float = 5.0, hazards: np.ndarray | None = None) -> bool:
        """The next few seconds must be clear in the LIVE map, of tracked agents
        and of material hazards (each with its own extra clearance)."""
        ok = bool(np.all(vmap.distance(tr.positions) >= hard_clearance))
        if ok and hazards is not None and len(hazards):
            from ..mapping.material_map import hazard_distance
            ok = bool(np.all(hazard_distance(tr.positions, hazards) >= hard_clearance))
        if ok and tracks:
            t = (np.arange(1, len(tr.positions) + 1) * tr.dt)[:, None]
            for trk in tracks:
                path = trk.position[None] + trk.velocity[None] * t
                if np.min(np.linalg.norm(tr.positions - path, axis=1)) < people_clearance:
                    ok = False
                    break
        if not ok:
            self.blocked_cycles += 1
            if not self._was_blocked:
                self.blocked_events += 1
        else:
            self.engaged_cycles += 1
        self._was_blocked = not ok
        return ok
