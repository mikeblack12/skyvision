"""Risk-aware local trajectory planner (20 Hz).

Sampling-based optimiser over a fan of double-integrator motion primitives.
Each candidate is scored with the cost terms from the design spec:

* hard collision against the ESDF (robot radius + depth-uncertainty inflation)
* soft clearance to static obstacles
* CVaR of clearance shortfall against tracked agents, over sampled
  predicted motions (worst alpha-fraction)
* semantic cost (wires, people, glass, water)
* flying into unknown space faster than the speed cap allows
* progress to goal, smoothness w.r.t. the previous command
* a terminal check: the trajectory end must be stoppable in known free space

The production version refines the winner with a B-spline/MINCO gradient
optimiser; the primitive search alone already gives a feasible, safe plan and
is the fallback when that optimiser fails.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..mapping.material_map import hazard_distance

from ..core.config import PlannerConfig
from ..core.types import Track, Trajectory, VULNERABLE_CLASSES
from ..mapping.voxel_map import VoxelMap
from .speed_governor import stopping_distance


@dataclass
class PlannerInput:
    position: np.ndarray
    velocity: np.ndarray
    goal: np.ndarray
    speed_cap: float
    tracks: list[Track]
    prev_velocity_cmd: np.ndarray | None = None
    depth_sigma: float = 0.2        # typical forward depth 1-sigma (m)
    # metres-to-goal along the global route (GlobalPlanner.cost_to_go); when
    # given, progress is measured along the route instead of straight-line
    cost_to_go: Optional[Callable[[np.ndarray], np.ndarray]] = None
    final_goal: np.ndarray | None = None
    route: list[np.ndarray] | None = None   # global route (world points) for curved primitives
    # material hazards (x, y, z, extra clearance): people, metal. Keep `extra` more room from these.
    hazards: np.ndarray | None = None


class LocalPlanner:
    def __init__(self, cfg: PlannerConfig, robot_radius: float = 0.4, a_max: float = 4.0,
                 latency: float = 0.1, seed: int = 0):
        self.cfg = cfg
        self.radius = robot_radius
        self.a_max = a_max
        self.latency = latency
        self.rng = np.random.default_rng(seed)
        self.last_best: Trajectory | None = None
        self.n_agent_samples = 16
        # Hard clearance floor. Set by the pipeline to the safety filter's
        # minimum distance plus a buffer: a plan the CBF filter would refuse
        # to execute must never be selected, or the vehicle deadlocks at the
        # filter boundary.
        self.hard_clearance: float | None = None
        self.switch_margin_abs = 5.0      # plan-switch hysteresis (cost units)
        self.switch_margin_rel = 0.2

    # ------------------------------------------------------------ primitives
    def _rollout_route(self, p0: np.ndarray, v0: np.ndarray, route: np.ndarray, speed: float,
                       lookahead: float = 1.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure-pursuit rollout along the global route: at every step the
        target velocity points at the route point `lookahead` metres beyond
        the closest one. Gives curved primitives through gaps that straight
        primitives cannot represent."""
        n = int(round(self.cfg.horizon / self.cfg.dt))
        P = np.zeros((n, 3))
        V = np.zeros((n, 3))
        p, v = p0.copy(), v0.copy()
        seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        v_t = np.zeros(3)
        for k in range(n):
            i = int(np.argmin(np.linalg.norm(route[:, :2] - p[:2], axis=1)))
            j = int(np.searchsorted(cum, cum[i] + lookahead))
            tgt = route[min(j, len(route) - 1)]
            d = tgt - p
            nd = np.linalg.norm(d)
            v_t = speed * d / nd if nd > 1e-3 else np.zeros(3)
            a = (v_t - v) / self.cfg.dt
            na = np.linalg.norm(a)
            if na > self.a_max:
                a *= self.a_max / na
            v = v + a * self.cfg.dt
            p = p + v * self.cfg.dt
            P[k], V[k] = p, v
        return P, V, (V[0] if n else v_t)

    def _rollout(self, p0: np.ndarray, v0: np.ndarray, v_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = int(round(self.cfg.horizon / self.cfg.dt))
        P = np.zeros((n, 3))
        V = np.zeros((n, 3))
        p, v = p0.copy(), v0.copy()
        for k in range(n):
            dv = v_target - v
            a = dv / self.cfg.dt
            na = np.linalg.norm(a)
            if na > self.a_max:
                a *= self.a_max / na
            v = v + a * self.cfg.dt
            p = p + v * self.cfg.dt
            P[k], V[k] = p, v
        return P, V

    def candidate_velocities(self, inp: PlannerInput) -> list[tuple[np.ndarray, str]]:
        to_goal = inp.goal - inp.position
        dist = np.linalg.norm(to_goal)
        heading = np.arctan2(to_goal[1], to_goal[0]) if dist > 1e-6 else 0.0
        climb = np.arctan2(to_goal[2], np.linalg.norm(to_goal[:2]) + 1e-6)
        cands = [(np.zeros(3), "stop")]
        yaws = np.deg2rad([0, -15, 15, -35, 35, -60, 60, -90, 90])
        pitches = np.deg2rad([0, -15, 15])
        # slow down near the FINAL goal: v <= sqrt(2 a d), d along the route
        if inp.cost_to_go is not None:
            remaining = float(inp.cost_to_go(inp.position[None])[0])
        else:
            fg = inp.final_goal if inp.final_goal is not None else inp.goal
            remaining = float(np.linalg.norm(fg - inp.position))
        remaining = min(remaining, 1e3)
        v_goal = min(inp.speed_cap, np.sqrt(2 * self.a_max * 0.5 * remaining))
        speeds = sorted({v_goal, 0.6 * v_goal, 0.3 * v_goal})
        for s in speeds:
            if s < 0.05:
                continue
            for dy in yaws:
                for dp in pitches:
                    yaw, pitch = heading + dy, np.clip(climb + dp, -0.6, 0.6)
                    d = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
                    cands.append((s * d, f"v{s:.1f}_y{np.rad2deg(dy):.0f}_p{np.rad2deg(dp):.0f}"))
        # escape set: slow creep in every horizontal direction (incl. backing
        # out) so the vehicle can leave a pocket where all fast forward
        # primitives are blocked; these only win when nothing better exists
        creep = min(1.0, inp.speed_cap)
        if creep > 0.05:
            for yaw in np.deg2rad(np.arange(0, 360, 30)):
                d = np.array([np.cos(heading + yaw), np.sin(heading + yaw), 0.0])
                cands.append((creep * d, f"creep_y{np.rad2deg(yaw):.0f}"))
            cands.append((np.array([0.0, 0.0, creep]), "creep_up"))
        if inp.prev_velocity_cmd is not None:
            cands.append((inp.prev_velocity_cmd.copy(), "keep"))
        return cands

    # ----------------------------------------------------------------- costs
    def _agent_cvar(self, P: np.ndarray, tracks: list[Track]) -> float:
        """CVaR_alpha of clearance shortfall over sampled agent motions."""
        if not tracks:
            return 0.0
        n = len(P)
        t = (np.arange(1, n + 1) * self.cfg.dt)[:, None]
        total = 0.0
        for tr in tracks:
            clearance = (self.cfg.clearance_people if tr.cls in VULNERABLE_CLASSES
                         else self.cfg.clearance_static) + float(np.max(tr.size)) / 2 + self.radius
            vel_cov = tr.cov[3:, 3:] + np.eye(3) * 1e-6
            pos_cov = tr.cov[:3, :3] + np.eye(3) * 1e-6
            vs = self.rng.multivariate_normal(tr.velocity, vel_cov, self.n_agent_samples)
            ps = self.rng.multivariate_normal(tr.position, pos_cov, self.n_agent_samples)
            shortfalls = []
            for p_i, v_i in zip(ps, vs):
                path = p_i[None] + v_i[None] * t
                d = np.linalg.norm(P - path, axis=1).min()
                shortfalls.append(max(0.0, clearance - d))
            shortfalls = np.sort(shortfalls)[::-1]
            k = max(1, int(np.ceil(self.cfg.cvar_alpha * len(shortfalls))))
            total += float(np.mean(shortfalls[:k]))
        return total

    def evaluate(self, P: np.ndarray, V: np.ndarray, v_target: np.ndarray, label: str,
                 inp: PlannerInput, vmap: VoxelMap) -> Trajectory:
        traj = Trajectory(0.0, self.cfg.dt, P, V, label=label)
        inflate = self.radius + self.cfg.sigma_k * inp.depth_sigma
        if self.hard_clearance is not None:
            inflate = max(inflate, self.hard_clearance)
        dist = vmap.distance(P)
        if inp.hazards is not None and len(inp.hazards):
            dist = np.minimum(dist, hazard_distance(P, inp.hazards))
        # already inside the clearance (pushed there by a bird escape, a gust, a late detection):
        # allow paths that do not get closer than now, so the vehicle can climb / back out
        d0 = float(vmap.distance(inp.position[None])[0])
        if inp.hazards is not None and len(inp.hazards):
            d0 = min(d0, float(hazard_distance(inp.position[None], inp.hazards)[0]))
        inflate = min(inflate, max(d0 - 0.05, 0.0)) if d0 < inflate else inflate
        if np.any(dist < inflate):
            traj.feasible, traj.cost = False, float("inf")
            return traj
        cost = 0.0
        cost += self.cfg.w_clearance * float(np.sum(np.maximum(0.0, self.cfg.clearance_static + inflate - dist) ** 2))
        # unknown space: penalise flying through it faster than half the cap
        # (the governor already sizes the cap to the reliable sensing range)
        known = vmap.is_known(P)
        speed = np.linalg.norm(V, axis=1)
        cost += self.cfg.w_unknown * float(np.sum((~known) * np.maximum(0.0, speed - 0.5 * inp.speed_cap)))
        cost += self.cfg.w_semantic * float(np.sum(vmap.semantic(P)))
        agent = self._agent_cvar(P, inp.tracks)
        if agent > 0.5:   # predicted intrusion inside the hard clearance
            traj.feasible, traj.cost = False, float("inf")
            return traj
        cost += self.cfg.w_collision * agent
        # terminal stoppability: the braking path from the trajectory end must
        # not run into a mapped obstacle (unknown space is handled above)
        v_end = V[-1]
        s_end = np.linalg.norm(v_end)
        if s_end > 0.05:
            d_stop = stopping_distance(s_end, self.a_max, self.latency)
            stop_pts = P[-1] + np.outer(np.linspace(0, 1, 6), v_end / s_end * d_stop)
            if np.any(vmap.distance(stop_pts) < inflate):
                cost += 50.0 * s_end
        if inp.cost_to_go is not None:
            c0, c1 = inp.cost_to_go(np.stack([inp.position, P[-1]]))
            progress = float(np.clip(c0 - c1, -50.0, 50.0))
        else:
            progress = np.linalg.norm(inp.goal - inp.position) - np.linalg.norm(inp.goal - P[-1])
        cost -= self.cfg.w_goal * 10.0 * progress
        if inp.prev_velocity_cmd is not None:
            cost += self.cfg.w_smooth * float(np.sum((v_target - inp.prev_velocity_cmd) ** 2))
        traj.cost, traj.feasible = cost, True
        return traj

    def plan(self, inp: PlannerInput, vmap: VoxelMap, t_now: float = 0.0) -> Trajectory:
        feasible: list[Trajectory] = []

        def consider(tr: Trajectory, target: np.ndarray) -> None:
            tr.t0 = t_now
            tr.meta_target = target  # type: ignore[attr-defined]
            if tr.feasible:
                feasible.append(tr)

        if inp.route is not None and len(inp.route) >= 2:
            route = np.asarray(inp.route, float)
            route[:, 2] = np.where(np.isfinite(route[:, 2]), route[:, 2], inp.position[2])
            for s in sorted({inp.speed_cap, 0.6 * inp.speed_cap, 0.3 * inp.speed_cap,
                             min(1.0, inp.speed_cap)}):
                if s < 0.05:
                    continue
                P, V, v_first = self._rollout_route(inp.position, inp.velocity, route, s)
                consider(self.evaluate(P, V, v_first, f"route_v{s:.1f}", inp, vmap), v_first)
        for v_t, label in self.candidate_velocities(inp):
            if np.linalg.norm(v_t) > inp.speed_cap + 1e-6:
                v_t = v_t / np.linalg.norm(v_t) * inp.speed_cap
            P, V = self._rollout(inp.position, inp.velocity, v_t)
            consider(self.evaluate(P, V, v_t, label, inp, vmap), v_t)

        if not feasible:
            # nothing safe found: brake (the reactive layer will take over)
            P, V = self._rollout(inp.position, inp.velocity, np.zeros(3))
            best = Trajectory(t_now, self.cfg.dt, P, V, cost=float("inf"), feasible=False, label="emergency_stop")
            best.meta_target = np.zeros(3)  # type: ignore[attr-defined]
            self.last_best = best
            return best

        best = min(feasible, key=lambda t: t.cost)
        # Hysteresis: keep the previous plan family while it is still
        # feasible and nearly as good. Without this the choice can flip
        # between near-equal options each replan; each flip reverses the
        # commanded heading and the vehicle dithers in place.
        prev = self.last_best.label if self.last_best is not None else None
        if prev is not None and prev != best.label and prev != "emergency_stop":
            same = [t for t in feasible if t.label == prev]
            if same:
                margin = max(self.switch_margin_abs, self.switch_margin_rel * abs(best.cost))
                if same[0].cost <= best.cost + margin:
                    best = same[0]
        self.last_best = best
        return best
