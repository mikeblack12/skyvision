"""Control-barrier-function safety filter on velocity commands (100 Hz).

Runs on the latest RAW stereo depth points (world frame), independent of the
map and the planner, so a planner or learned-policy fault cannot disable
obstacle braking. For each nearby obstacle point o with distance d and unit
normal n = (p - o)/d, the barrier h = d - d_min must stay non-negative. The
approach speed toward o is limited to what still allows braking:

    -n . u  <=  min( gamma * h,  sqrt(2 a_max h) )

Geofence half-planes (from safety.geofence) are added as extra constraints.
The filter returns the command closest to the nominal one that satisfies all
constraints, solved exactly with Hildreth's dual coordinate ascent (small,
dependency-free, deterministic run time).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import VelocityCommand


@dataclass
class HalfPlane:
    """Constraint a . u <= b on the velocity command."""
    a: np.ndarray
    b: float
    tag: str = ""


def solve_qp_projection(u_nom: np.ndarray, cons: list[HalfPlane], iters: int = 200,
                        tol: float = 1e-7) -> tuple[np.ndarray, bool]:
    """min ||u - u_nom||^2 s.t. a_i . u <= b_i  (Hildreth's method).
    Returns (u, converged)."""
    if not cons:
        return u_nom.copy(), True
    A = np.array([c.a for c in cons])
    b = np.array([c.b for c in cons])
    lam = np.zeros(len(cons))
    u = u_nom.copy()
    AA = np.einsum("ij,ij->i", A, A) + 1e-12
    for _ in range(iters):
        max_change = 0.0
        for i in range(len(cons)):
            viol = A[i] @ u - b[i]
            new = max(0.0, lam[i] + viol / AA[i])
            delta = new - lam[i]
            if delta != 0.0:
                u = u - delta * A[i]
                lam[i] = new
                max_change = max(max_change, abs(delta))
        if max_change < tol:
            return u, True
    return u, bool(np.all(A @ u - b <= 1e-4))


class CBFSafetyFilter:
    def __init__(self, robot_radius: float = 0.4, margin: float = 0.6, gamma: float = 1.5,
                 a_max: float = 6.0, max_points: int = 64, influence_range: float = 8.0,
                 voxel: float = 0.25):
        self.d_min = robot_radius + margin
        self.gamma = gamma
        self.a_max = a_max
        self.max_points = max_points
        self.influence = influence_range
        self.voxel = voxel
        self.last_active = False
        self.last_min_h = float("inf")

    def obstacle_constraints(self, position: np.ndarray, points: np.ndarray,
                             extra_margin: np.ndarray | None = None) -> list[HalfPlane]:
        """`extra_margin` (per point, m) widens the barrier for hazard
        materials (people, metal); the base margin is never reduced."""
        if points is None or len(points) == 0:
            return []
        rel = position[None] - points
        d = np.linalg.norm(rel, axis=1)
        ex = np.zeros(len(points)) if extra_margin is None else np.maximum(np.asarray(extra_margin, float), 0.0)
        near = d - ex < self.influence
        if not np.any(near):
            return []
        pts, rel, d, ex = points[near], rel[near], d[near], ex[near]
        # voxel-downsample, keeping the most constraining point per voxel
        de = d - ex
        keys = np.floor(pts / self.voxel).astype(np.int64)
        order = np.argsort(de)
        _, first = np.unique(keys[order], axis=0, return_index=True)
        sel = order[first]
        sel = sel[np.argsort(de[sel])][: self.max_points]
        cons = []
        self.last_min_h = float(np.min(de[sel]) - self.d_min) if len(sel) else float("inf")
        for i in sel:
            n = rel[i] / max(d[i], 1e-6)
            h = d[i] - self.d_min - ex[i]
            if h <= 0:
                # already inside the margin: forbid any further approach and
                # require a small retreat
                cons.append(HalfPlane(-n, -0.2, "obstacle_inside"))
                continue
            limit = min(self.gamma * h, np.sqrt(2 * self.a_max * h))
            cons.append(HalfPlane(-n, limit, "obstacle"))
        return cons

    def filter(self, cmd: VelocityCommand, position: np.ndarray, obstacle_points: np.ndarray,
               extra: list[HalfPlane] | None = None, speed_cap: float | None = None,
               extra_margin: np.ndarray | None = None) -> VelocityCommand:
        u_nom = cmd.velocity.copy()
        if speed_cap is not None:
            s = np.linalg.norm(u_nom)
            if s > speed_cap:
                u_nom *= speed_cap / s
        cons = self.obstacle_constraints(position, obstacle_points, extra_margin) + list(extra or [])
        u, ok = solve_qp_projection(u_nom, cons)
        if not ok:
            u = np.zeros(3)   # infeasible constraint set: brake
        out = cmd.copy()
        out.velocity = u
        self.last_active = bool(np.linalg.norm(u - cmd.velocity) > 1e-3)
        if self.last_active:
            out.source = cmd.source + "+cbf"
        return out
