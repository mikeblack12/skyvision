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


def _active_set_projection(u0: np.ndarray, A: np.ndarray, b: np.ndarray, max_iter: int = 15):
    """Projection of u0 onto {u : A u <= b} by a simple dual active-set
    iteration: add the most violated constraint, project onto the active
    hyperplanes, drop constraints with negative multipliers. When it ends
    with every constraint satisfied and every multiplier >= 0 the result is
    exactly optimal (KKT). Returns None when it cannot finish cleanly
    (degenerate or cycling); the caller then uses an exact fallback."""
    W: list[int] = []
    u = u0.copy()
    for _ in range(max_iter):
        viol = A @ u - b
        j = int(np.argmax(viol))
        if viol[j] <= 1e-9:
            return u
        if j in W or len(W) >= A.shape[1]:
            return None
        W.append(j)
        while True:
            Aw = A[W]
            try:
                lam = np.linalg.solve(Aw @ Aw.T, Aw @ u0 - b[W])
            except np.linalg.LinAlgError:
                return None
            if np.all(lam >= -1e-12):
                u = u0 - Aw.T @ lam
                break
            W.pop(int(np.argmin(lam)))
            if not W:
                u = u0.copy()
                break
    return None


_TRIPLES: dict = {}


def _triples(m: int):
    if m not in _TRIPLES:
        t = np.array([(x, y, z) for x in range(m) for y in range(x + 1, m) for z in range(y + 1, m)]).T
        _TRIPLES[m] = (t[0], t[1], t[2])
    return _TRIPLES[m]


def _enum_projection(u0: np.ndarray, A: np.ndarray, b: np.ndarray, tol: float = 1e-7):
    """Exact projection of u0 onto {u : A u <= b} in 3-D, vectorised.

    The projection lies on a face of the polyhedron defined by at most three
    active constraints, so it is the closest FEASIBLE point among the
    projections onto every plane, every pair and every triple of planes.
    Batched in numpy this is a fixed, short run time (about 1 ms for 32
    constraints), unlike an iterative solver whose worst case is long.
    Returns None if no candidate is feasible (infeasible constraint set)."""
    m = len(b)
    r = A @ u0 - b
    cands = [u0[None], u0[None] - (r / np.einsum("ij,ij->i", A, A))[:, None] * A]   # u0 itself, single planes
    if m >= 2:
        i, j = np.triu_indices(m, 1)
        Ai = np.stack([A[i], A[j]], 1)                                    # (P,2,3)
        G = Ai @ Ai.transpose(0, 2, 1)
        det = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] ** 2
        ok = det > 1e-10
        rr = np.stack([r[i], r[j]], 1)[ok]
        Gi = G[ok]
        inv = np.stack([np.stack([Gi[:, 1, 1], -Gi[:, 0, 1]], 1), np.stack([-Gi[:, 1, 0], Gi[:, 0, 0]], 1)], 1) \
            / det[ok][:, None, None]
        lam = (inv @ rr[..., None])[..., 0]
        cands.append(u0[None] - np.einsum("pk,pkd->pd", lam, Ai[ok]))
    if m >= 3:
        i, j, k = _triples(m)
        At = np.stack([A[i], A[j], A[k]], 1)                              # (T,3,3): full rank -> unique point
        bt = np.stack([b[i], b[j], b[k]], 1)
        det = np.linalg.det(At)
        ok = np.abs(det) > 1e-9
        if np.any(ok):
            cands.append(np.linalg.solve(At[ok], bt[ok][..., None])[..., 0])
    U = np.vstack(cands)
    feas = np.all(U @ A.T <= b[None] + tol, axis=1)
    if not np.any(feas):
        return None
    Uf = U[feas]
    return Uf[int(np.argmin(np.sum((Uf - u0[None]) ** 2, axis=1)))]


def solve_qp_projection(u_nom: np.ndarray, cons: list[HalfPlane], iters: int = 200,
                        tol: float = 1e-7) -> tuple[np.ndarray, bool]:
    """min ||u - u_nom||^2 s.t. a_i . u <= b_i  (Hildreth's method).
    Returns (u, converged)."""
    if not cons:
        return u_nom.copy(), True
    A = np.array([c.a for c in cons])
    b = np.array([c.b for c in cons])
    if np.all(A @ u_nom <= b + 1e-9):          # the common case: nothing to correct
        return u_nom.copy(), True
    # 1) dual active set: exact (KKT) and ~0.1 ms when it terminates, which is most of the time
    u_as = _active_set_projection(u_nom, A, b)
    if u_as is not None:
        return u_as, True
    # 2) exact enumeration of faces: bounded time in 3-D; 3) Hildreth as the general fallback
    if A.shape[1] == 3 and len(b) <= 40:
        u_ex = _enum_projection(u_nom, A, b)
        if u_ex is not None:
            return u_ex, True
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
                 a_max: float = 6.0, max_points: int = 32, influence_range: float = 8.0,
                 voxel: float = 0.25, az_bin_deg: float = 15.0, el_bins: int = 6):
        self.d_min = robot_radius + margin
        self.gamma = gamma
        self.a_max = a_max
        self.max_points = max_points
        self.influence = influence_range
        self.voxel = voxel
        self.az_bin = np.deg2rad(az_bin_deg)
        self.el_bins = el_bins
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
        # keep the most constraining point per DIRECTION bin (15 deg azimuth x 30 deg
        # elevation): constraints from one trunk are near-parallel and add nothing,
        # while a thin set over all directions keeps the QP small and fast
        de = d - ex
        u = -rel / np.maximum(d, 1e-6)[:, None]                      # robot -> point
        az = np.floor((np.arctan2(u[:, 1], u[:, 0]) + np.pi) / self.az_bin).astype(np.int64)
        el = np.clip(((np.arcsin(np.clip(u[:, 2], -1, 1)) + np.pi / 2) / np.pi * self.el_bins).astype(np.int64),
                     0, self.el_bins - 1)
        keys = az * self.el_bins + el
        order = np.argsort(de)
        _, first = np.unique(keys[order], return_index=True)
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
