"""Material evidence per 0.5 m cell, accumulated over frames (the sorter's
second look).

Each depth return carries a class posterior from the spectral classifier.
A cell combines the evidence of all returns it receives (sum of
log-likelihoods), tempered to at most `n_eff` independent looks because
pixels of one surface are correlated. So one noisy pixel cannot set a 2 m
margin on its own, a small hazard probability that keeps NOT growing fades
away, and a cell seen again closer (less haze, more NIR light) sharpens. The cell's decision uses the same expected-cost rule as the
classifier. Hazard cells (extra clearance > 0) are kept for the material's
time-to-live after they were last seen and handed to the planner, so a pole
or a person that leaves the camera view is still respected.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..perception.materials import EXTRA, INDEX, MATERIALS, MaterialClassifier
from ..perception.thermal_patterns import ThermalContext, ThermalObjects, thermal_veto

TTL = np.array([m.ttl_s for m in MATERIALS])
INDEX_WARM = INDEX["warm_body"]


@dataclass
class MaterialMap:
    classifier: MaterialClassifier
    cell: float = 0.5
    ground_z: float | None = None      # returns within `ground_band` of this are treated as ground (no extra)
    ground_band: float = 0.3
    decay: float = 0.9                 # weight of older evidence per update of the same cell
    n_eff: float = 4.0                 # at most this many independent looks per cell
    # temperature patterns (optional): object-level thermal evidence, see perception.thermal_patterns.
    # When set, the per-pixel posterior passed to update() must NOT include the thermal channel.
    patterns: ThermalObjects | None = None
    context: ThermalContext | None = None
    solve_period: float = 0.25
    veto_threshold: float = 0.5
    _last_solve: float = -1e9

    # cell storage: a key -> row index plus dense arrays, so every per-frame update is vectorised
    def __post_init__(self):
        C = len(MATERIALS)
        self._index: dict = {}
        self._L = np.zeros((64, C))        # tempered log-likelihood sums
        self._W = np.zeros(64)             # evidence weight
        self._pt = np.zeros((64, 3))       # cell centre
        self._last = np.zeros(64)          # last seen
        self._extra = np.zeros(64)         # decided extra clearance
        self._P = np.full((64, C), 1.0 / C)
        self._n = 0
        self._logprior = np.log(self.classifier.priors)
        self._cost = self.classifier.cost_matrix()

    def _keys(self, pts: np.ndarray) -> np.ndarray:
        return np.floor(pts / self.cell).astype(np.int64)

    def _grow(self, need: int) -> None:
        cap = len(self._W)
        if need <= cap:
            return
        new = max(need, 2 * cap)
        for name in ("_L", "_pt", "_P"):
            a = getattr(self, name)
            b = np.zeros((new, a.shape[1]))
            b[:cap] = a
            setattr(self, name, b)
        for name in ("_W", "_last", "_extra"):
            a = getattr(self, name)
            b = np.zeros(new)
            b[:cap] = a
            setattr(self, name, b)

    def _rows_for(self, uniq: np.ndarray, stamp: float) -> np.ndarray:
        rows = np.empty(len(uniq), dtype=np.int64)
        fresh = []
        for i, k in enumerate(map(tuple, uniq)):
            r = self._index.get(k)
            if r is None:
                r = self._n + len(fresh)
                self._index[k] = r
                fresh.append((i, r))
            rows[i] = r
        if fresh:
            self._grow(self._n + len(fresh))
            fi = np.array([f[0] for f in fresh])
            fr = np.array([f[1] for f in fresh])
            self._L[fr] = 0.0
            self._W[fr] = 0.0
            self._pt[fr] = (uniq[fi] + 0.5) * self.cell
            self._P[fr] = 1.0 / self._P.shape[1]
            self._extra[fr] = 0.0
            self._n += len(fresh)
        return rows

    def decide(self, P: np.ndarray) -> np.ndarray:
        """Extra clearance for (N, C) posteriors: expected-cost class, or for an
        unsure cell the largest clearance among its plausible materials."""
        ex = EXTRA[np.argmin(P @ self._cost, axis=1)]
        unsure = P.max(1) < self.classifier.confirm_prob
        if np.any(unsure):
            ex = ex.copy()
            ex[unsure] = np.max(np.where(P[unsure] >= self.classifier.plausible_prob, EXTRA[None], 0.0), axis=1)
        return ex

    def update(self, stamp: float, points: np.ndarray, posterior: np.ndarray,
               thermal: tuple | None = None) -> np.ndarray:
        """Add this frame's evidence; returns the per-point extra clearance
        (from each point's CELL decision, not the single pixel).
        `thermal` = (y, sigma, I, env) per point enables temperature patterns."""
        n = len(points)
        if n == 0:
            return np.zeros(0)
        ground_pt = np.zeros(n, bool) if self.ground_z is None else points[:, 2] < self.ground_z + self.ground_band
        if self.patterns is not None and thermal is not None:
            y, sg, I, env = thermal
            keep = ~ground_pt & np.isfinite(y)
            self.patterns.add(stamp, points[keep], y[keep], sg[keep], I[keep], env[keep])
            if stamp - self._last_solve >= self.solve_period:
                self.patterns.prune(stamp)
                self.patterns.solve(self.context.regime)
                self._last_solve = stamp
        uniq, inv = np.unique(self._keys(points), axis=0, return_inverse=True)
        inv = inv.ravel()
        C = posterior.shape[1]
        loglik = np.log(np.clip(posterior, 1e-12, 1.0)) - self._logprior[None]   # posterior -> likelihood
        psum = np.zeros((len(uniq), C))
        np.add.at(psum, inv, loglik)
        cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
        rows = self._rows_for(uniq, stamp)
        self._L[rows] = self._L[rows] * self.decay + psum
        self._W[rows] = self._W[rows] * self.decay + cnt
        self._last[rows] = stamp
        w = np.minimum(self._W[rows], self.n_eff) / np.maximum(self._W[rows], 1e-9)
        z = self._logprior[None] + w[:, None] * self._L[rows]
        in_ground = (self._pt[rows, 2] < self.ground_z + self.ground_band + self.cell / 2) \
            if self.ground_z is not None else np.zeros(len(rows), bool)
        has_obj = np.zeros(len(rows), bool)
        if self.patterns is not None:
            obj_ll = self.patterns.object_loglik(uniq[:, :2])
            has_obj = ~in_ground & np.any(obj_ll != 0, axis=1)
            z[has_obj] += obj_ll[has_obj]
        z -= z.max(1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(1, keepdims=True)
        self._P[rows] = P
        ex = self.decide(P)
        if np.any(has_obj):        # thermal veto: a warm body by temperature pattern alone keeps its clearance
            zt = obj_ll[has_obj] + self._logprior[None]
            pt = np.exp(zt - zt.max(1, keepdims=True))
            pt /= pt.sum(1, keepdims=True)
            iw = INDEX_WARM
            veto = pt[:, iw] >= self.veto_threshold
            ex_h = ex[has_obj]
            ex_h[veto] = np.maximum(ex_h[veto], EXTRA[iw])
            ex[has_obj] = ex_h
        ex[in_ground] = 0.0
        self._extra[rows] = ex
        extra = ex[inv]
        extra[ground_pt] = 0.0
        return extra

    def prune(self, stamp: float) -> None:
        n = self._n
        if n == 0:
            return
        ttl = TTL[np.argmax(self._P[:n], axis=1)]
        alive = (stamp - self._last[:n]) <= ttl
        if alive.all():
            return
        keep = np.flatnonzero(alive)
        remap = -np.ones(n, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        for name in ("_L", "_pt", "_P", "_W", "_last", "_extra"):
            a = getattr(self, name)
            a[:len(keep)] = a[keep]
        self._index = {k: int(remap[r]) for k, r in self._index.items() if remap[r] >= 0}
        self._n = len(keep)

    def hazards(self, stamp: float | None = None) -> np.ndarray:
        """(N,4): cell centre xyz and extra clearance, for cells needing extra room."""
        n = self._n
        sel = self._extra[:n] > 0
        return np.c_[self._pt[:n][sel], self._extra[:n][sel]]

    def cells(self):
        """(centre xyz, extra clearance, posterior) of every live cell."""
        n = self._n
        return [(self._pt[i], float(self._extra[i]), self._P[i]) for i in range(n)]

    def label_counts(self) -> dict:
        out: dict = {}
        for i in np.argmax(self._P[:self._n], axis=1):
            name = MATERIALS[int(i)].name
            out[name] = out.get(name, 0) + 1
        return out


def hazard_distance(P: np.ndarray, hazards: np.ndarray) -> np.ndarray:
    """For each point: min over hazards of (distance - extra clearance).
    Compare against the normal hard clearance. +inf when there are none."""
    P = np.asarray(P, float).reshape(-1, 3)
    if hazards is None or len(hazards) == 0:
        return np.full(len(P), np.inf)
    d = np.linalg.norm(P[:, None, :] - hazards[None, :, :3], axis=2) - hazards[None, :, 3]
    return d.min(1)
