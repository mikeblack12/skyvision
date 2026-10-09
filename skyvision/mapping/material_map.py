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

from ..perception.materials import EXTRA, MATERIALS, MaterialClassifier
from ..perception.thermal_patterns import ThermalContext, ThermalObjects, thermal_veto

TTL = np.array([m.ttl_s for m in MATERIALS])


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
    _last_solve: float = -1e9
    _cells: dict = field(default_factory=dict)   # key -> [loglik_sum(C), weight, point(3), last_seen, extra, P]

    def _keys(self, pts: np.ndarray) -> np.ndarray:
        return np.floor(pts / self.cell).astype(np.int64)

    def update(self, stamp: float, points: np.ndarray, posterior: np.ndarray,
               thermal: tuple | None = None) -> np.ndarray:
        """Add this frame's evidence; returns the per-point extra clearance
        (from each point's CELL decision, not the single pixel).
        `thermal` = (y, sigma, I, env) per point enables temperature patterns."""
        n = len(points)
        extra = np.zeros(n)
        if n == 0:
            return extra
        ground_pt = np.zeros(n, bool) if self.ground_z is None else points[:, 2] < self.ground_z + self.ground_band
        obj_ll = None
        if self.patterns is not None and thermal is not None:
            y, sg, I, env = thermal
            keep = ~ground_pt & np.isfinite(y)
            self.patterns.add(stamp, points[keep], y[keep], sg[keep], I[keep], env[keep])
            if stamp - self._last_solve >= self.solve_period:
                self.patterns.prune(stamp)
                self.patterns.solve(self.context.regime)
                self._last_solve = stamp
        keys = self._keys(points)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        C = posterior.shape[1]
        logprior = np.log(self.classifier.priors)
        loglik = np.log(np.clip(posterior, 1e-12, 1.0)) - logprior[None]   # posterior -> likelihood (up to a constant)
        psum = np.zeros((len(uniq), C))
        np.add.at(psum, inv, loglik)
        cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
        cost = self.classifier.cost_matrix()
        cell_extra = np.zeros(len(uniq))
        if self.patterns is not None:
            obj_ll = self.patterns.object_loglik(uniq[:, :2])
        for u, k in enumerate(map(tuple, uniq)):
            rec = self._cells.get(k)
            if rec is None:
                rec = [np.zeros(C), 0.0, (np.array(k) + 0.5) * self.cell, stamp, 0.0, None]
                self._cells[k] = rec
            rec[0] = rec[0] * self.decay + psum[u]
            rec[1] = rec[1] * self.decay + cnt[u]
            rec[3] = stamp
            in_ground = self.ground_z is not None and rec[2][2] < self.ground_z + self.ground_band + self.cell / 2
            has_obj = obj_ll is not None and not in_ground and bool(np.any(obj_ll[u] != 0))
            P = self._post(rec, obj_ll[u] if has_obj else None)
            rec[5] = P
            rec[4] = self._decide(P, cost)
            if has_obj:
                rec[4] = max(rec[4], thermal_veto(obj_ll[u], self.classifier.priors))
            if in_ground:
                rec[4] = 0.0
            cell_extra[u] = rec[4]
        extra = cell_extra[inv]
        if self.ground_z is not None:
            extra[points[:, 2] < self.ground_z + self.ground_band] = 0.0
        return extra

    def _post(self, rec, extra_ll: np.ndarray | None = None) -> np.ndarray:
        w = min(rec[1], self.n_eff) / max(rec[1], 1e-9)
        z = np.log(self.classifier.priors) + w * rec[0]
        if extra_ll is not None:
            z = z + extra_ll
        z -= z.max()
        p = np.exp(z)
        return p / p.sum()

    def _decide(self, P: np.ndarray, cost: np.ndarray) -> float:
        c = int(np.argmin(P @ cost))
        if P.max() < self.classifier.confirm_prob:
            return float(np.max(np.where(P >= self.classifier.plausible_prob, EXTRA, 0.0)))
        return float(EXTRA[c])

    def prune(self, stamp: float) -> None:
        dead = []
        for k, rec in self._cells.items():
            P = rec[5] if rec[5] is not None else self._post(rec)
            ttl = float(TTL[int(np.argmax(P))])
            if stamp - rec[3] > ttl:
                dead.append(k)
        for k in dead:
            del self._cells[k]

    def hazards(self, stamp: float | None = None) -> np.ndarray:
        """(N,4): cell centre xyz and extra clearance, for cells needing extra room."""
        rows = [(*rec[2], rec[4]) for rec in self._cells.values() if rec[4] > 0]
        return np.array(rows, float).reshape(-1, 4)

    def label_counts(self) -> dict:
        out: dict = {}
        for rec in self._cells.values():
            P = rec[5] if rec[5] is not None else self._post(rec)
            name = MATERIALS[int(np.argmax(P))].name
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
