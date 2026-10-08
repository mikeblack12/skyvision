"""3D multi-object tracker.

Constant-velocity Kalman filter per object, Hungarian assignment with
Mahalanobis gating, class-consistent association, and track management
(tentative -> confirmed -> deleted). The planner consumes confirmed tracks
and their predicted paths with covariance.

Upgrade path: replace the single CV model with an IMM (constant velocity +
coordinated turn) inside `_predict` / `_update`; the interface is unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from ..core.types import Detection3D, Track


class Tracker3D:
    def __init__(self, process_accel_std: float = 2.0, meas_std: float = 0.4,
                 gate_prob: float = 0.997, confirm_hits: int = 3, max_misses: int = 6):
        self.q = process_accel_std
        self.r = meas_std
        self.gate = chi2.ppf(gate_prob, df=3)
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.tracks: list[Track] = []
        self._next_id = 1
        self._stamp: float | None = None
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])

    # ---------------------------------------------------------------- model
    def _F_Q(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        G = np.vstack([np.eye(3) * 0.5 * dt * dt, np.eye(3) * dt])
        Q = G @ G.T * self.q ** 2
        return F, Q

    def _predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F, Q = self._F_Q(dt)
        for t in self.tracks:
            t.mean = F @ t.mean
            t.cov = F @ t.cov @ F.T + Q

    def _meas_cov(self, det: Detection3D, ego_pos: np.ndarray | None) -> np.ndarray:
        # depth error grows with range; inflate measurement noise accordingly
        rng = 5.0 if ego_pos is None else float(np.linalg.norm(det.center - ego_pos))
        s = self.r * max(1.0, rng / 10.0)
        return np.eye(3) * s * s

    # --------------------------------------------------------------- update
    def update(self, detections: list[Detection3D], stamp: float,
               ego_pos: np.ndarray | None = None) -> list[Track]:
        dt = 0.0 if self._stamp is None else stamp - self._stamp
        self._stamp = stamp
        self._predict(dt)

        n_t, n_d = len(self.tracks), len(detections)
        assigned_t, assigned_d = set(), set()
        if n_t and n_d:
            cost = np.full((n_t, n_d), 1e6)
            for i, t in enumerate(self.tracks):
                for j, d in enumerate(detections):
                    if d.cls != t.cls:
                        continue
                    S = self.H @ t.cov @ self.H.T + self._meas_cov(d, ego_pos)
                    y = d.center - self.H @ t.mean
                    m2 = float(y @ np.linalg.solve(S, y))
                    if m2 <= self.gate:
                        cost[i, j] = m2
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] >= 1e6:
                    continue
                self._correct(self.tracks[i], detections[j], ego_pos, stamp)
                assigned_t.add(i)
                assigned_d.add(j)

        for i, t in enumerate(self.tracks):
            if i not in assigned_t:
                t.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        for j, d in enumerate(detections):
            if j in assigned_d:
                continue
            mean = np.concatenate([d.center, np.zeros(3)])
            cov = np.diag([0.5, 0.5, 0.5, 4.0, 4.0, 4.0])
            self.tracks.append(Track(self._next_id, d.cls, mean, cov, d.size.copy(), stamp))
            self._next_id += 1
        return self.confirmed()

    def _correct(self, t: Track, d: Detection3D, ego_pos, stamp: float) -> None:
        R = self._meas_cov(d, ego_pos)
        S = self.H @ t.cov @ self.H.T + R
        K = t.cov @ self.H.T @ np.linalg.inv(S)
        t.mean = t.mean + K @ (d.center - self.H @ t.mean)
        I_KH = np.eye(6) - K @ self.H
        t.cov = I_KH @ t.cov @ I_KH.T + K @ R @ K.T      # Joseph form
        t.size = 0.8 * t.size + 0.2 * d.size
        t.hits += 1
        t.misses = 0
        t.last_stamp = stamp

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.hits >= self.confirm_hits]
