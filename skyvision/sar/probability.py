"""Bayesian search-theory probability map (Koopman / IAMSAR style).

Grid of probability-of-area (POA) per cell plus a "rest of world" (ROW) term
for the chance the subject is outside the search area. Each look with a
sensor footprint applies a negative-information update:

    p_i <- p_i (1 - POD_i) / (1 - sum_j p_j POD_j)

so searched cells lose probability and unsearched ones gain it. A motion
model (diffusion) spreads probability for a mobile subject (a lost hiker who
keeps walking). Cumulative probability of success (POS) is tracked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class GridSpec:
    x0: float
    y0: float
    width: float
    height: float
    cell: float

    @property
    def shape(self) -> tuple[int, int]:
        return int(round(self.width / self.cell)), int(round(self.height / self.cell))

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        nx, ny = self.shape
        xs = self.x0 + (np.arange(nx) + 0.5) * self.cell
        ys = self.y0 + (np.arange(ny) + 0.5) * self.cell
        return np.meshgrid(xs, ys, indexing="ij")

    def to_cell(self, p: np.ndarray) -> tuple[int, int]:
        nx, ny = self.shape
        i = int(np.clip((p[0] - self.x0) // self.cell, 0, nx - 1))
        j = int(np.clip((p[1] - self.y0) // self.cell, 0, ny - 1))
        return i, j

    def contains(self, p: np.ndarray) -> bool:
        return self.x0 <= p[0] < self.x0 + self.width and self.y0 <= p[1] < self.y0 + self.height


class ProbabilityMap:
    def __init__(self, spec: GridSpec, row: float = 0.05):
        self.spec = spec
        nx, ny = spec.shape
        self.p = np.full((nx, ny), (1.0 - row) / (nx * ny))
        self.row = row
        self.pos_cum = 0.0          # cumulative probability of success
        self.effort = np.zeros((nx, ny))   # accumulated coverage (sum of POD)
        self._diffuse_acc = 0.0

    # ------------------------------------------------------------- priors
    def init_lkp(self, lkp: np.ndarray, sigma: float, uniform_floor: float = 0.1,
                 avoid: np.ndarray | None = None) -> None:
        """Gaussian around the last known point (LKP) + uniform floor.
        `avoid` (bool grid) marks cells where the subject cannot be (water,
        active fire) and gets zero prior."""
        X, Y = self.spec.centers()
        g = np.exp(-((X - lkp[0]) ** 2 + (Y - lkp[1]) ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        prior = (1 - uniform_floor) * g + uniform_floor / g.size
        if avoid is not None:
            prior = np.where(avoid, 0.0, prior)
        self.p = (1 - self.row) * prior / prior.sum()

    def init_from_weights(self, w: np.ndarray) -> None:
        w = np.clip(w, 0, None)
        self.p = (1 - self.row) * w / w.sum()

    # ------------------------------------------------------------ updates
    def total(self) -> float:
        return float(self.p.sum() + self.row)

    def negative_update(self, pod: np.ndarray) -> float:
        """Apply a look that found nothing. pod: (nx,ny) detection prob.
        Returns the probability of success this look would have had."""
        pos = float(np.sum(self.p * pod))
        denom = 1.0 - pos
        self.p = self.p * (1.0 - pod) / denom
        self.row = self.row / denom
        self.pos_cum = 1.0 - (1.0 - self.pos_cum) * (1.0 - pos)
        self.effort += pod
        return pos

    def diffuse(self, dt: float, speed: float) -> None:
        """Random-walk motion model: Gaussian spread sigma = speed*sqrt(dt*tau)
        accumulated until it is worth a filter pass (>0.5 cell). Probability
        that walks off the grid moves to ROW."""
        self._diffuse_acc += (speed ** 2) * dt * 30.0      # tau ~ 30 s heading persistence
        sigma_cells = np.sqrt(self._diffuse_acc) / self.spec.cell
        if sigma_cells < 0.5:
            return
        before = self.p.sum()
        self.p = ndimage.gaussian_filter(self.p, sigma_cells, mode="constant")
        self.row += before - self.p.sum()
        self._diffuse_acc = 0.0

    def reseed_around(self, point: np.ndarray, sigma: float, weight: float = 0.8) -> None:
        """Lost contact with a confirmed (moving) subject: concentrate
        probability around its last known position."""
        X, Y = self.spec.centers()
        g = np.exp(-((X - point[0]) ** 2 + (Y - point[1]) ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        mass = self.p.sum()
        self.p = mass * (weight * g + (1 - weight) * self.p / max(mass, 1e-12))

    # ------------------------------------------------------------ queries
    def best_cells(self, k: int = 5) -> list[tuple[np.ndarray, float]]:
        flat = np.argsort(self.p, axis=None)[::-1][:k]
        X, Y = self.spec.centers()
        out = []
        for f in flat:
            i, j = np.unravel_index(f, self.p.shape)
            out.append((np.array([X[i, j], Y[i, j]]), float(self.p[i, j])))
        return out

    def entropy(self) -> float:
        q = self.p[self.p > 0]
        return float(-(q * np.log(q)).sum())

    def to_dict(self) -> dict:
        s = self.spec
        return {"spec": [s.x0, s.y0, s.width, s.height, s.cell], "p": self.p.tolist(),
                "row": self.row, "pos_cum": self.pos_cum, "effort": self.effort.tolist()}

    @staticmethod
    def from_dict(d: dict) -> "ProbabilityMap":
        m = ProbabilityMap(GridSpec(*d["spec"]), row=d["row"])
        m.p = np.asarray(d["p"], float)
        m.pos_cum = float(d["pos_cum"])
        m.effort = np.asarray(d["effort"], float)
        return m
