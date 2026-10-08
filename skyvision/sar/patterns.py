"""Search patterns (IAMSAR) and a probability-driven planner.

* expanding_square: around a datum, legs grow by one track spacing every two legs
* sector_search:    three 120-degree sectors through the datum (small, high-probability area)
* parallel_track:   lawnmower over a rectangle (large, uniform probability)
* GreedyProbabilityPlanner: picks the next waypoint maximising expected
  probability of detection per metre travelled, using the live probability map
"""
from __future__ import annotations

import numpy as np

from .probability import ProbabilityMap


def track_spacing(sweep_width: float, coverage: float = 1.0) -> float:
    """IAMSAR: S = W / C (coverage factor C = 1 for a standard search)."""
    return sweep_width / max(coverage, 1e-6)


def expanding_square(datum: np.ndarray, spacing: float, n_legs: int, heading: float = 0.0) -> list[np.ndarray]:
    pts = [np.asarray(datum, float)[:2].copy()]
    d = np.array([np.cos(heading), np.sin(heading)])
    for k in range(n_legs):
        length = spacing * (k // 2 + 1)
        pts.append(pts[-1] + d * length)
        d = np.array([-d[1], d[0]])          # turn 90 deg left
    return pts


def sector_search(datum: np.ndarray, radius: float, heading: float = 0.0) -> list[np.ndarray]:
    """Sector (VS) pattern: three triangles out from and back to the datum,
    each spanning a 60-degree wedge, rotated 120 degrees apart (9 legs)."""
    c = np.asarray(datum, float)[:2]
    pts = [c.copy()]
    for k in range(3):
        h = heading + np.radians(120) * k
        a = c + radius * np.array([np.cos(h), np.sin(h)])
        b = c + radius * np.array([np.cos(h + np.radians(60)), np.sin(h + np.radians(60))])
        pts += [a, b, c.copy()]
    return pts


def parallel_track(x0: float, y0: float, width: float, height: float, spacing: float) -> list[np.ndarray]:
    pts = []
    n = int(np.ceil(height / spacing))
    for k in range(n + 1):
        y = y0 + min(k * spacing + spacing / 2, height - spacing / 2)
        xs = (x0, x0 + width) if k % 2 == 0 else (x0 + width, x0)
        pts += [np.array([xs[0], y]), np.array([xs[1], y])]
    return pts


class GreedyProbabilityPlanner:
    """Next search point = argmax  regional expected detections / travel cost.

    The value of flying to cell c is the probability mass the sensor could
    remove around c (p * POD, smoothed over a few footprints), divided by the
    distance plus a constant. Smoothing makes the drone commit to
    high-probability *regions* instead of dithering between nearby single
    footprints; as it searches a region, the mass there drops and it moves on.
    """

    def __init__(self, footprint_radius: float, stride: int = 1, min_leg: float = 15.0,
                 region_footprints: float = 1.5, distance_offset: float = 60.0):
        self.r = footprint_radius
        self.stride = stride
        self.min_leg = min_leg
        self.region = region_footprints
        self.offset = distance_offset

    def next_point(self, pmap: ProbabilityMap, pos: np.ndarray, pod_grid: np.ndarray,
                   keepout=None) -> np.ndarray:
        """pod_grid: nominal POD per cell (same shape as the map)."""
        from scipy import ndimage
        X, Y = pmap.spec.centers()
        expected = pmap.p * pod_grid
        sigma = max(self.region * self.r / pmap.spec.cell, 0.5)
        value = ndimage.gaussian_filter(expected, sigma, mode="constant")
        d = np.hypot(X - pos[0], Y - pos[1])
        score = value / (d + self.offset)
        score[d < self.min_leg] = -1.0
        if keepout is not None:
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    if score[i, j] > 0 and keepout(np.array([X[i, j], Y[i, j]])):
                        score[i, j] = -1.0
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[i, j] <= 0:
            return pos[:2].copy()
        return np.array([X[i, j], Y[i, j]])
