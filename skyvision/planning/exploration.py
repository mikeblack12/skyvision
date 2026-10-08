"""Frontier-based exploration (FUEL-style, simplified) and breadcrumbs.

Frontier clusters are scored by expected information gain (cluster size)
against travel cost and heading change; the best few are ordered by a greedy
nearest-neighbour tour improved with 2-opt, so the vehicle does not zig-zag.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..mapping.voxel_map import VoxelMap


@dataclass
class FrontierGoal:
    position: np.ndarray
    gain: float
    score: float


def score_frontiers(frontiers: list[np.ndarray], position: np.ndarray, yaw: float,
                    w_dist: float = 1.0, w_yaw: float = 2.0) -> list[FrontierGoal]:
    goals = []
    for f in frontiers:
        p, gain = f[:3], float(f[3])
        d = np.linalg.norm(p - position) + 1e-3
        bearing = np.arctan2(p[1] - position[1], p[0] - position[0])
        dyaw = abs((bearing - yaw + np.pi) % (2 * np.pi) - np.pi)
        score = gain / (w_dist * d + w_yaw * dyaw + 1.0)
        goals.append(FrontierGoal(p, gain, score))
    return sorted(goals, key=lambda g: -g.score)


def tour_order(start: np.ndarray, pts: list[np.ndarray]) -> list[int]:
    """Nearest-neighbour tour + 2-opt (open path starting at `start`)."""
    n = len(pts)
    if n <= 1:
        return list(range(n))
    remaining = set(range(n))
    order, cur = [], start
    while remaining:
        j = min(remaining, key=lambda k: np.linalg.norm(pts[k] - cur))
        order.append(j)
        remaining.remove(j)
        cur = pts[j]

    def length(o):
        seq = [start] + [pts[k] for k in o]
        return sum(np.linalg.norm(seq[i + 1] - seq[i]) for i in range(len(seq) - 1))

    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for k in range(i + 1, n):
                cand = order[:i] + order[i:k + 1][::-1] + order[k + 1:]
                if length(cand) + 1e-9 < length(order):
                    order, improved = cand, True
    return order


class Explorer:
    def __init__(self, vmap: VoxelMap, top_k: int = 5, z_range=(0.5, 4.0)):
        self.map = vmap
        self.top_k = top_k
        self.z_range = z_range

    def next_goal(self, position: np.ndarray, yaw: float) -> FrontierGoal | None:
        fr = self.map.frontiers(z_range=self.z_range)
        if not fr:
            return None
        goals = score_frontiers(fr, position, yaw)[: self.top_k]
        order = tour_order(position, [g.position for g in goals])
        return goals[order[0]]


@dataclass
class Breadcrumbs:
    """Known-free return path, one crumb every `spacing` metres."""
    spacing: float = 2.0
    crumbs: list[np.ndarray] = field(default_factory=list)

    def update(self, position: np.ndarray) -> None:
        if not self.crumbs or np.linalg.norm(position - self.crumbs[-1]) >= self.spacing:
            self.crumbs.append(position.copy())

    def return_path(self) -> list[np.ndarray]:
        return list(reversed(self.crumbs))
