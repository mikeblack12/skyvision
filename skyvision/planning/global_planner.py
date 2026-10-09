"""Global route layer (1-2 Hz): cost-to-go field over a 2.5D grid.

The occupancy map is projected over the flight-altitude band, obstacles are
inflated by the robot radius plus margin, and unknown cells are traversable
at a higher cost (optimistic exploration). A single Dijkstra from the goal
(SciPy's compiled csgraph) gives the cost-to-go of every cell. The local
planner scores progress as the drop in cost-to-go along a candidate rather
than straight-line distance, so detours around obstacles count as progress
and local minima (pockets between trees) disappear. The route itself is
recovered by descending the field from the vehicle.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from ..mapping.voxel_map import VoxelMap

_NEIGH = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


class GlobalPlanner:
    def __init__(self, vmap: VoxelMap, inflate: float = 0.9, band: float = 1.0, downsample: int = 2,
                 unknown_cost: float = 2.0, lookahead: float = 6.0):
        self.map = vmap
        self.inflate = inflate
        self.band = band
        self.ds = downsample
        self.unknown_cost = unknown_cost
        self.lookahead = lookahead
        self.path: list[np.ndarray] = []
        self.ctg: np.ndarray | None = None       # (nx, ny) metres to goal, inf = unreachable
        self.res = vmap.res * downsample
        self._goal_z = 0.0
        self.hazards: np.ndarray | None = None   # (N,4) x,y,z,extra clearance (material hazards)

    def _grid(self, z: float) -> tuple[np.ndarray, np.ndarray]:
        m = self.map
        z0 = max(int((z - self.band - m.origin[2]) / m.res), 0)
        z1 = min(int((z + self.band - m.origin[2]) / m.res) + 1, m.shape[2])
        occ3 = m.observed[:, :, z0:z1] & (m.log_odds[:, :, z0:z1] > m._p_occ_thresh)
        occ = occ3.any(axis=2)
        known = m.observed[:, :, z0:z1].any(axis=2)
        d = self.ds
        nx, ny = occ.shape[0] // d, occ.shape[1] // d
        occ = occ[:nx * d, :ny * d].reshape(nx, d, ny, d).any(axis=(1, 3))
        known = known[:nx * d, :ny * d].reshape(nx, d, ny, d).any(axis=(1, 3))
        r = int(np.ceil(self.inflate / self.res))
        if r > 0 and occ.any():
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            occ = ndimage.binary_dilation(occ, structure=(xx ** 2 + yy ** 2) <= r * r)
        hz = self.hazards
        if hz is not None and len(hz):
            hz = hz[np.abs(hz[:, 2] - z) <= self.band + hz[:, 3] + self.inflate]
            if len(hz):
                cx = self.map.origin[0] + (np.arange(nx) + 0.5) * self.res
                cy = self.map.origin[1] + (np.arange(ny) + 0.5) * self.res
                for x, y, _, e in hz:
                    rr = self.inflate + e
                    ix = np.flatnonzero(np.abs(cx - x) <= rr)
                    iy = np.flatnonzero(np.abs(cy - y) <= rr)
                    if len(ix) and len(iy):
                        sub = (cx[ix, None] - x) ** 2 + (cy[None, iy] - y) ** 2 <= rr * rr
                        occ[np.ix_(ix, iy)] |= sub
        return occ, known

    def _cell(self, p: np.ndarray, shape) -> tuple[int, int]:
        c = ((np.asarray(p)[:2] - self.map.origin[:2]) / self.res).astype(int)
        return int(np.clip(c[0], 0, shape[0] - 1)), int(np.clip(c[1], 0, shape[1] - 1))

    def plan(self, start: np.ndarray, goal: np.ndarray) -> list[np.ndarray]:
        occ, known = self._grid(float(start[2]))
        nx, ny = occ.shape
        s = self._cell(start, occ.shape)
        g = self._cell(goal, occ.shape)
        occ = occ.copy()
        occ[s] = False
        if occ[g]:
            free = np.argwhere(~occ)
            if not len(free):
                self.ctg, self.path = None, []
                return []
            g = tuple(free[np.argmin(np.sum((free - np.array(g)) ** 2, axis=1))])
        cell_cost = np.where(known, 1.0, self.unknown_cost)
        idx = np.arange(nx * ny).reshape(nx, ny)
        rows, cols, w = [], [], []
        for dx, dy in _NEIGH:
            xs = slice(max(dx, 0), nx + min(dx, 0))
            ys = slice(max(dy, 0), ny + min(dy, 0))
            xd = slice(max(-dx, 0), nx + min(-dx, 0))
            yd = slice(max(-dy, 0), ny + min(-dy, 0))
            ok = ~occ[xs, ys] & ~occ[xd, yd]
            step = np.hypot(dx, dy) * self.res
            rows.append(idx[xs, ys][ok])
            cols.append(idx[xd, yd][ok])
            # edge cost uses the destination cell's traversal cost
            w.append((step * cell_cost[xd, yd])[ok])
        graph = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(nx * ny, nx * ny)).tocsr()
        # distances FROM goal over the reversed graph = cost-to-go TO goal
        dist = dijkstra(graph.T, indices=idx[g], directed=True)
        self.ctg = dist.reshape(nx, ny)
        self._goal_z = float(goal[2])
        self.path = self._descend(s)
        return self.path

    def _descend(self, s: tuple[int, int], max_len: int = 2000) -> list[np.ndarray]:
        if self.ctg is None or not np.isfinite(self.ctg[s]):
            return []
        o = self.map.origin[:2]
        cells = [s]
        cur = s
        nx, ny = self.ctg.shape
        for _ in range(max_len):
            best, best_v = None, self.ctg[cur]
            for dx, dy in _NEIGH:
                nb = (cur[0] + dx, cur[1] + dy)
                if 0 <= nb[0] < nx and 0 <= nb[1] < ny and self.ctg[nb] < best_v:
                    best, best_v = nb, self.ctg[nb]
            if best is None:
                break
            cells.append(best)
            cur = best
        return [np.array([o[0] + (cx + 0.5) * self.res, o[1] + (cy + 0.5) * self.res, self._goal_z])
                for cx, cy in cells]

    def cost_to_go(self, pts: np.ndarray) -> np.ndarray:
        """Metres-to-goal at world points (nearest cell); 1e6 if unreachable."""
        pts = np.atleast_2d(pts)
        if self.ctg is None:
            return np.zeros(len(pts))
        c = ((pts[:, :2] - self.map.origin[:2]) / self.res).astype(int)
        c[:, 0] = np.clip(c[:, 0], 0, self.ctg.shape[0] - 1)
        c[:, 1] = np.clip(c[:, 1], 0, self.ctg.shape[1] - 1)
        v = self.ctg[c[:, 0], c[:, 1]]
        return np.where(np.isfinite(v), v, 1e6)

    def local_goal(self, position: np.ndarray, final_goal: np.ndarray) -> np.ndarray:
        """First route point at least `lookahead` away (or the final goal)."""
        if not self.path:
            return final_goal
        for p in self.path:
            if np.linalg.norm(p[:2] - position[:2]) >= self.lookahead:
                return p
        return final_goal
