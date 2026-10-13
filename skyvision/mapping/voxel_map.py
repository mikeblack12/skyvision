"""Probabilistic voxel map with Euclidean signed distance field.

Portable CPU stand-in for nvblox (GPU TSDF/ESDF used on the Jetson). Same
query interface: occupancy, known/unknown, distance to nearest obstacle,
semantic cost, frontiers. People and other dynamic agents are NOT inserted:
they live in the tracker and are handled through predicted paths.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..core.config import MapConfig

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


class VoxelMap:
    def __init__(self, cfg: MapConfig, origin: np.ndarray | None = None):
        self.cfg = cfg
        self.res = cfg.resolution
        nx = ny = int(round(cfg.size_xy / self.res))
        nz = int(round(cfg.size_z / self.res))
        self.shape = np.array([nx, ny, nz])
        # origin = world coordinate of voxel (0,0,0) corner; default centres XY on 0, Z from 0
        self.origin = (np.array([-cfg.size_xy / 2, -cfg.size_xy / 2, 0.0])
                       if origin is None else np.asarray(origin, float))
        self.log_odds = np.zeros(self.shape, dtype=np.float32)
        self.observed = np.zeros(self.shape, dtype=bool)
        self.semantic_cost = np.zeros(self.shape, dtype=np.float32)
        self._esdf: np.ndarray | None = None
        self._esdf_lo = np.zeros(3, dtype=int)          # window corner (voxel index)
        # distance queries: k-d tree over occupied voxel centres in the focus window,
        # rebuilt only when the OCCUPIED set changes (not on every free-space update)
        self._tree = None
        self._tree_lo = np.zeros(3, dtype=int)
        self._tree_hi = np.zeros(3, dtype=int)
        self._tree_valid = False
        self.rebuilds = 0
        self.version = 0
        self._sem_dil: np.ndarray | None = None
        self._sem_any = False
        self.focus: np.ndarray | None = None              # world point the ESDF window follows
        self.esdf_half_extent = cfg.max_range + 2.0       # m, horizontal half-size of ESDF window
        self._p_occ_thresh = np.log(cfg.occupied_threshold / (1 - cfg.occupied_threshold))

    def _invalidate(self) -> None:
        self._esdf = None
        self._tree_valid = False
        self.version += 1            # the occupied set (or the focus window) changed

    # ------------------------------------------------------------- indexing
    def world_to_index(self, pts: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(pts) - self.origin) / self.res).astype(int)

    def index_to_world(self, idx: np.ndarray) -> np.ndarray:
        return self.origin + (np.asarray(idx) + 0.5) * self.res

    def in_bounds(self, idx: np.ndarray) -> np.ndarray:
        return np.all((idx >= 0) & (idx < self.shape), axis=-1)

    # --------------------------------------------------------------- update
    def integrate(self, sensor_origin: np.ndarray, points: np.ndarray,
                  semantic_cost: np.ndarray | None = None,
                  free_endpoints: np.ndarray | None = None, max_free_rays: int | None = None,
                  carve_step: float | None = None) -> None:
        """Insert a world-frame point cloud observed from `sensor_origin`.

        Endpoints get a hit; voxels along each ray (sampled at half the
        resolution) get a miss. Rays longer than max_range are truncated and
        their endpoint is treated as free space only.

        `free_endpoints` are rays with no return that are known to be clear
        up to that point (e.g. sky-segmented pixels cleared to max range, or
        a LiDAR no-return). Invalid stereo pixels must NOT be passed here:
        no return from stereo means unknown, not free.

        `max_free_rays`: carve free space along at most this many rays of
        each kind per call (a random, reproducible subset). Every return is
        still marked occupied; free space builds up over successive scans.
        Dense sensors (LiDAR: ~20k returns per scan) need this to stay in
        their time budget.
        """
        pts = np.asarray(points, float).reshape(-1, 3)
        o = np.asarray(sensor_origin, float)
        rng = np.random.default_rng(len(pts) * 7919 + (0 if free_endpoints is None else len(free_endpoints)))
        if free_endpoints is not None and len(free_endpoints):
            fe = np.asarray(free_endpoints, float).reshape(-1, 3)
            if max_free_rays is not None and len(fe) > max_free_rays:
                fe = fe[rng.choice(len(fe), max_free_rays, replace=False)]
            self._clear_rays(o, fe, carve_step)
        if pts.size == 0:
            return
        vec = pts - o
        dist = np.linalg.norm(vec, axis=1)
        keep = dist > 1e-3
        pts, vec, dist = pts[keep], vec[keep], dist[keep]
        cost = None if semantic_cost is None else np.asarray(semantic_cost)[keep]
        hit = dist <= self.cfg.max_range
        dirs = vec / dist[:, None]
        ray_len = np.minimum(dist, self.cfg.max_range)
        step = carve_step or self.res * 0.5
        carve = np.arange(len(dirs))
        if max_free_rays is not None and len(dirs) > max_free_rays:
            carve = rng.choice(len(dirs), max_free_rays, replace=False)
        n_steps = int(np.ceil(ray_len[carve].max() / step)) if len(carve) else 0
        ts = np.arange(n_steps) * step
        # free-space samples (stop one voxel short of the hit)
        samples = o + dirs[carve][:, None, :] * ts[None, :, None]
        valid = ts[None, :] < (ray_len[carve][:, None] - self.res)
        free_idx = self.world_to_index(samples[valid])
        free_idx = free_idx[self.in_bounds(free_idx)]
        if free_idx.size:
            self._apply_miss(free_idx)
        hit_idx = self.world_to_index(pts[hit])
        ok = self.in_bounds(hit_idx)
        if np.any(ok):
            hi = tuple(hit_idx[ok].T)
            before = self.observed[hi] & (self.log_odds[hi] > self._p_occ_thresh)
            np.add.at(self.log_odds, hi, self.cfg.log_odds_hit)
            self.log_odds[hi] = np.minimum(self.log_odds[hi], self.cfg.log_odds_clamp)
            self.observed[hi] = True
            if np.any(~before & (self.log_odds[hi] > self._p_occ_thresh)):
                self._invalidate()
            if cost is not None:
                np.maximum.at(self.semantic_cost, hi, cost[hit][ok])
                self._sem_dil = None
                self._sem_any = bool(self._sem_any or np.any(cost[hit][ok] > 0))

    def _clear_rays(self, o: np.ndarray, ends: np.ndarray, step: float | None = None) -> None:
        vec = ends - o
        dist = np.linalg.norm(vec, axis=1)
        keep = dist > 1e-3
        vec, dist = vec[keep], dist[keep]
        if not len(dist):
            return
        dirs = vec / dist[:, None]
        L = np.minimum(dist, self.cfg.max_range)
        step = step or self.res * 0.5
        ts = np.arange(int(np.ceil(L.max() / step))) * step
        samples = o + dirs[:, None, :] * ts[None, :, None]
        valid = ts[None, :] <= L[:, None]
        idx = self.world_to_index(samples[valid])
        idx = idx[self.in_bounds(idx)]
        if idx.size:
            self._apply_miss(idx)

    def _apply_miss(self, idx: np.ndarray) -> None:
        """One miss per distinct voxel per frame; clamps only the touched voxels."""
        # repeated indices are harmless here: the right-hand side is computed from the old
        # values and every copy writes the same result, so no (costly) np.unique is needed
        flat = np.ravel_multi_index(tuple(idx.T), tuple(self.shape))
        lo = self.log_odds.reshape(-1)
        ob = self.observed.reshape(-1)
        was_occ = ob[flat] & (lo[flat] > self._p_occ_thresh)
        lo[flat] = np.maximum(lo[flat] + self.cfg.log_odds_miss, -self.cfg.log_odds_clamp)
        ob[flat] = True
        if np.any(was_occ & (lo[flat] <= self._p_occ_thresh)):
            self._invalidate()          # an obstacle was cleared

    def add_box(self, lo: np.ndarray, hi: np.ndarray) -> None:
        """Mark an axis-aligned box occupied (simulation / known obstacles)."""
        a = np.clip(self.world_to_index(lo), 0, self.shape - 1)
        b = np.clip(self.world_to_index(hi), 0, self.shape - 1) + 1
        self.log_odds[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = self.cfg.log_odds_clamp
        self.observed[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = True
        self._invalidate()

    def mark_known_free(self, lo: np.ndarray, hi: np.ndarray) -> None:
        a = np.clip(self.world_to_index(lo), 0, self.shape - 1)
        b = np.clip(self.world_to_index(hi), 0, self.shape - 1) + 1
        region = self.log_odds[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
        obs = self.observed[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
        region[~obs] = -self.cfg.log_odds_clamp
        obs[:] = True
        self._invalidate()

    # -------------------------------------------------------------- queries
    @property
    def occupied(self) -> np.ndarray:
        return self.observed & (self.log_odds > self._p_occ_thresh)

    @property
    def state(self) -> np.ndarray:
        s = np.full(self.shape, UNKNOWN, dtype=np.uint8)
        s[self.observed] = FREE
        s[self.occupied] = OCCUPIED
        return s

    def set_focus(self, center: np.ndarray) -> None:
        """ESDF is maintained in a horizontal window around `center` (the
        vehicle). Recentring only happens after moving > 2 m."""
        center = np.asarray(center, float)
        if self.focus is None or np.linalg.norm(center[:2] - self.focus[:2]) > 2.0:
            self.focus = center.copy()
            self._invalidate()

    def _window(self) -> tuple[np.ndarray, np.ndarray]:
        if self.focus is None:
            return np.zeros(3, dtype=int), self.shape.copy()
        half = int(np.ceil(self.esdf_half_extent / self.res))
        c = self.world_to_index(self.focus)
        lo = np.array([max(c[0] - half, 0), max(c[1] - half, 0), 0])
        hi = np.array([min(c[0] + half, self.shape[0]), min(c[1] + half, self.shape[1]), self.shape[2]])
        return lo, hi

    def esdf(self) -> np.ndarray:
        """Distance (m) from each voxel centre (inside the focus window) to
        the nearest occupied voxel. Cached until the map changes."""
        if self._esdf is None:
            lo, hi = self._window()
            sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
            occ = self.observed[sl] & (self.log_odds[sl] > self._p_occ_thresh)
            if not occ.any():
                self._esdf = np.full(occ.shape, 1e3, dtype=np.float32)
            else:
                self._esdf = (ndimage.distance_transform_edt(~occ) * self.res).astype(np.float32)
            self._esdf_lo = lo
        return self._esdf

    def _distance_tree(self):
        if not self._tree_valid:
            lo, hi = self._window()
            sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
            occ = np.argwhere(self.observed[sl] & (self.log_odds[sl] > self._p_occ_thresh))
            self._tree = cKDTree(occ) if len(occ) else None
            self._tree_lo, self._tree_hi = lo, hi
            self._tree_valid = True
            self.rebuilds += 1
        return self._tree

    def distance(self, pts: np.ndarray) -> np.ndarray:
        """Nearest-obstacle distance at world points (between voxel centres,
        exactly what a Euclidean distance transform gives). Outside the map
        -> 0 (unsafe, so the planner never leaves the mapped volume); inside
        the map but outside the focus window, or nothing within 30 m -> 1e3.
        Backed by a k-d tree over occupied voxels that is rebuilt only when
        the occupied set changes (about 10x cheaper than recomputing an
        ESDF after every depth frame)."""
        idx = self.world_to_index(np.atleast_2d(pts))
        ok = self.in_bounds(idx)
        out = np.zeros(len(idx), dtype=np.float32)
        if np.any(ok):
            tree = self._distance_tree()
            rel = idx[ok] - self._tree_lo
            inw = np.all((rel >= 0) & (rel < (self._tree_hi - self._tree_lo)), axis=1)
            vals = np.full(len(rel), 1e3, dtype=np.float32)
            if tree is not None and np.any(inw):
                d, _ = tree.query(rel[inw], distance_upper_bound=30.0 / self.res)
                vals[inw] = np.where(np.isfinite(d), d * self.res, 1e3)
            out[ok] = vals
        return out

    def distance_full(self, pts: np.ndarray) -> np.ndarray:
        """Like distance() but over the WHOLE map (not the focus window).
        Computed on demand, not cached: used for offline route optimisation."""
        occ = self.occupied
        full = (ndimage.distance_transform_edt(~occ) * self.res).astype(np.float32) if occ.any() \
            else np.full(self.shape, 1e3, dtype=np.float32)
        idx = self.world_to_index(np.atleast_2d(pts))
        ok = self.in_bounds(idx)
        out = np.zeros(len(idx), dtype=np.float32)
        out[ok] = full[tuple(idx[ok].T)]
        return out

    # ------------------------------------------------------- persistence
    def snapshot(self) -> dict:
        """Compact copy of what is known: occupied and observed voxels."""
        return {"origin": self.origin.copy(), "res": float(self.res), "shape": self.shape.copy(),
                "occupied": np.packbits(self.occupied.ravel()), "observed": np.packbits(self.observed.ravel())}

    def aligned_prior(self, snap: dict) -> tuple[np.ndarray, np.ndarray]:
        """A remembered snapshot re-indexed onto THIS map's grid:
        (remembered occupied, remembered observed), both bool, this map's shape.
        Grids must share resolution; origins may differ by whole voxels."""
        if abs(float(snap["res"]) - self.res) > 1e-9:
            raise ValueError("remembered map has a different resolution")
        shape = np.asarray(snap["shape"], int)
        n = int(np.prod(shape))
        occ = np.unpackbits(np.asarray(snap["occupied"], np.uint8))[:n].reshape(shape).astype(bool)
        obs = np.unpackbits(np.asarray(snap["observed"], np.uint8))[:n].reshape(shape).astype(bool)
        off_f = (np.asarray(snap["origin"], float) - self.origin) / self.res
        off = np.round(off_f).astype(int)
        if np.any(np.abs(off_f - off) > 1e-3):
            raise ValueError("remembered map is not voxel-aligned with this map")
        out_occ = np.zeros(self.shape, bool)
        out_obs = np.zeros(self.shape, bool)
        lo_dst = np.maximum(off, 0)
        hi_dst = np.minimum(off + shape, self.shape)
        if np.any(hi_dst <= lo_dst):
            return out_occ, out_obs
        d = tuple(slice(a, b) for a, b in zip(lo_dst, hi_dst))
        s_ = tuple(slice(a - o, b - o) for a, b, o in zip(lo_dst, hi_dst, off))
        out_occ[d], out_obs[d] = occ[s_], obs[s_]
        return out_occ, out_obs

    def apply_prior(self, snap: dict, free_logodds: float = -0.8, occupied_logodds: float = 2.5) -> int:
        """Load a remembered map as a prior.

        Remembered-free space gets only a weak free belief (-0.8): two live
        hits turn it occupied, so a NEW obstacle on a remembered route shows
        up in the map within ~2 frames (the safety filter reacts to raw depth
        immediately anyway). Remembered obstacles start confidently occupied.
        Live observations override the prior in both directions.
        Returns the number of voxels set."""
        o, b = self.aligned_prior(snap)
        known_here = self.observed.copy()
        # never overwrite what this flight has already observed live
        self.log_odds[:] = np.where(known_here, self.log_odds,
                                    np.where(o, occupied_logodds, np.where(b, free_logodds, self.log_odds)))
        self.observed |= b
        self._invalidate()
        return int((b & ~known_here).sum())

    def is_known(self, pts: np.ndarray) -> np.ndarray:
        idx = self.world_to_index(np.atleast_2d(pts))
        ok = self.in_bounds(idx)
        out = np.zeros(len(idx), dtype=bool)
        out[ok] = self.observed[tuple(idx[ok].T)]
        return out

    def semantic(self, pts: np.ndarray, radius_vox: int = 2) -> np.ndarray:
        """Max semantic cost near each point (cost is dilated by radius)."""
        idx = self.world_to_index(np.atleast_2d(pts))
        ok = self.in_bounds(idx)
        out = np.zeros(len(idx), dtype=np.float32)
        if np.any(ok) and self._sem_any:
            if self._sem_dil is None:
                self._sem_dil = ndimage.maximum_filter(self.semantic_cost, size=2 * radius_vox + 1)
            out[ok] = self._sem_dil[tuple(idx[ok].T)]
        return out

    def frontiers(self, min_cluster: int = 5, z_range: tuple[float, float] | None = None) -> list[np.ndarray]:
        """Clusters of free voxels adjacent to unknown space (world centroids
        and member counts are returned as (centroid, size) arrays)."""
        s = self.state
        free = s == FREE
        unknown = s == UNKNOWN
        near_unknown = ndimage.binary_dilation(unknown, structure=ndimage.generate_binary_structure(3, 1))
        fr = free & near_unknown
        if z_range is not None:
            zi0 = max(int((z_range[0] - self.origin[2]) / self.res), 0)
            zi1 = min(int((z_range[1] - self.origin[2]) / self.res) + 1, self.shape[2])
            mask = np.zeros_like(fr)
            mask[:, :, zi0:zi1] = True
            fr &= mask
        lab, n = ndimage.label(fr, structure=np.ones((3, 3, 3)))
        out = []
        for k in range(1, n + 1):
            vox = np.argwhere(lab == k)
            if len(vox) >= min_cluster:
                out.append(np.concatenate([self.index_to_world(vox.mean(0)), [len(vox)]]))
        return out
