"""Change detection against a remembered map (the optical sorter's
"reference background": anything that does not match normal is what needs a
decision).

Appeared:    live depth returns inside space remembered as FREE, away from
             remembered obstacles (sensor noise near a known trunk is not a
             change). A voxel needs `min_hits` returns, then neighbouring
             changed voxels are grouped into one object.
Disappeared: remembered obstacles that live rays have since passed through
             (their log-odds fell below zero). Useful to straighten the route
             next time; never used to relax safety in this flight.

Each change becomes a `Change` with a stable id, centroid, extent and the
times it was first and last confirmed, so the mission layer can react
early, log it, and report it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .voxel_map import VoxelMap


@dataclass
class Change:
    id: int
    kind: str                      # "appeared" | "disappeared"
    centroid: np.ndarray           # (3,) local frame, m
    extent: np.ndarray             # (3,) bounding-box size, m
    n_voxels: int
    first_seen: float
    last_seen: float

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "centroid": [round(float(x), 2) for x in self.centroid],
                "extent": [round(float(x), 2) for x in self.extent], "n_voxels": self.n_voxels,
                "first_seen_s": round(self.first_seen, 2), "last_seen_s": round(self.last_seen, 2)}


@dataclass
class ChangeDetector:
    vmap: VoxelMap
    prior_occ: np.ndarray
    prior_obs: np.ndarray
    min_hits: int = 2
    noise_margin_vox: int = 2          # ignore returns this close to remembered obstacles
    min_voxels: int = 3
    match_radius: float = 1.5          # m: re-identify a change across updates
    ground_z: float = 0.0              # local-frame ground height, m
    min_height: float = 0.5            # ignore voxels this close to the ground (terrain returns, grass)
    changes: list[Change] = field(default_factory=list)
    _hits: np.ndarray | None = None
    _next_id: int = 1

    @staticmethod
    def from_snapshot(vmap: VoxelMap, snap: dict, **kw) -> "ChangeDetector":
        occ, obs = vmap.aligned_prior(snap)
        return ChangeDetector(vmap, occ, obs, **kw)

    def __post_init__(self):
        self._hits = np.zeros(self.vmap.shape, dtype=np.uint8)
        near = ndimage.binary_dilation(self.prior_occ, iterations=self.noise_margin_vox) if self.prior_occ.any() \
            else self.prior_occ
        # where a return would mean "something new": remembered free and not next to a remembered obstacle
        self._above = np.zeros(self.vmap.shape, dtype=bool)
        zc = self.vmap.origin[2] + (np.arange(self.vmap.shape[2]) + 0.5) * self.vmap.res
        self._above[:, :, zc >= self.ground_z + self.min_height] = True
        # column rule: returns straight above/below a remembered obstacle are usually an unseen part of
        # that same object (top of a trunk, a canopy), not a new one. This only affects early reaction;
        # avoidance always uses the live map, so a missed change here is never a missed obstacle.
        col = (self.prior_occ & self._above).any(axis=2)
        if col.any():
            col = ndimage.binary_dilation(col, iterations=self.noise_margin_vox)
        self._watch = self.prior_obs & ~self.prior_occ & ~near & self._above & ~col[:, :, None]
        # remembered objects, for whole-object disappearance
        self._obj_lab, self._n_obj = ndimage.label(self.prior_occ & self._above, structure=np.ones((3, 3, 3)))

    # ------------------------------------------------------------------ update
    def update(self, stamp: float, hit_points: np.ndarray) -> list[Change]:
        """Feed this frame's live hits; returns changes confirmed or updated now."""
        touched: list[Change] = []
        if len(hit_points):
            idx = self.vmap.world_to_index(np.asarray(hit_points, float))
            ok = self.vmap.in_bounds(idx)
            idx = idx[ok]
            if len(idx):
                sel = self._watch[tuple(idx.T)]
                idx = idx[sel]
                if len(idx):
                    flat = np.unique(np.ravel_multi_index(tuple(idx.T), tuple(self.vmap.shape)))
                    h = self._hits.reshape(-1)
                    h[flat] = np.minimum(h[flat].astype(int) + 1, 255).astype(np.uint8)
                    touched += self._cluster(stamp, "appeared", flat)
        return touched

    def scan_disappeared(self, stamp: float, min_gone_fraction: float = 0.6) -> list[Change]:
        """A remembered object counts as gone only when most of what we see of it again is now free.
        Rays grazing a trunk erode its edge voxels; that is not a disappearance."""
        if not self._n_obj:
            return []
        seen = (self._obj_lab > 0) & self.vmap.observed
        if not seen.any():
            return []
        gone = seen & (self.vmap.log_odds < 0.0)
        lab = self._obj_lab
        n_seen = np.bincount(lab[seen], minlength=self._n_obj + 1)
        n_gone = np.bincount(lab[gone], minlength=self._n_obj + 1)
        ok = (n_gone >= self.min_voxels) & (n_gone >= min_gone_fraction * np.maximum(n_seen, 1))
        ok[0] = False
        if not ok.any():
            return []
        mask = gone & ok[lab]
        return self._cluster(stamp, "disappeared", np.flatnonzero(mask), from_mask=mask)

    def _cluster(self, stamp: float, kind: str, recent_flat: np.ndarray, from_mask: np.ndarray | None = None) -> list[Change]:
        mask = from_mask if from_mask is not None else (self._hits >= self.min_hits)
        recent = np.array(np.unravel_index(recent_flat, tuple(self.vmap.shape))).T
        if not len(recent):
            return []
        # work in a box around this frame's evidence (cheap on big maps)
        pad = 4
        lo = np.maximum(recent.min(0) - pad, 0)
        hi = np.minimum(recent.max(0) + pad + 1, self.vmap.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        lab, n = ndimage.label(mask[box], structure=np.ones((3, 3, 3)))
        out = []
        for k in range(1, n + 1):
            vox = np.argwhere(lab == k) + lo
            if len(vox) < self.min_voxels:
                continue
            pts = self.vmap.index_to_world(vox)
            c = pts.mean(0)
            ext = pts.max(0) - pts.min(0) + self.vmap.res
            ch = self._match(kind, c)
            if ch is None:
                ch = Change(self._next_id, kind, c, ext, len(vox), stamp, stamp)
                self._next_id += 1
                self.changes.append(ch)
            else:
                ch.centroid, ch.extent, ch.n_voxels, ch.last_seen = c, ext, len(vox), stamp
            out.append(ch)
        return out

    def _match(self, kind: str, c: np.ndarray) -> Change | None:
        best, bd = None, self.match_radius
        for ch in self.changes:
            if ch.kind != kind:
                continue
            d = float(np.linalg.norm(ch.centroid[:2] - c[:2]))
            if d <= bd:
                best, bd = ch, d
        return best

    # ----------------------------------------------------------------- queries
    def appeared(self) -> list[Change]:
        return [c for c in self.changes if c.kind == "appeared"]

    def near_route(self, route_pts: np.ndarray, radius: float) -> list[Change]:
        """Appeared changes within `radius` (plus their own half-size) of a route."""
        hits = []
        for ch in self.appeared():
            d = np.min(np.linalg.norm(route_pts[:, :2] - ch.centroid[:2], axis=1))
            if d <= radius + 0.5 * float(np.max(ch.extent[:2])):
                hits.append(ch)
        return hits
