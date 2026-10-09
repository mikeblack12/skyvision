"""Real-time LiDAR for avoidance: noise filtering, moving objects, driver.

Survey LiDAR (see mapping/survey_import.py) builds the map before the
mission; a small perception LiDAR (e.g. Livox Mid-360: 360 x 59 deg, about
200k points/s at 10 Hz, almost no minimum range) watches around the drone
during it. This module turns its scans into:

  * clean points: insects, rain drops and dust give isolated returns that
    do not repeat from one scan to the next. A return is kept when it has a
    neighbour in the same scan or lands near a return of the previous scan.
    A real object (even a bird) gives several returns close together.
  * moving objects: returns in space the map already knows to be FREE (so
    not just the first sight of a tree) are grouped; bird-sized groups
    become detections for the 3D tracker, which estimates their velocity.
    The planner then keeps the vulnerable-agent clearance and the speed
    limit gives way (runtime/pipeline.py).

`LivoxMid360` parses the Livox SDK2 point-cloud UDP stream directly. It is
written from the published protocol but has NOT been run against a sensor.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..core.types import Detection3D, ObjectClass


@dataclass
class NoiseFilter:
    """Search radii grow with range because returns spread out with distance
    (`angle_rad` ~ a few times the scanner's angular spacing)."""
    neighbour_radius: float = 0.35     # m (near): a real surface gives another return this close in the same scan
    persist_radius: float = 0.6        # m (near): ...or a return near it in the previous scan
    angle_rad: float = 0.05
    origin: np.ndarray | None = None
    _prev: np.ndarray | None = None

    def __call__(self, pts: np.ndarray, origin: np.ndarray | None = None) -> np.ndarray:
        """Boolean mask of returns to keep."""
        n = len(pts)
        if n == 0:
            self._prev = pts
            return np.zeros(0, bool)
        o = origin if origin is not None else (self.origin if self.origin is not None else pts.mean(0))
        rng = np.linalg.norm(pts - o[None], axis=1)
        r_nb = np.maximum(self.neighbour_radius, self.angle_rad * rng)
        r_ps = np.maximum(self.persist_radius, 1.6 * self.angle_rad * rng)
        tree = cKDTree(pts)
        d2, _ = tree.query(pts, k=2)                       # nearest OTHER return in this scan
        keep = d2[:, 1] <= r_nb
        if self._prev is not None and len(self._prev):
            d, _ = cKDTree(self._prev).query(pts)
            keep |= d <= r_ps
        self._prev = pts
        return keep


@dataclass
class MovingObjectDetector:
    cell: float = 0.5
    max_size: float = 1.5           # m: larger groups are not birds (people, vehicles, new static objects)
    min_points: int = 2
    static_margin_vox: int = 2      # ignore returns this close to mapped obstacles (edges of known things)
    free_logodds: float = -1.0      # the space must have been seen empty several times, not just grazed once
    ground_clearance: float = 0.6   # ignore returns this close to the ground (grazing ground returns, grass)

    def detect(self, pts: np.ndarray, vmap, stamp: float) -> list[Detection3D]:
        """Groups of returns in space the map had observed as FREE."""
        if not len(pts):
            return []
        # local ground height: a low percentile of the scan's returns (flat-ish terrain; a
        # real system would use its ground segmentation)
        ground = float(np.percentile(pts[:, 2], 5))
        pts = pts[pts[:, 2] > ground + self.ground_clearance]
        if not len(pts):
            return []
        idx = vmap.world_to_index(pts)
        ok = vmap.in_bounds(idx)
        pts, idx = pts[ok], idx[ok]
        if not len(pts):
            return []
        free = vmap.observed & (vmap.log_odds < self.free_logodds)
        occ = vmap.occupied
        lo = np.maximum(idx.min(0) - 3, 0)
        hi = np.minimum(idx.max(0) + 4, vmap.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        near_static = ndimage.binary_dilation(occ[box], iterations=self.static_margin_vox) if occ[box].any() \
            else np.zeros(occ[box].shape, bool)
        loc = idx - lo
        sel = free[box][tuple(loc.T)] & ~near_static[tuple(loc.T)]
        P = pts[sel]
        if len(P) < self.min_points:
            return []
        key = np.floor(P / self.cell).astype(np.int64)
        klo = key.min(0)
        grid = np.zeros(tuple(key.max(0) - klo + 1), bool)
        grid[tuple((key - klo).T)] = True
        lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        pid = lab[tuple((key - klo).T)]
        out = []
        for k in range(1, n + 1):
            Q = P[pid == k]
            if len(Q) < self.min_points:
                continue
            ext = Q.max(0) - Q.min(0)
            if np.max(ext) > self.max_size:
                continue
            out.append(Detection3D(Q.mean(0), np.maximum(ext, 0.3), ObjectClass.ANIMAL, min(1.0, 0.3 * len(Q)),
                                   stamp, source="lidar"))
        return out


@dataclass
class LidarSpec:
    """Nominal performance used by the speed limit (calibrate on your unit)."""
    name: str = "Livox Mid-360"
    rate_hz: float = 10.0
    range_static_m: float = 40.0      # 10 % reflectivity
    range_bird_m: float = 25.0
    range_wire_m: float = 8.0
    min_range_m: float = 0.1
    latency_s: float = 0.02


# --------------------------------------------------------------------------
# Livox SDK2 UDP point stream (UNTESTED on hardware)
# --------------------------------------------------------------------------
@dataclass
class LivoxMid360:
    """Minimal reader for the Livox SDK2 point-cloud UDP packets.

    The sensor must already be configured (IP, point-cloud destination, work
    mode) with Livox Viewer 2 or the SDK. Packet layout per the SDK2
    communication protocol: 36-byte header (version u8, length u16,
    time_interval u16, dot_num u16, udp_cnt u16, frame_cnt u8, data_type u8,
    time_type u8, reserved 12 B, crc32 u32, timestamp u64), then points.
    data_type 1: int32 x, y, z in mm + u8 reflectivity + u8 tag (14 B);
    data_type 2: int16 x, y, z in cm + reflectivity + tag (8 B).
    Points are in the sensor frame: transform with the mounting extrinsics."""
    host: str = "0.0.0.0"
    port: int = 56301
    frame_s: float = 0.1
    _sock: socket.socket | None = None
    _buf: list = field(default_factory=list)
    _t0: float | None = None

    def open(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.5)

    @staticmethod
    def parse(packet: bytes) -> tuple[float, np.ndarray, np.ndarray]:
        """(timestamp s, xyz m (N,3), tag-filtered keep mask)."""
        if len(packet) < 36:
            raise ValueError("short packet")
        _ver, length, _ti, dots, _cnt, _frm, dtype, _tt = struct.unpack_from("<BHHHHBBB", packet, 0)
        ts = struct.unpack_from("<Q", packet, 28)[0] * 1e-9
        body = packet[36:length if length else None]
        if dtype == 1:
            rec = np.frombuffer(body, dtype=[("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "u1"), ("tag", "u1")],
                                count=dots)
            xyz = np.c_[rec["x"], rec["y"], rec["z"]].astype(float) / 1000.0
        elif dtype == 2:
            rec = np.frombuffer(body, dtype=[("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("r", "u1"), ("tag", "u1")],
                                count=dots)
            xyz = np.c_[rec["x"], rec["y"], rec["z"]].astype(float) / 100.0
        else:
            raise ValueError(f"unsupported Livox data type {dtype}")
        # tag bits 0-1 / 2-3: spatial / intensity confidence of noise (0 = normal)
        keep = (rec["tag"] & 0x0F) == 0
        valid = np.any(xyz != 0, axis=1)
        return ts, xyz, keep & valid

    def read_scan(self) -> tuple[float, np.ndarray]:
        """Accumulate packets into one `frame_s` scan (sensor frame)."""
        if self._sock is None:
            self.open()
        while True:
            pkt, _ = self._sock.recvfrom(2048)
            ts, xyz, keep = self.parse(pkt)
            if self._t0 is None:
                self._t0 = ts
            self._buf.append(xyz[keep])
            if ts - self._t0 >= self.frame_s:
                pts = np.vstack(self._buf) if self._buf else np.zeros((0, 3))
                stamp, self._buf, self._t0 = self._t0, [], None
                return stamp, pts
