"""Survey LiDAR maps (LAS / LAZ) as SkyVision's remembered map.

A survey-grade scanner (e.g. a Phoenix LiDAR Systems payload) produces a
dense, classified, georeferenced point cloud after processing. Imported
here it becomes the same kind of map prior a successful flight leaves
behind, so the very FIRST autonomous flight already flies a straightened,
smoothed, speed-planned route through known space, and wires the cameras
can barely see are known in advance.

    pts, cls = read_las("site.las")                 # LAZ needs `pip install laspy[lazrs]`
    local = to_local(pts, origin=(E0, N0, H0), yaw_deg=0.0)   # survey frame -> drone local ENU
    snap, hazards = survey_snapshot(local, cls, grid_like=autonomy.map)
    mem = memory_from_survey(snap, start, goal, autonomy.map, hazards)
    autonomy.use_memory(mem); autonomy.set_static_hazards(hazards)

What is "known free": a survey sees from above, so the space ABOVE the top
return in each column is free. Below the top return is left unknown (under
a closed canopy the survey cannot vouch for open space). Live sensing overrides the prior
everywhere it looks, except survey wires, which are kept as standing
hazards (live depth rays pass near a 1 cm wire without hitting it and would
otherwise erase it from the map).

Classes (ASPRS LAS 1.4): 2 ground, 3-5 vegetation, 6 building, 7 and 18
noise (dropped), 9 water, 13 wire guard, 14 wire conductor, 15 transmission
tower, 16 wire connector, 17 bridge deck.

Georeferencing: `origin` is the drone's local-frame origin (usually home,
or the PX4/ArduPilot EKF origin) in the survey's projected coordinates.
`yaw_deg` rotates survey grid north onto the local frame's +y (map grid
convergence, typically under 3 deg); errors here shift every obstacle, so
check the alignment on a known feature before flight.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

NOISE = (7, 18)
GROUND = (2,)
WIRES = (13, 14, 16)
TOWERS = (15,)


# --------------------------------------------------------------------------
# LAS reading / writing (no dependencies; LAZ through laspy if installed)
# --------------------------------------------------------------------------
def read_las(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(N,3) float64 coordinates and (N,) uint8 classification."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:4] != b"LASF":
        raise ValueError(f"{path} is not a LAS/LAZ file")
    fmt_byte = raw[104]
    if path.suffix.lower() == ".laz" or fmt_byte & 0x80:
        try:
            import laspy
        except ImportError as e:
            raise RuntimeError("LAZ is compressed: install laspy with a LAZ backend "
                               "(pip install 'laspy[lazrs]') or export LAS from your processing software") from e
        las = laspy.read(str(path))
        return np.c_[las.x, las.y, las.z].astype(float), np.asarray(las.classification, np.uint8)
    vmin = raw[25]
    offset_pts = struct.unpack_from("<I", raw, 96)[0]
    fmt = fmt_byte & 0x3F
    rec_len = struct.unpack_from("<H", raw, 105)[0]
    n = struct.unpack_from("<I", raw, 107)[0]
    if vmin >= 4 and n == 0:
        n = struct.unpack_from("<Q", raw, 247)[0]
    scale = np.array(struct.unpack_from("<3d", raw, 131))
    off = np.array(struct.unpack_from("<3d", raw, 155))
    buf = np.frombuffer(raw, np.uint8, count=n * rec_len, offset=offset_pts).reshape(n, rec_len)
    xyz = buf[:, :12].copy().view("<i4").reshape(n, 3).astype(float) * scale + off
    cls = (buf[:, 16] if fmt >= 6 else buf[:, 15] & 0x1F).astype(np.uint8)
    return xyz, cls


def write_las(path: str | Path, xyz: np.ndarray, cls: np.ndarray, scale: float = 0.001) -> Path:
    """Minimal LAS 1.2, point format 0 (for tests and simulated surveys)."""
    xyz = np.asarray(xyz, float)
    n = len(xyz)
    off = np.floor(xyz.min(0)) if n else np.zeros(3)
    q = np.round((xyz - off) / scale).astype("<i4")
    hdr = bytearray(227)
    hdr[0:4] = b"LASF"
    hdr[24], hdr[25] = 1, 2
    hdr[26:58] = b"SkyVision".ljust(32, b"\0")
    hdr[58:90] = b"simulated survey".ljust(32, b"\0")
    struct.pack_into("<H", hdr, 94, 227)
    struct.pack_into("<I", hdr, 96, 227)
    struct.pack_into("<I", hdr, 100, 0)
    hdr[104] = 0
    struct.pack_into("<H", hdr, 105, 20)
    struct.pack_into("<I", hdr, 107, n)
    struct.pack_into("<3d", hdr, 131, scale, scale, scale)
    struct.pack_into("<3d", hdr, 155, *off)
    mx, mn = (xyz.max(0), xyz.min(0)) if n else (np.zeros(3), np.zeros(3))
    struct.pack_into("<6d", hdr, 179, mx[0], mn[0], mx[1], mn[1], mx[2], mn[2])
    rec = np.zeros(n, dtype=[("xyz", "<i4", 3), ("intensity", "<u2"), ("ret", "u1"), ("cls", "u1"),
                             ("angle", "i1"), ("user", "u1"), ("src", "<u2")])
    rec["xyz"] = q
    rec["ret"] = 0x09
    rec["cls"] = np.asarray(cls, np.uint8) & 0x1F
    path = Path(path)
    path.write_bytes(bytes(hdr) + rec.tobytes())
    return path


# --------------------------------------------------------------------------
# frames and map building
# --------------------------------------------------------------------------
def to_local(xyz: np.ndarray, origin, yaw_deg: float = 0.0) -> np.ndarray:
    """Survey (projected E, N, H) -> local ENU of the drone."""
    d = np.asarray(xyz, float) - np.asarray(origin, float)[None]
    a = np.deg2rad(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    return np.c_[c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]]


def survey_snapshot(points: np.ndarray, cls: np.ndarray, grid_like, wire_extra: float = 0.6,
                    hazard_step: float = 0.25) -> tuple[dict, np.ndarray]:
    """Voxel prior on the grid of `grid_like` (a VoxelMap: origin, res, shape)
    and standing hazards (N,4: x, y, z, extra clearance) for wires/towers."""
    origin = np.asarray(grid_like.origin, float)
    res = float(grid_like.res)
    shape = np.asarray(grid_like.shape, int)
    keep = ~np.isin(cls, NOISE)
    P, C = np.asarray(points, float)[keep], np.asarray(cls)[keep]
    idx = np.floor((P - origin) / res).astype(int)
    ok = np.all((idx >= 0) & (idx < shape), axis=1)
    idx, C = idx[ok], C[ok]
    occ = np.zeros(shape, bool)
    occ[tuple(idx.T)] = True
    obs = occ.copy()
    # free space a survey actually saw: everything above the top return of each column.
    # (Gaps between returns are NOT assumed free: without the sensor trajectory a gap could
    # be an unsampled trunk. Under a closed canopy the space stays unknown.)
    col_any = occ.any(axis=2)
    if col_any.any():
        top = shape[2] - 1 - np.argmax(occ[:, :, ::-1], axis=2)
        zz = np.arange(shape[2])[None, None, :]
        obs |= col_any[:, :, None] & (zz >= top[:, :, None])
    hz = []
    for group, extra in ((WIRES, wire_extra), (TOWERS, wire_extra)):
        sel = np.isin(np.asarray(cls)[keep][ok], group)
        if sel.any():
            pts = P[ok][sel]
            # thin to one hazard point per `hazard_step` cell
            key = np.floor(pts / hazard_step).astype(np.int64)
            _, first = np.unique(key, axis=0, return_index=True)
            hz.append(np.c_[pts[first], np.full(len(first), extra)])
    hazards = np.vstack(hz) if hz else np.zeros((0, 4))
    snap = {"origin": origin.copy(), "res": res, "shape": shape.copy(),
            "occupied": np.packbits(occ.ravel()), "observed": np.packbits(obs.ravel())}
    return snap, hazards


def memory_from_survey(snap: dict, start, goal, grid_like, hazards: np.ndarray | None = None,
                       inflate: float = 1.35, anchor: dict | None = None):
    """A RouteMemory that never flew: the route is planned through the survey map."""
    from ..core.config import MapConfig
    from ..planning.global_planner import GlobalPlanner
    from ..planning.route_memory import RouteMemory
    from .voxel_map import VoxelMap
    cfg = MapConfig(resolution=float(grid_like.res), size_xy=float(grid_like.shape[0] * grid_like.res),
                    size_z=float(grid_like.shape[2] * grid_like.res))
    vm = VoxelMap(cfg, origin=np.asarray(grid_like.origin, float))
    vm.apply_prior(snap)
    gp = GlobalPlanner(vm, inflate=inflate, unknown_cost=4.0)
    gp.hazards = hazards
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    path = gp.plan(start, goal)
    if not path:
        raise RuntimeError("no route through the survey map between start and goal")
    path = np.vstack([start[None], np.array(path), goal[None]])
    path[:, 2] = start[2]
    return RouteMemory(start, goal, path, snap, anchor or {"source": "survey"}, [], float("inf"))
