"""Point-mass multirotor simulator for software-in-the-loop tests.

First-order velocity tracking with acceleration limit, latency, wind gusts
and a VIO drift model. World obstacles are spheres and vertical cylinders
(trees, poles); `depth_points` ray-casts a forward-facing depth sensor so
the safety filter and map receive realistic, range-limited point clouds.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core.types import State, VelocityCommand
from .base import VehicleCapabilities, VehicleInterface


@dataclass
class Cylinder:
    x: float
    y: float
    radius: float
    height: float
    material: str = "wood"      # spectral material seen by the cameras (perception.materials)


@dataclass
class World:
    cylinders: list[Cylinder] = field(default_factory=list)
    ground_z: float = 0.0

    def obstacle_distance(self, p: np.ndarray) -> float:
        """Distance to the nearest obstacle, ignoring the ground plane."""
        d = np.inf
        for c in self.cylinders:
            if p[2] <= c.height:
                d = min(d, np.hypot(p[0] - c.x, p[1] - c.y) - c.radius)
            else:   # above the top of the tree
                d = min(d, float(np.hypot(max(np.hypot(p[0] - c.x, p[1] - c.y) - c.radius, 0.0),
                                          p[2] - c.height)))
        return float(d)

    def min_distance(self, p: np.ndarray) -> float:
        d = p[2] - self.ground_z
        for c in self.cylinders:
            if p[2] <= c.height:
                d = min(d, np.hypot(p[0] - c.x, p[1] - c.y) - c.radius)
        return float(d)

    @staticmethod
    def random_forest(n: int, area: tuple[float, float, float, float], seed: int = 0,
                      keep_clear: list[np.ndarray] | None = None, clear_r: float = 3.0) -> "World":
        rng = np.random.default_rng(seed)
        cyl = []
        x0, x1, y0, y1 = area
        while len(cyl) < n:
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if keep_clear and any(np.hypot(x - k[0], y - k[1]) < clear_r for k in keep_clear):
                continue
            cyl.append(Cylinder(x, y, rng.uniform(0.15, 0.5), rng.uniform(6, 15)))
        return World(cyl)


class SimVehicle(VehicleInterface):
    caps = VehicleCapabilities(velocity_setpoints=True, max_setpoint_rate_hz=100.0)

    def __init__(self, world: World, start: np.ndarray, a_max: float = 6.0, tau: float = 0.15,
                 latency: float = 0.05, dt: float = 0.01, wind_std: float = 0.3,
                 vio_drift_per_m: float = 0.005, seed: int = 0):
        self.world = world
        self.p = np.asarray(start, float).copy()
        self.v = np.zeros(3)
        self.a_max, self.tau, self.dt = a_max, tau, dt
        self.t = 0.0
        self.cmd_queue: deque[tuple[float, np.ndarray, float]] = deque()
        self.yaw_rate_cmd = 0.0
        self.max_yaw_rate = 2.0
        self.latency = latency
        self.v_cmd = np.zeros(3)
        self.rng = np.random.default_rng(seed)
        self.wind_std = wind_std
        self.drift = np.zeros(3)
        self.vio_drift_per_m = vio_drift_per_m
        self.distance_flown = 0.0
        self.collided = False
        self.min_clearance = float("inf")
        self.yaw = 0.0

    def connect(self) -> None:
        pass

    def state(self) -> State:
        sigma = 0.05 + self.vio_drift_per_m * self.distance_flown
        return State(self.t, self.p + self.drift, self.v.copy(), self.yaw,
                     np.eye(3) * sigma ** 2, gnss_valid=False)

    def true_position(self) -> np.ndarray:
        return self.p.copy()

    def send_velocity(self, cmd: VelocityCommand) -> None:
        self.cmd_queue.append((self.t + self.latency, cmd.velocity.copy(), float(cmd.yaw_rate)))

    def hold(self) -> None:
        self.cmd_queue.append((self.t + self.latency, np.zeros(3), 0.0))

    def land(self) -> None:
        self.cmd_queue.append((self.t + self.latency, np.array([0, 0, -0.5]), 0.0))

    def upload_geofence(self, polygon_enu, z_max) -> None:
        pass

    def step(self, duration: float) -> None:
        n = int(round(duration / self.dt))
        for _ in range(n):
            while self.cmd_queue and self.cmd_queue[0][0] <= self.t:
                _, self.v_cmd, self.yaw_rate_cmd = self.cmd_queue.popleft()
            a = (self.v_cmd - self.v) / self.tau
            na = np.linalg.norm(a)
            if na > self.a_max:
                a *= self.a_max / na
            a = a + self.rng.normal(0, self.wind_std, 3)
            self.v += a * self.dt
            step = self.v * self.dt
            self.p += step
            ds = float(np.linalg.norm(step))
            self.distance_flown += ds
            self.drift += self.rng.normal(0, self.vio_drift_per_m * np.sqrt(max(ds, 1e-9)), 3)
            # yaw only changes when commanded (like a real autopilot holding heading)
            yr = float(np.clip(self.yaw_rate_cmd, -self.max_yaw_rate, self.max_yaw_rate))
            self.yaw = float((self.yaw + yr * self.dt + np.pi) % (2 * np.pi) - np.pi)
            self.t += self.dt
            clr = self.world.min_distance(self.p)
            self.min_clearance = min(self.min_clearance, clr)
            if clr < 0.25:   # body radius
                self.collided = True

    # ------------------------------------------------------------- sensing
    def depth_points(self, fov_h_deg: float = 90.0, fov_v_deg: float = 60.0, n_h: int = 48,
                     n_v: int = 16, max_range: float = 20.0, noise: float = 0.02,
                     dropout: float = 0.0) -> np.ndarray:
        """Ray-cast a forward depth sensor; returns world-frame hit points."""
        return self.depth_scan(fov_h_deg, fov_v_deg, n_h, n_v, max_range, noise, dropout)[0]

    def depth_scan(self, fov_h_deg: float = 90.0, fov_v_deg: float = 60.0, n_h: int = 48,
                   n_v: int = 16, max_range: float = 20.0, noise: float = 0.02,
                   dropout: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Ray-cast a forward depth sensor (along current yaw) against the
        world. Returns (hit points, free endpoints): hits are world-frame
        points (drift applied so they are consistent with the estimated
        state); free endpoints are max-range points of rays with no return,
        standing in for sky-segmented / LiDAR no-return rays that may be
        cleared. Dropped-out rays are in neither set (unknown)."""
        yaws = self.yaw + np.deg2rad(np.linspace(-fov_h_deg / 2, fov_h_deg / 2, n_h))
        pitches = np.deg2rad(np.linspace(-fov_v_deg / 2, fov_v_deg / 2, n_v))
        Y, P = np.meshgrid(yaws, pitches)
        dirs = np.stack([np.cos(P) * np.cos(Y), np.cos(P) * np.sin(Y), np.sin(P)], -1).reshape(-1, 3)
        o = self.p
        t_hit = np.full(len(dirs), np.inf)
        which = np.full(len(dirs), -2)          # -2 nothing, -1 ground, i = cylinder i
        # ground plane
        down = dirs[:, 2] < -1e-6
        t_hit[down] = (self.world.ground_z - o[2]) / dirs[down, 2]
        which[down] = -1
        # vertical cylinders (2D ray-circle intersection, then height check)
        dxy = dirs[:, :2]
        a = np.einsum("ij,ij->i", dxy, dxy) + 1e-12
        for ci, c in enumerate(self.world.cylinders):
            oc = o[:2] - np.array([c.x, c.y])
            if np.linalg.norm(oc) - c.radius > max_range:
                continue
            b = 2 * dxy @ oc
            cc = oc @ oc - c.radius ** 2
            disc = b * b - 4 * a * cc
            ok = disc >= 0
            t = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
            t = np.where(t > 0, t, np.inf)
            fin = np.isfinite(t)
            z = np.full_like(t, -1.0)
            z[fin] = o[2] + t[fin] * dirs[fin, 2]
            t = np.where(fin & (z >= 0) & (z <= c.height), t, np.inf)
            closer = t < t_hit
            which[closer] = ci
            t_hit = np.where(closer, t, t_hit)
        hit = np.isfinite(t_hit) & (t_hit <= max_range)
        keep = np.ones(len(hit), dtype=bool)
        if dropout > 0:
            keep = self.rng.random(len(hit)) > dropout
        miss = ~hit & keep
        hit &= keep
        t_meas = t_hit[hit] * (1 + self.rng.normal(0, noise, hit.sum()))
        pts = o + dirs[hit] * t_meas[:, None] + self.drift
        free = o + dirs[miss] * max_range + self.drift
        # what each hit belongs to and its true range (for the simulated spectral cameras)
        self.last_hit_ids = which[hit]
        self.last_hit_ranges = t_hit[hit]
        return pts, free


class SpectralCamera:
    """Simulated RGB + NIR + thermal pixels for the depth returns of the last
    scan: each world object gets its own material appearance (drawn once),
    then range, fog and darkness are applied (perception.materials.render_pixels)."""

    def __init__(self, world: World, conditions, seed: int = 0, ground_material: str = "soil"):
        from ..perception import materials as M
        self.M = M
        self.world = world
        self.cond = conditions
        self.rng = np.random.default_rng(seed + 7919)
        self.ground_material = ground_material
        self._obj: dict[int, tuple] = {}

    def _appearance(self, oid: int):
        if oid not in self._obj:
            name = self.ground_material if oid < 0 else self.world.cylinders[oid].material
            self._obj[oid] = (name, self.M.sample_material_object(name, self.cond.time_of_day, self.rng))
        return self._obj[oid]

    def observe(self, ids: np.ndarray, ranges: np.ndarray) -> np.ndarray:
        raw = np.empty((len(ids), 4))
        for oid in np.unique(ids):
            sel = ids == oid
            name, app = self._appearance(int(oid))
            raw[sel] = self.M.render_pixels(name, int(sel.sum()), ranges[sel], self.cond, self.rng, obj=app)
        return raw

    def truth(self, ids: np.ndarray) -> np.ndarray:
        """True material index per hit (for scoring)."""
        return np.array([self.M.INDEX[self._appearance(int(i))[0]] for i in ids], int)


class VirtualDepthSensor:
    """Forward depth sensor ray-cast against a virtual `World` at an
    externally supplied pose. Used to fly a REAL flight stack (PX4 SITL/SIH or
    Gazebo) through virtual obstacles: the autopilot provides physics and
    state estimation, this provides the obstacle returns."""

    def __init__(self, world: World, seed: int = 0, noise: float = 0.02):
        self._shell = SimVehicle(world, np.zeros(3), seed=seed)
        self.noise = noise

    def scan(self, position: np.ndarray, yaw: float, **kw) -> tuple[np.ndarray, np.ndarray]:
        self._shell.p = np.asarray(position, float).copy()
        self._shell.yaw = float(yaw)
        self._shell.drift = np.zeros(3)
        kw.setdefault("noise", self.noise)
        return self._shell.depth_scan(**kw)

    def clearance(self, position: np.ndarray) -> float:
        """Clearance to obstacles (trees), ignoring the ground: landing is not a collision."""
        return self._shell.world.obstacle_distance(np.asarray(position, float))
