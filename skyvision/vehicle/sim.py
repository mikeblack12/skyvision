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
class Wire:
    """A cable between two points (fence wire, guy wire, power line). Thin:
    the simulated depth sensor never sees it, like real stereo at range."""
    p0: np.ndarray
    p1: np.ndarray
    radius: float = 0.01

    def distance(self, p: np.ndarray) -> float:
        a, b = np.asarray(self.p0, float), np.asarray(self.p1, float)
        t = float(np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0.0, 1.0))
        return float(np.linalg.norm(p - (a + t * (b - a))) - self.radius)


def _ray_sphere(o: np.ndarray, d: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    oc = o - c[None]
    b = np.einsum("ij,ij->i", d, oc)
    cc = np.einsum("ij,ij->i", oc, oc) - r * r
    disc = b * b - cc
    t = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    return np.where(t > 0, t, np.inf)


@dataclass
class Bird:
    """A flying animal: straight flight with a gentle weave."""
    p0: np.ndarray
    v: np.ndarray
    radius: float = 0.2
    weave: float = 0.6          # m amplitude across the flight direction
    period: float = 2.5

    def position(self, t: float) -> np.ndarray:
        v = np.asarray(self.v, float)
        side = np.array([-v[1], v[0], 0.0])
        side /= max(np.linalg.norm(side), 1e-9)
        return np.asarray(self.p0, float) + v * t + side * self.weave * np.sin(2 * np.pi * t / self.period)


@dataclass
class World:
    cylinders: list[Cylinder] = field(default_factory=list)
    ground_z: float = 0.0
    wires: list[Wire] = field(default_factory=list)
    birds: list[Bird] = field(default_factory=list)
    t: float = 0.0

    def obstacle_distance(self, p: np.ndarray) -> float:
        """Distance to the nearest obstacle, ignoring the ground plane."""
        d = min([w.distance(p) for w in self.wires], default=np.inf)
        for c in self.cylinders:
            if p[2] <= c.height:
                d = min(d, np.hypot(p[0] - c.x, p[1] - c.y) - c.radius)
            else:   # above the top of the tree
                d = min(d, float(np.hypot(max(np.hypot(p[0] - c.x, p[1] - c.y) - c.radius, 0.0),
                                          p[2] - c.height)))
        return float(d)

    def bird_distance(self, p: np.ndarray) -> float:
        return min([float(np.linalg.norm(p - b.position(self.t)) - b.radius) for b in self.birds], default=np.inf)

    def min_distance(self, p: np.ndarray) -> float:
        d = min([p[2] - self.ground_z, self.bird_distance(p)] + [w.distance(p) for w in self.wires])
        for c in self.cylinders:
            if p[2] <= c.height:
                d = min(d, np.hypot(p[0] - c.x, p[1] - c.y) - c.radius)
        return float(d)

    def raycast(self, o: np.ndarray, d: np.ndarray, max_range: float = 200.0,
                skip: set | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Rays with their own origins: (range, what) per ray. what: -2 none,
        -1 ground, i cylinder i. Includes cylinder TOP discs (seen from above)."""
        o, d = np.asarray(o, float), np.asarray(d, float)
        t_hit = np.full(len(d), np.inf)
        which = np.full(len(d), -2)
        down = d[:, 2] < -1e-6
        t_hit[down] = (self.ground_z - o[down, 2]) / d[down, 2]
        which[down] = -1
        dxy = d[:, :2]
        a = np.einsum("ij,ij->i", dxy, dxy) + 1e-12
        for ci, c in enumerate(self.cylinders):
            if skip and ci in skip:
                continue
            oc = o[:, :2] - np.array([c.x, c.y])
            b = 2 * np.einsum("ij,ij->i", dxy, oc)
            cc = np.einsum("ij,ij->i", oc, oc) - c.radius ** 2
            disc = b * b - 4 * a * cc
            t = np.where(disc >= 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
            z = o[:, 2] + t * d[:, 2]
            t = np.where((t > 0) & np.isfinite(t) & (z >= 0) & (z <= c.height), t, np.inf)
            # top disc
            tt = np.where(down, (c.height - o[:, 2]) / np.where(down, d[:, 2], -1), np.inf)
            px = o[:, 0] + tt * d[:, 0] - c.x
            py = o[:, 1] + tt * d[:, 1] - c.y
            tt = np.where((tt > 0) & (px * px + py * py <= c.radius ** 2), tt, np.inf)
            t = np.minimum(t, tt)
            closer = t < t_hit
            which[closer] = ci
            t_hit = np.where(closer, t, t_hit)
        for bi, b in enumerate(self.birds):
            t = _ray_sphere(o, d, b.position(self.t), b.radius)
            closer = t < t_hit
            which[closer] = -10 - bi
            t_hit = np.where(closer, t, t_hit)
        t_hit[t_hit > max_range] = np.inf
        which[~np.isfinite(t_hit)] = -2
        return t_hit, which

    def survey(self, area: tuple[float, float, float, float], altitude: float = 50.0, line_spacing: float = 10.0,
               step: float = 0.3, scan_deg: float = 37.0, rays_per_line: int = 150, seed: int = 0,
               wire_pts_per_m: float = 3.0, noise_frac: float = 0.002, skip_materials=("warm_body",)
               ) -> tuple[np.ndarray, np.ndarray]:
        """Simulated airborne survey (parallel flight lines, across-track scan).
        Returns local-frame points and ASPRS classes. People are not in it
        (they move); wires are sampled along their length as survey LiDAR does."""
        rng = np.random.default_rng(seed)
        x0, x1, y0, y1 = area
        skip = {i for i, c in enumerate(self.cylinders) if c.material in skip_materials}
        pts, cls = [], []
        ang = np.deg2rad(np.linspace(-scan_deg, scan_deg, rays_per_line))
        for y in np.arange(y0, y1 + 1e-6, line_spacing):
            xs = np.arange(x0, x1, step)
            O = np.repeat(np.c_[xs, np.full(len(xs), y), np.full(len(xs), altitude)], len(ang), axis=0)
            A = np.tile(ang, len(xs)) + rng.normal(0, 0.002, len(O))
            D = np.c_[np.zeros(len(O)), np.sin(A), -np.cos(A)]
            t, w = self.raycast(O, D, skip=skip)
            hit = np.isfinite(t)
            P = O[hit] + D[hit] * (t[hit] * (1 + rng.normal(0, 0.0005, hit.sum())))[:, None]
            c = np.full(hit.sum(), 2, np.uint8)
            for ci in np.unique(w[hit]):
                if ci < 0:
                    continue
                m = self.cylinders[ci].material
                c[w[hit] == ci] = {"wood": 5, "foliage": 3, "concrete": 6, "metal": 15}.get(m, 1)
            pts.append(P)
            cls.append(c)
        for wre in self.wires:
            a, b = np.asarray(wre.p0, float), np.asarray(wre.p1, float)
            n = int(np.linalg.norm(b - a) * wire_pts_per_m)
            tt = rng.uniform(0, 1, n)
            pts.append(a[None] + tt[:, None] * (b - a)[None] + rng.normal(0, 0.02, (n, 3)))
            cls.append(np.full(n, 14, np.uint8))
        P, C = np.vstack(pts), np.concatenate(cls)
        k = int(noise_frac * len(P))       # birds, dust, multipath: classified noise by the processing software
        if k:
            Nz = np.c_[rng.uniform(x0, x1, k), rng.uniform(y0, y1, k), rng.uniform(1, altitude - 5, k)]
            P, C = np.vstack([P, Nz]), np.r_[C, np.full(k, 7, np.uint8)]
        return P, C

    def normals(self, points: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """True surface normals: up for the ground, radial for cylinders."""
        n = np.zeros((len(points), 3))
        n[:, 2] = 1.0
        cyl = ids >= 0
        if cyl.any():
            c = np.array([[self.cylinders[i].x, self.cylinders[i].y] for i in ids[cyl]])
            v = points[cyl, :2] - c
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            n[cyl] = np.c_[v, np.zeros(len(v))]
        return n

    def shadowed(self, points: np.ndarray, normals: np.ndarray, sun_dir: np.ndarray, max_dist: float = 40.0) -> np.ndarray:
        """Does anything block the sun for each point (exact ray-cylinder test)?"""
        o = points + 0.02 * normals
        d = np.asarray(sun_dir, float)
        dxy = d[:2]
        a = float(dxy @ dxy) + 1e-12
        out = np.zeros(len(points), bool)
        for c in self.cylinders:
            oc = o[:, :2] - np.array([c.x, c.y])
            b = 2 * oc @ dxy
            cc = np.einsum("ij,ij->i", oc, oc) - c.radius ** 2
            disc = b * b - 4 * a * cc
            ok = disc >= 0
            sq = np.sqrt(np.maximum(disc, 0))
            t1, t2 = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
            for t in (t1, t2):
                z = o[:, 2] + t * d[2]
                out |= ok & (t > 1e-3) & (t < max_dist) & (z >= 0) & (z <= c.height)
        return out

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
        self.ext_accel = np.zeros(3)     # external disturbance (gusts), m/s^2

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
            a = a + self.rng.normal(0, self.wind_std, 3) + self.ext_accel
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
            self.world.t = self.t
            clr = self.world.min_distance(self.p)
            self.min_clearance = min(self.min_clearance, clr)
            if clr < 0.25:   # body radius
                self.collided = True

    # ------------------------------------------------------------- sensing
    def lidar_scan(self, n_rays: int = 20000, fov_v=(-7.0, 52.0), max_range: float = 40.0, noise: float = 0.02,
                   insects: int = 0, seed_offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Mid-360-like scan: 360 deg around, -7..52 deg vertical, a different
        (non-repetitive) set of directions every scan. `insects` adds that
        many isolated spurious returns within 8 m (insects, drops, dust)."""
        rng = self.rng
        az = rng.uniform(-np.pi, np.pi, n_rays)
        el = np.deg2rad(rng.uniform(fov_v[0], fov_v[1], n_rays))
        dirs = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        o = np.broadcast_to(self.p, dirs.shape)
        t, which = self.world.raycast(o, dirs, max_range)
        hit = np.isfinite(t)
        pts = self.p + dirs[hit] * (t[hit] + rng.normal(0, noise, hit.sum()))[:, None] + self.drift
        free = self.p + dirs[~hit] * max_range + self.drift
        if insects:
            r = rng.uniform(0.5, 8.0, insects)
            u = rng.normal(size=(insects, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            pts = np.vstack([pts, self.p + u * r[:, None] + self.drift])
        self.last_lidar_ids = np.r_[which[hit], np.full(insects, -99)]
        return pts, free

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
        for bi, b in enumerate(self.world.birds):
            t = _ray_sphere(np.broadcast_to(o, dirs.shape), dirs, b.position(self.world.t), b.radius)
            closer = t < t_hit
            which[closer] = -10 - bi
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
        self.last_hit_dirs = dirs[hit]
        self.last_origin = o.copy()
        return pts, free


class SpectralCamera:
    """Simulated RGB + NIR + thermal pixels for the depth returns of the last
    scan. Each world object gets its own appearance and thermal parameters
    (drawn once). Thermal pixels follow thermal_physics with the TRUE
    geometry: sun angle on the surface, exact shadows from the trees,
    reflection of a sky whose real temperature differs from the drone's
    nominal model. Range, fog and darkness are then applied
    (perception.materials.render_pixels)."""

    def __init__(self, world: World, conditions, seed: int = 0, ground_material: str = "soil",
                 normal_noise_deg: float = 8.0):
        from ..perception import materials as M
        from ..perception import thermal_physics as TP
        self.M, self.TP = M, TP
        self.world = world
        self.cond = conditions
        self.rng = np.random.default_rng(seed + 7919)
        self.ground_material = ground_material
        self.normal_noise = np.deg2rad(normal_noise_deg)
        self.sky_zenith = float(self.rng.uniform(-42.0, -28.0))     # the real sky, unknown to the drone
        self._obj: dict[int, tuple] = {}
        self.last_normals_est: np.ndarray | None = None
        # draw every object's appearance now, in a fixed order, so two runs of the same world see the
        # same objects whatever order the drone happens to see them in
        for oid in range(-1, len(world.cylinders)):
            self._appearance(oid)

    def _appearance(self, oid: int):
        if oid not in self._obj:
            name = self.ground_material if oid < 0 else self.world.cylinders[oid].material
            self._obj[oid] = (name, self.M.sample_material_object(name, self.cond.time_of_day, self.rng,
                                                                  getattr(self.cond, "site", "default")))
        return self._obj[oid]

    def ground_dT(self) -> float:
        """True apparent temperature of open ground (what a mirror reflects from below)."""
        _, app = self._appearance(-1)
        c = self.cond
        I = self.TP.insolation(np.array([[0, 0, 1.0]]), c.sun_dir, np.array([False]), c.time_of_day,
                               c.clear_sky, c.sun_strength)
        env = self.TP.sky_dT(np.array([np.deg2rad(60.0)]), c.clear_sky, self.sky_zenith)
        return float(self.TP.apparent_dT(app[2], I, env, c.time_of_day, c.clear_sky)[0])

    def observe(self, ids: np.ndarray, ranges: np.ndarray, origin: np.ndarray | None = None,
                dirs: np.ndarray | None = None) -> np.ndarray:
        c = self.cond
        raw = np.empty((len(ids), 4))
        I_all = env_all = None
        if origin is not None and dirs is not None and len(ids):
            pts = origin[None] + dirs * ranges[:, None]
            nrm = self.world.normals(pts, ids)
            sh = self.world.shadowed(pts, nrm, c.sun_dir) if (c.time_of_day == "day" and c.clear_sky) \
                else np.zeros(len(pts), bool)
            I_all = self.TP.insolation(nrm, c.sun_dir, sh, c.time_of_day, c.clear_sky, c.sun_strength)
            env_all = self.TP.reflect_env(dirs, nrm, self.ground_dT(), c.clear_sky, self.sky_zenith)
            # the drone's normals come from its depth image: true normal plus noise
            noise = self.rng.normal(0, self.normal_noise, (len(nrm), 3))
            est = nrm + noise
            self.last_normals_est = est / np.linalg.norm(est, axis=1, keepdims=True)
            self.last_shadow_true = sh
        for oid in np.unique(ids):
            sel = ids == oid
            name, app = self._appearance(int(oid))
            raw[sel] = self.M.render_pixels(name, int(sel.sum()), ranges[sel], c, self.rng, obj=app,
                                            I=None if I_all is None else I_all[sel],
                                            env=None if env_all is None else env_all[sel])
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
