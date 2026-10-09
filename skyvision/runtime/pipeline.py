"""Autonomy pipeline: wires world model, planning and safety together.

Rates (driven by the caller / ROS 2 executors):
    perception_update()  15-30 Hz   map integration, tracking, health
    plan_step()          20 Hz      local trajectory (or exploration goal)
    control_step()       100 Hz     MPC -> geofence + CBF filter -> vehicle

The CBF filter always uses the latest RAW depth points, not the map, so a
mapping or planning fault cannot disable obstacle braking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.config import Config
from ..core.types import Detection3D, HealthReport, IntegrityLevel, ObjectClass, Trajectory, VelocityCommand
from ..mapping.change_detection import ChangeDetector
from ..mapping.material_map import MaterialMap
from ..perception.materials import MaterialClassifier
from ..perception.lidar import MovingObjectDetector, NoiseFilter
from ..planning.speed_governor import SpeedDecision, braking_from_rotors, max_safe_speed, suite_cap
from ..perception.thermal_patterns import (PatternModel, ThermalContext, ThermalObjects, estimate_geometry,
                                          shadow_from_map)
from ..mapping.voxel_map import VoxelMap
from ..perception.tracker import Tracker3D
from ..planning.exploration import Breadcrumbs, Explorer
from ..planning.global_planner import GlobalPlanner
from ..planning.local_planner import LocalPlanner, PlannerInput
from ..planning.mpc import TrackingMPC
from ..planning.route_memory import MemoryFollower, OptimizerConfig, RouteMemory, RouteReference, optimise_route
from ..planning.speed_governor import SpeedGovernor
from ..safety.cbf import CBFSafetyFilter
from ..safety.geofence import Geofence
from ..safety.supervisor import Action, Directive, Supervisor
from ..vehicle.base import VehicleInterface
from .logger import EventLogger


@dataclass
class Telemetry:
    level: IntegrityLevel = IntegrityLevel.NOMINAL
    speed_cap: float = 0.0
    cbf_active: bool = False
    plan_label: str = ""
    action: str = ""
    reasons: list[str] = field(default_factory=list)


class Autonomy:
    def __init__(self, cfg: Config, vehicle: VehicleInterface, geofence: Geofence | None = None,
                 logger: EventLogger | None = None, robot_radius: float = 0.4,
                 map_center: np.ndarray | None = None):
        self.cfg = cfg
        self.vehicle = vehicle
        origin = None
        if map_center is not None:   # centre the map horizontally on e.g. the take-off point
            c = np.asarray(map_center, float)
            origin = np.array([c[0] - cfg.map.size_xy / 2, c[1] - cfg.map.size_xy / 2, 0.0])
        self.map = VoxelMap(cfg.map, origin=origin)
        self.tracker = Tracker3D()
        self.governor = SpeedGovernor(cfg.governor)
        self.planner = LocalPlanner(cfg.planner, robot_radius=robot_radius,
                                    a_max=min(cfg.governor.max_decel, 4.0), latency=cfg.governor.latency)
        self.mpc = TrackingMPC(a_max=cfg.governor.max_decel)
        self.cbf = CBFSafetyFilter(robot_radius=robot_radius, margin=cfg.safety.cbf_margin,
                                   gamma=cfg.safety.cbf_gamma, a_max=cfg.governor.max_decel)
        self.geofence = geofence
        self.supervisor = Supervisor(cfg.safety)
        self.explorer = Explorer(self.map)
        # all layers derive their clearance from the safety filter's margin
        # so every plan is one the filter will actually execute
        self.planner.hard_clearance = self.cbf.d_min + 0.15
        self.global_planner = GlobalPlanner(self.map, inflate=self.cbf.d_min + 0.35)
        self.global_period = 0.5
        self._last_global = -1e9
        self.crumbs = Breadcrumbs()
        self.logger = logger
        self.goal: np.ndarray | None = None
        self.exploring = False
        self.trajectory: Trajectory | None = None
        self.raw_points = np.zeros((0, 3))
        self.health = HealthReport(stamp=0.0)
        self.directive: Directive | None = None
        self.prev_cmd = np.zeros(3)
        self.telemetry = Telemetry()
        self._return_path: list[np.ndarray] = []
        self.conditions: dict = {}
        # route memory (teach and repeat)
        self.memory: RouteMemory | None = None
        self.memory_ref: RouteReference | None = None
        self.memory_follower: MemoryFollower | None = None
        self.flown: list[np.ndarray] = []
        self.changes: ChangeDetector | None = None
        self.early_change_reaction = True     # react to changes seen ahead, not only when blocked
        self.change_lookahead_m = 25.0
        self.change_reactions = 0
        self._change_hold = False
        self._last_disappeared_scan = -1e9
        # spectral materials (optional): per-point extra clearance for people / metal
        self.materials: MaterialMap | None = None
        self.raw_extra: np.ndarray | None = None
        self.hazards = np.zeros((0, 4))
        self.static_hazards = np.zeros((0, 4))     # e.g. wires from a survey map: never cleared by live rays
        # all-sensor speed limit (planning.speed_governor.suite_cap); None = classic depth-range limit
        self.sensor_status: list | None = None
        self.required_classes: tuple = ("static",)
        self.speed_decision: SpeedDecision | None = None
        # rotor telemetry -> usable braking
        self.rpm_max: float | None = None
        self.rpm_hover: float | None = None
        # real-time LiDAR
        self.lidar_filter = NoiseFilter()
        self.moving = MovingObjectDetector()
        self.lidar_points = np.zeros((0, 3))
        self._lidar_stamp = -1e9
        self._pending_dets: list = []
        self.lidar_noise_dropped = 0
        # give way to birds and other flying animals
        self.give_way_m = 6.0
        self.give_way_speed = 1.5
        self.give_way_cycles = 0
        self.escape_cycles = 0
        self.escape_speed = 3.5          # m/s sideways/down out of a bird's path
        self.escape_miss_m = 2.5         # act when a bird would pass closer than this...
        self.escape_horizon_s = 2.0      # ...within this many seconds
        self.escape_min_z = 2.5          # m (local frame): below this an escape stays level instead of diving
        self._last_prune = -1e9

    # ------------------------------------------------------------ LiDAR
    def lidar_update(self, stamp: float, sensor_origin: np.ndarray, points: np.ndarray,
                     free_endpoints: np.ndarray | None = None) -> None:
        """One real-time LiDAR scan (world frame, de-skewed). Insect / dust /
        rain returns are dropped, flying animals in known-free space become
        tracker detections, and the clean scan feeds the map and the safety
        filter."""
        try:
            keep = self.lidar_filter(points, sensor_origin)
        except TypeError:
            keep = self.lidar_filter(points)
        self.lidar_noise_dropped += int((~keep).sum())
        pts = points[keep]
        self._pending_dets += self.moving.detect(pts, self.map, stamp)
        self.map.set_focus(sensor_origin)
        sub = pts if len(pts) <= 6000 else pts[np.random.default_rng(int(stamp * 1000)).choice(len(pts), 6000, False)]
        fe = free_endpoints
        if fe is not None and len(fe) > 6000:
            fe = fe[np.random.default_rng(int(stamp * 1000) + 1).choice(len(fe), 6000, False)]
        self.map.integrate(sensor_origin, sub, None, fe)
        self.lidar_points, self._lidar_stamp = pts, stamp

    def update_rotors(self, rpms, rpm_max: float, accel_norm: float) -> None:
        """Motor speeds from ESC telemetry (PX4 ESC_STATUS / ArduPilot
        ESC_TELEMETRY). Near-hover samples give the hover rpm, which tells how
        much thrust is left for braking (payload, wind, air density, battery)."""
        self.rpm_max = float(rpm_max)
        if accel_norm < 0.7 and len(rpms):
            m = float(np.mean(rpms))
            self.rpm_hover = m if self.rpm_hover is None else 0.95 * self.rpm_hover + 0.05 * m

    def braking(self) -> float:
        a = self.cfg.governor.max_decel
        if self.rpm_hover and self.rpm_max:
            a = min(a, braking_from_rotors(self.rpm_hover, self.rpm_max))
        return float(a)

    def _give_way(self, pos: np.ndarray, vel: np.ndarray, horizon: float = 3.0) -> bool:
        """Will a tracked flying animal pass within `give_way_m` in the next seconds?"""
        t = np.linspace(0, horizon, 31)[:, None]
        for tr in self.tracker.confirmed():
            if tr.cls != ObjectClass.ANIMAL:
                continue
            d = np.linalg.norm((pos + vel * t) - (tr.position + tr.velocity * t), axis=1)
            if d.min() < self.give_way_m:
                return True
        return False

    def _escape(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray | None:
        """Velocity out of a fast-approaching bird's path, or None. Uses tracks
        after 2 detections (a head-on bird closes at 10+ m/s: waiting for
        full confirmation costs metres). Moves away from where the bird will
        pass, biased downward when there is height to spare (birds tend to climb
        away), at `escape_speed`;
        the safety filter still keeps the drone off static obstacles."""
        best = None
        for tr in self.tracker.tracks:
            if tr.cls != ObjectClass.ANIMAL or tr.hits < 2 or np.linalg.norm(tr.velocity) < 2.0:
                continue
            rp, rv = tr.position - pos, tr.velocity - vel
            vv = float(rv @ rv)
            if vv < 1e-6:
                continue
            t = float(np.clip(-(rp @ rv) / vv, 0.0, self.escape_horizon_s))
            miss = rp + rv * t
            if np.linalg.norm(miss) < self.escape_miss_m and (-(rp @ rv) / vv) <= self.escape_horizon_s:
                if best is None or t < best[0]:
                    best = (t, miss, rv)
        if best is None:
            return None
        _, miss, rv = best
        away = -miss
        # remove the component along the bird's relative motion: sidestep, not race it
        u = rv / np.linalg.norm(rv)
        away = away - (away @ u) * u
        if np.linalg.norm(away) < 0.3:                       # dead centre: pick a side, and go down
            away = np.cross(u, [0.0, 0.0, 1.0])
            if np.linalg.norm(away) < 1e-6:
                away = np.array([1.0, 0.0, 0.0])
        away = away / np.linalg.norm(away)
        if pos[2] > self.escape_min_z:
            away = away + np.array([0.0, 0.0, -0.4])
        else:
            away[2] = max(away[2], 0.0)
        return self.escape_speed * away / np.linalg.norm(away)

    def set_static_hazards(self, hazards: np.ndarray) -> None:
        """Known hazards (x, y, z, extra clearance) that must be respected even
        when live sensors cannot see them, e.g. surveyed wires. The planners
        keep `extra` more room, and the safety filter treats nearby ones as
        if the depth sensor had returned them."""
        self.static_hazards = np.asarray(hazards, float).reshape(-1, 4)
        self.hazards = np.vstack([self.materials.hazards() if self.materials is not None else np.zeros((0, 4)),
                                  self.static_hazards])

    def enable_materials(self, classifier: MaterialClassifier, ground_z: float | None = None,
                         thermal_context: ThermalContext | None = None) -> MaterialMap:
        """Spectral materials; with `thermal_context` (sun, sky, time of day)
        also temperature patterns. Then the posterior passed to
        perception_update must be computed WITHOUT the thermal channel and the
        thermal readings go in `thermal_obs`."""
        self.materials = MaterialMap(classifier, ground_z=ground_z)
        if thermal_context is not None:
            self.materials.patterns = ThermalObjects(PatternModel())
            self.materials.context = thermal_context
        self._ground_dT: float | None = None
        return self.materials

    def _thermal_inputs(self, sensor_origin: np.ndarray, pts: np.ndarray, thermal_obs: np.ndarray,
                        normals: np.ndarray) -> tuple:
        """Sunlight and reflected temperature per point, as the drone estimates them."""
        ctx = self.materials.context
        y, sg = thermal_obs[:, 0], thermal_obs[:, 1]
        gz = self.materials.ground_z
        if gz is not None:
            g = (pts[:, 2] < gz + self.materials.ground_band) & np.isfinite(y)
            if g.sum() > 10:
                m = float(np.median(y[g]))
                self._ground_dT = m if self._ground_dT is None else 0.9 * self._ground_dT + 0.1 * m
        ground = self._ground_dT if self._ground_dT is not None else 0.0
        if ctx.time_of_day == "day" and ctx.clear_sky:
            sh = shadow_from_map(pts, normals, ctx.sun_dir, self.map.occupied, self.map.origin, self.map.res)
        else:
            sh = np.zeros(len(pts), bool)
        I, env = estimate_geometry(pts, normals, sensor_origin, ctx, ground, sh)
        sigma = np.sqrt(sg ** 2 + self.materials.patterns.model.model_sigma ** 2)
        return y, sigma, I, env

    # -------------------------------------------------------- route memory
    def use_memory(self, mem: RouteMemory, opt: OptimizerConfig | None = None) -> RouteReference:
        """Load a remembered route: map prior + optimised reference path."""
        self.memory = mem
        self.map.apply_prior(mem.map_snapshot)
        opt = opt or OptimizerConfig(v_max=self.cfg.governor.absolute_max_speed,
                                     clearance=self.planner.hard_clearance + 0.45,
                                     min_clearance=self.planner.hard_clearance + 0.15)
        self.memory_ref = optimise_route(mem, self.map, opt)
        self.memory_follower = MemoryFollower(self.memory_ref)
        self.changes = ChangeDetector.from_snapshot(self.map, mem.map_snapshot)
        return self.memory_ref

    def _change_ahead(self, pos: np.ndarray) -> bool:
        """Is something NEW (not in memory) close to the route in the next
        `change_lookahead_m`? Then leave the remembered route now and let the
        normal planner, which sees the new object in the live map, go around
        it early instead of discovering it when the 3 s check fails."""
        if self.changes is None or not self.early_change_reaction or not self.changes.appeared():
            return False
        ref, f = self.memory_ref, self.memory_follower
        s0, lateral = ref.locate(pos, near_s=f.s_now)
        if lateral <= f.rejoin:
            f.s_now = s0
        ahead = ref.points[(ref.s >= f.s_now) & (ref.s <= f.s_now + self.change_lookahead_m)]
        if not len(ahead):
            return False
        return bool(self.changes.near_route(ahead, self.planner.hard_clearance + 0.5))

    def remember(self, run_time: float, anchor: dict | None = None) -> RouteMemory:
        """Memory to save after a SUCCESSFUL run (first run or an update)."""
        path = np.array(self.flown) if self.flown else np.array([self.vehicle.state().position])
        if self.goal is not None:
            path = np.vstack([path, self.goal[None]])
        if self.memory is not None:
            return self.memory.updated_with(path, run_time, self.map)
        return RouteMemory.first(path[0], self.goal if self.goal is not None else path[-1], path, run_time,
                                 self.map, anchor)

    # --------------------------------------------------------------- goals
    def set_goal(self, goal: np.ndarray) -> None:
        self.goal = np.asarray(goal, float)
        self.exploring = False

    def start_exploration(self) -> None:
        self.exploring = True

    # ---------------------------------------------------------- perception
    def perception_update(self, stamp: float, sensor_origin: np.ndarray, points_world: np.ndarray,
                          detections: list[Detection3D], health: HealthReport,
                          semantic_cost: np.ndarray | None = None,
                          free_endpoints: np.ndarray | None = None,
                          material_posterior: np.ndarray | None = None,
                          thermal_obs: np.ndarray | None = None, normals: np.ndarray | None = None) -> None:
        """`material_posterior` (N, n_materials), aligned with `points_world`,
        comes from perception.materials.MaterialClassifier.posterior.
        `thermal_obs` (N, 2) = corrected thermal reading and its sigma, and
        `normals` (N, 3) from the depth image, feed the temperature patterns."""
        self.raw_points = points_world
        self.raw_extra = None
        if self.materials is not None and material_posterior is not None and len(points_world):
            thermal = None
            if self.materials.patterns is not None and thermal_obs is not None and normals is not None:
                thermal = self._thermal_inputs(sensor_origin, points_world, thermal_obs, normals)
            self.raw_extra = self.materials.update(stamp, points_world, material_posterior, thermal)
            if stamp - self._last_prune >= 1.0:
                self.materials.prune(stamp)
                self._last_prune = stamp
            self.hazards = np.vstack([self.materials.hazards(), self.static_hazards])
        static = points_world
        if len(points_world) > 4000:   # bound integration cost
            idx = np.random.default_rng(int(stamp * 1000)).choice(len(points_world), 4000, replace=False)
            static = points_world[idx]
            semantic_cost = None if semantic_cost is None else semantic_cost[idx]
        self.map.set_focus(sensor_origin)
        self.map.integrate(sensor_origin, static, semantic_cost, free_endpoints)
        if self.changes is not None:
            self.changes.update(stamp, points_world)
            if stamp - self._last_disappeared_scan >= 1.0:
                self.changes.scan_disappeared(stamp)
                self._last_disappeared_scan = stamp
        st = self.vehicle.state()
        dets, self._pending_dets = list(detections) + self._pending_dets, []
        self.tracker.update(dets, stamp, ego_pos=st.position)
        prev_level = self.supervisor.level
        self.health = health
        self.directive = self.supervisor.step(health, localized=health.vio > self.cfg.safety.vio_fail)
        if self.logger is not None:
            self.logger.record("health", stamp, health)
            if self.directive.level < prev_level:
                self.logger.trigger(stamp, ["integrity_downgrade"], {"reasons": self.directive.reasons})

    # ------------------------------------------------------------ planning
    def _speed_cap(self) -> float:
        g = self.cfg.governor
        if self.sensor_status:
            self.speed_decision = suite_cap(self.sensor_status, self.required_classes, self.braking(),
                                            g.latency, g.margin, g.absolute_max_speed)
            cap = max(self.speed_decision.cap, g.min_speed)
        else:
            r = self.governor.effective_range(self.health, **self.conditions)
            cap = float(min(max(max_safe_speed(r, self.braking(), g.latency, g.margin), g.min_speed),
                            g.absolute_max_speed))
        cap *= getattr(self.vehicle.caps, "speed_cap_scale", 1.0)
        d = self.directive
        if d is not None:
            cap *= d.speed_scale if d.speed_scale > 0 else 1.0
            if d.speed_ceiling is not None:
                cap = min(cap, d.speed_ceiling)
        return float(cap)

    def plan_step(self, stamp: float) -> Trajectory | None:
        st = self.vehicle.state()
        self.crumbs.update(st.position)
        d = self.directive
        goal = self.goal
        if d is not None and d.action == Action.RETURN_BREADCRUMBS:
            if not self._return_path:
                self._return_path = self.crumbs.return_path()
            while self._return_path and np.linalg.norm(self._return_path[0] - st.position) < 1.0:
                self._return_path.pop(0)
            goal = self._return_path[0] if self._return_path else st.position
        elif self.exploring and (d is None or d.explore_allowed):
            fg = self.explorer.next_goal(st.position, st.yaw)
            goal = fg.position if fg is not None else st.position
        if goal is None:
            return None
        if not self.flown or np.linalg.norm(st.position - self.flown[-1]) >= 0.5:
            self.flown.append(st.position.copy())
        cap = self._speed_cap()
        if self._give_way(st.position, st.velocity):
            cap = min(cap, self.give_way_speed)
            self.give_way_cycles += 1
        # remembered route: follow it while the next seconds are clear in the LIVE world
        change_ahead = False
        if self.memory_follower is not None:
            change_ahead = self._change_ahead(st.position)
            if change_ahead and not self._change_hold:
                self.change_reactions += 1
            self._change_hold = change_ahead
        if (self.memory_follower is not None and self.goal is not None and goal is self.goal and not change_ahead
                and (d is None or d.action in (Action.CONTINUE, Action.SLOW))):
            tr = self.memory_follower.trajectory(st.position, st.velocity, cap, stamp)
            if tr is not None and self.memory_follower.validate(tr, self.map, self.planner.hard_clearance,
                                                                 self.tracker.confirmed(),
                                                                 self.cfg.planner.clearance_people,
                                                                 hazards=self.hazards):
                self.trajectory = tr
                self.planner.last_best = None
                self.telemetry.plan_label = tr.label
                self.telemetry.speed_cap = cap
                return tr
        # global route (2 Hz) -> intermediate goal for the local planner
        if stamp - self._last_global >= self.global_period:
            self.global_planner.hazards = self.hazards
            self.global_planner.plan(st.position, goal)
            self._last_global = stamp
        final_goal = goal
        goal = self.global_planner.local_goal(st.position, goal)
        ctg = self.global_planner.cost_to_go if self.global_planner.ctg is not None else None
        inp = PlannerInput(st.position, st.velocity, goal, cap, self.tracker.confirmed(),
                           prev_velocity_cmd=self.prev_cmd, cost_to_go=ctg, final_goal=final_goal,
                           route=self.global_planner.path or None, hazards=self.hazards)
        self.trajectory = self.planner.plan(inp, self.map, t_now=stamp)
        self.telemetry.plan_label = self.trajectory.label or ""
        self.telemetry.speed_cap = cap
        return self.trajectory

    # ------------------------------------------------------------- control
    yaw_gain = 2.0               # 1/s
    max_yaw_rate = 1.5           # rad/s
    sensor_half_fov = np.deg2rad(45.0)
    blind_speed = 0.5            # m/s allowed outside the sensed cone

    def _heading_and_visibility(self, v: np.ndarray, yaw: float) -> tuple[np.ndarray, float]:
        """Keep the forward depth sensor pointed where the vehicle goes.

        * yaw toward the horizontal direction of travel;
        * perception-aware speed limit: horizontal motion outside the sensed
          cone (minus a 10 deg margin) is limited to `blind_speed`, because
          the vehicle would be flying into space it cannot currently see.
        """
        vh = v[:2]
        sp = float(np.linalg.norm(vh))
        if sp < 0.3:
            return v, 0.0
        desired = float(np.arctan2(vh[1], vh[0]))
        err = (desired - yaw + np.pi) % (2 * np.pi) - np.pi
        yaw_rate = float(np.clip(self.yaw_gain * err, -self.max_yaw_rate, self.max_yaw_rate))
        if abs(err) > self.sensor_half_fov - np.deg2rad(10.0) and sp > self.blind_speed:
            v = v.copy()
            v[:2] *= self.blind_speed / sp
        return v, yaw_rate

    def control_step(self, stamp: float) -> VelocityCommand:
        st = self.vehicle.state()
        d = self.directive
        if d is not None and d.action in (Action.HOVER, Action.HANDOFF_FC):
            nominal = VelocityCommand(stamp, np.zeros(3), source="supervisor_hold")
        elif d is not None and d.action == Action.SCAN:
            nominal = VelocityCommand(stamp, np.zeros(3), yaw_rate=0.6, source="supervisor_scan")
        elif d is not None and d.action == Action.LAND_IN_PLACE:
            nominal = VelocityCommand(stamp, np.array([0.0, 0.0, -0.5]), source="supervisor_land")
        elif self.trajectory is None:
            nominal = VelocityCommand(stamp, np.zeros(3), source="no_plan")
        else:
            v = self.mpc.velocity_setpoint(st.position, st.velocity, self.trajectory, stamp)
            v, yaw_rate = self._heading_and_visibility(v, st.yaw)
            nominal = VelocityCommand(stamp, v, yaw_rate=yaw_rate, source="mpc")
        esc = self._escape(st.position, st.velocity)
        if esc is not None and (d is None or d.action not in (Action.LAND_IN_PLACE,)):
            nominal = VelocityCommand(stamp, esc, source="bird_escape")
            self.escape_cycles += 1
        extra = []
        if self.geofence is not None:
            extra = self.geofence.constraints(st.position, st.position_sigma())
        pts, margins = self.raw_points, self.raw_extra
        if len(self.lidar_points) and stamp - self._lidar_stamp < 0.3:
            base = np.zeros(len(pts)) if margins is None else margins
            pts = np.vstack([pts, self.lidar_points])
            margins = np.r_[base, np.zeros(len(self.lidar_points))] if margins is not None else None
        if len(self.static_hazards):
            near = np.linalg.norm(self.static_hazards[:, :3] - st.position[None], axis=1) < self.cbf.influence + 3.0
            if near.any():
                base = np.zeros(len(pts)) if margins is None else margins
                pts = np.vstack([pts, self.static_hazards[near, :3]])
                margins = np.r_[base, self.static_hazards[near, 3]]
        safe = self.cbf.filter(nominal, st.position, pts, extra=extra,
                               speed_cap=max(self._speed_cap(), 0.0) if nominal.source == "mpc" else None,
                               extra_margin=margins)
        if self.cbf.last_active and self.logger is not None:
            self.logger.trigger(stamp, ["cbf_intervened"], {"nominal": nominal.velocity.tolist()})
        self.vehicle.send_velocity(safe)
        self.vehicle.heartbeat()
        self.prev_cmd = safe.velocity.copy()
        self.telemetry.cbf_active = self.cbf.last_active
        if d is not None:
            self.telemetry.level, self.telemetry.action, self.telemetry.reasons = d.level, d.action.value, d.reasons
        return safe
