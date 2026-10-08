"""Navigation RL environment (Gymnasium-compatible API, no hard dependency).

The policy sees perception *outputs*, not pixels, so the same observation is
produced by the real stack on the aircraft (smaller sim-to-real gap):

    obs = [ depth ray ranges (n_rays, normalised)   -- stand-in for the 64-d
            goal direction (3) + distance (1)          depth-autoencoder latent
            velocity (3), speed cap (1), confidence (1)
            k nearest agents: rel pos (3) + vel (3) each ]

Action: velocity setpoint (3) in [-1,1] scaled by the speed cap. Every action
passes the CBF safety filter (also in training), and filter interventions are
penalised, so the policy learns to work with the filter, not lean on it.

Domain randomisation: obstacle density, latency, wind, depth noise/dropout,
mass-equivalent response (tau), speed cap, VIO drift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import VelocityCommand
from ..safety.cbf import CBFSafetyFilter
from ..vehicle.sim import SimVehicle, World
from .rewards import RewardWeights, StepInfo, navigation_reward


@dataclass
class EnvConfig:
    area: tuple = (0.0, 60.0, -15.0, 15.0)
    n_trees: tuple = (10, 60)            # randomised density range
    goal_dist: float = 50.0
    control_dt: float = 0.05
    max_steps: int = 600
    n_rays_h: int = 16
    n_rays_v: int = 4
    max_range: float = 20.0
    speed_cap: tuple = (2.0, 10.0)
    latency: tuple = (0.02, 0.12)
    tau: tuple = (0.1, 0.25)
    wind: tuple = (0.0, 1.0)
    depth_noise: tuple = (0.0, 0.05)
    depth_dropout: tuple = (0.0, 0.2)
    n_agents_obs: int = 3


class NavEnv:
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None, weights: RewardWeights | None = None, seed: int = 0):
        self.cfg = cfg or EnvConfig()
        self.w = weights or RewardWeights()
        self.rng = np.random.default_rng(seed)
        self.obs_dim = self.cfg.n_rays_h * self.cfg.n_rays_v + 4 + 3 + 2 + 6 * self.cfg.n_agents_obs
        self.act_dim = 3
        self.filter = CBFSafetyFilter()
        self.veh: SimVehicle | None = None

    # ------------------------------------------------------------------ api
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        u = lambda r: float(self.rng.uniform(*r))  # noqa: E731
        start = np.array([2.0, 0.0, 2.0])
        self.goal = np.array([2.0 + c.goal_dist, self.rng.uniform(-8, 8), 2.0])
        n = int(self.rng.integers(*c.n_trees))
        world = World.random_forest(n, c.area, seed=int(self.rng.integers(1 << 30)),
                                    keep_clear=[start, self.goal], clear_r=3.0)
        self.veh = SimVehicle(world, start, latency=u(c.latency), tau=u(c.tau), wind_std=u(c.wind),
                              seed=int(self.rng.integers(1 << 30)))
        self.speed_cap = u(c.speed_cap)
        self.noise, self.dropout = u(c.depth_noise), u(c.depth_dropout)
        self.prev_action = np.zeros(3)
        self.steps = 0
        self.prev_dist = float(np.linalg.norm(self.goal - start))
        self._points = self._sense()
        return self._obs(), {}

    def _sense(self) -> np.ndarray:
        return self.veh.depth_points(n_h=self.cfg.n_rays_h * 3, n_v=self.cfg.n_rays_v * 3,
                                     max_range=self.cfg.max_range, noise=self.noise, dropout=self.dropout)

    def _ray_features(self) -> np.ndarray:
        """Min range per angular bin of the forward depth cloud (normalised)."""
        c = self.cfg
        st = self.veh.state()
        bins = np.ones((c.n_rays_v, c.n_rays_h))
        if len(self._points):
            rel = self._points - st.position
            r = np.linalg.norm(rel, axis=1)
            az = np.arctan2(rel[:, 1], rel[:, 0]) - st.yaw
            az = (az + np.pi) % (2 * np.pi) - np.pi
            el = np.arcsin(np.clip(rel[:, 2] / np.maximum(r, 1e-6), -1, 1))
            hi = np.clip(((az + np.pi / 4) / (np.pi / 2) * c.n_rays_h).astype(int), 0, c.n_rays_h - 1)
            vi = np.clip(((el + np.pi / 6) / (np.pi / 3) * c.n_rays_v).astype(int), 0, c.n_rays_v - 1)
            np.minimum.at(bins, (vi, hi), r / c.max_range)
        return bins.reshape(-1)

    def _obs(self) -> np.ndarray:
        st = self.veh.state()
        to_goal = self.goal - st.position
        d = np.linalg.norm(to_goal)
        agents = np.zeros(6 * self.cfg.n_agents_obs)   # filled when dynamic agents are enabled
        return np.concatenate([
            self._ray_features(),
            to_goal / max(d, 1e-6), [min(d / 50.0, 1.0)],
            st.velocity / 10.0, [self.speed_cap / 10.0, 1.0],
            agents]).astype(np.float32)

    def step(self, action: np.ndarray):
        c = self.cfg
        a = np.clip(np.asarray(action, float), -1, 1)
        st = self.veh.state()
        cmd = VelocityCommand(self.veh.t, a * self.speed_cap, source="policy")
        safe = self.filter.filter(cmd, st.position, self._points, speed_cap=self.speed_cap)
        self.veh.send_velocity(safe)
        v_before = self.veh.v.copy()
        self.veh.step(c.control_dt)
        self._points = self._sense()
        st2 = self.veh.state()
        dist = float(np.linalg.norm(self.goal - self.veh.true_position()))
        reached = dist < 1.5
        self.steps += 1
        info_step = StepInfo(
            progress=self.prev_dist - dist, collided=self.veh.collided,
            min_static_dist=self.veh.world.min_distance(self.veh.true_position()),
            min_people_dist=np.inf, action=a, prev_action=self.prev_action,
            filter_active=self.filter.last_active, speed=float(np.linalg.norm(st2.velocity)),
            speed_cap=self.speed_cap, in_unknown=False,
            energy=float(np.sum(((self.veh.v - v_before) / c.control_dt) ** 2) * c.control_dt),
            reached=reached)
        r, terms = navigation_reward(info_step, self.w)
        self.prev_dist = dist
        self.prev_action = a
        terminated = bool(self.veh.collided or reached)
        truncated = self.steps >= c.max_steps
        return self._obs(), r, terminated, truncated, {"terms": terms, "reached": reached,
                                                       "collided": self.veh.collided}
