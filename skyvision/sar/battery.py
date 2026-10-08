"""Energy model and return-to-dock (RTD) policy.

The drone must always keep enough energy to fly home against the current
wind, descend, land on the dock, plus a fixed reserve. The required energy
is recomputed every step, so a rising headwind triggers an earlier return.
Two interfaces: Wh-based (simulation power model) and percent-based with an
online drain-rate estimate (real autopilot telemetry, e.g. PX4 SYS_STATUS).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class PowerModel:
    capacity_wh: float = 90.0          # e.g. 6S 4 Ah pack usable
    p_hover_w: float = 330.0
    k_drag: float = 1.6                # W per (m/s)^2 airspeed
    p_climb_w_per_mps: float = 60.0

    def power(self, airspeed: float, climb_rate: float = 0.0) -> float:
        return self.p_hover_w + self.k_drag * airspeed ** 2 + self.p_climb_w_per_mps * max(climb_rate, 0.0)


@dataclass
class ReturnPolicy:
    cruise_airspeed: float = 10.0
    land_time_s: float = 40.0
    safety_factor: float = 1.25
    reserve_frac: float = 0.15         # never planned to be used

    def ground_speed_home(self, pos: np.ndarray, dock: np.ndarray, wind: np.ndarray) -> float:
        d = dock[:2] - pos[:2]
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return self.cruise_airspeed
        u = d / dist
        # solve |v_air| = cruise with ground track along u: gs = w.u + sqrt(V^2 - |w x u|^2)
        w = np.asarray(wind[:2], float)
        along = float(w @ u)
        cross = float(w[0] * u[1] - w[1] * u[0])
        disc = self.cruise_airspeed ** 2 - cross ** 2
        if disc <= 0:
            return 0.0
        return max(along + np.sqrt(disc), 0.0)

    def time_home(self, pos, dock, wind) -> float:
        gs = self.ground_speed_home(pos, dock, wind)
        dist = float(np.linalg.norm(dock[:2] - pos[:2]))
        return np.inf if gs < 0.5 else dist / gs

    def required_wh(self, pos, dock, wind, pm: PowerModel) -> float:
        t = self.time_home(pos, dock, wind)
        if not np.isfinite(t):
            return np.inf
        return self.safety_factor * (t * pm.power(self.cruise_airspeed) + self.land_time_s * pm.p_hover_w) / 3600.0

    def should_return_wh(self, remaining_wh: float, pos, dock, wind, pm: PowerModel) -> tuple[bool, float]:
        """(return now?, margin Wh above the trigger)."""
        need = self.required_wh(pos, dock, wind, pm) + self.reserve_frac * pm.capacity_wh
        return remaining_wh <= need, remaining_wh - need


class PercentDrainEstimator:
    """Online %/s drain estimate from autopilot battery telemetry, for the
    percent-based RTD decision when no power model is available."""

    def __init__(self, window_s: float = 30.0, default_rate: float = 0.1):
        self.samples: deque = deque()
        self.window = window_s
        self.default = default_rate

    def add(self, t: float, pct: float) -> None:
        self.samples.append((t, pct))
        while self.samples and t - self.samples[0][0] > self.window:
            self.samples.popleft()

    def rate(self) -> float:
        if len(self.samples) < 5:
            return self.default
        t = np.array([s[0] for s in self.samples]); y = np.array([s[1] for s in self.samples])
        if t[-1] - t[0] < 5.0:
            return self.default
        slope = np.polyfit(t - t[0], y, 1)[0]
        return max(-slope, 1e-3)

    def should_return(self, pct: float, time_home_s: float, policy: ReturnPolicy,
                      reserve_pct: float = 25.0) -> tuple[bool, float]:
        need = policy.safety_factor * (time_home_s + policy.land_time_s) * self.rate() + reserve_pct
        return pct <= need, pct - need
