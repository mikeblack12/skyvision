"""Fixed-wing (A22 Foxbat class) avoidance: turn-or-climb, never brake.

    r = v^2 / (g tan(phi))
    R_req ~= v t_lat + sqrt(2 r d_miss)

The governor checks whether reliable detection range covers R_req; if not,
it slows toward approach speed and climbs to a safe altitude. For a detected
threat it picks the escape (left turn, right turn, climb) with the largest
predicted miss distance that respects bank, climb-rate and terrain limits.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..core.config import FixedWingConfig

G = 9.80665


def turn_radius(v: float, bank_deg: float) -> float:
    return v * v / (G * np.tan(np.radians(bank_deg)))


def required_detection_range(v: float, bank_deg: float, miss: float, latency: float,
                             closing_speed: float | None = None) -> float:
    """Forward distance needed to build `miss` metres of lateral offset.
    For traffic, use the closing speed for the latency term and scale the
    turn portion by closing/own speed (the threat moves toward us)."""
    r = turn_radius(v, bank_deg)
    turn_dist = np.sqrt(2 * r * miss) if miss < r else r + (miss - r)
    if closing_speed is None:
        return float(v * latency + turn_dist)
    return float(closing_speed * latency + turn_dist * closing_speed / max(v, 1e-6))


def max_speed_for_range(r_eff: float, cfg: FixedWingConfig, miss: float | None = None) -> float:
    """Largest speed in [stall*1.3, cruise] whose R_req fits in r_eff
    (R_req is monotonic in v, so bisection)."""
    miss = cfg.miss_distance if miss is None else miss
    lo, hi = cfg.stall_speed * 1.3, cfg.cruise_speed
    if required_detection_range(lo, cfg.max_bank_deg, miss, cfg.latency) > r_eff:
        return lo   # cannot satisfy even at minimum safe speed -> caller must climb / divert
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if required_detection_range(mid, cfg.max_bank_deg, miss, cfg.latency) <= r_eff:
            lo = mid
        else:
            hi = mid
    return lo


class Escape(str, Enum):
    NONE = "none"
    LEFT = "turn_left"
    RIGHT = "turn_right"
    CLIMB = "climb"
    CLIMB_LEFT = "climb_left"
    CLIMB_RIGHT = "climb_right"


@dataclass
class Threat:
    position: np.ndarray     # ENU, relative to own aircraft
    velocity: np.ndarray     # ENU absolute
    radius: float = 10.0     # obstacle / traffic protection radius (m)


def simulate_escape(v: float, heading: float, escape: Escape, cfg: FixedWingConfig,
                    horizon: float = 20.0, dt: float = 0.25) -> np.ndarray:
    """Own-ship path (relative to start) for an escape manoeuvre: constant
    speed, roll-in after latency, coordinated turn and/or max climb."""
    psi = heading
    p = np.zeros(3)
    path = []
    omega = G * np.tan(np.radians(cfg.max_bank_deg)) / v
    for k in range(int(horizon / dt)):
        t = k * dt
        active = t >= cfg.latency
        turn = 0.0
        climb = 0.0
        if active:
            if escape in (Escape.LEFT, Escape.CLIMB_LEFT):
                turn = omega
            elif escape in (Escape.RIGHT, Escape.CLIMB_RIGHT):
                turn = -omega
            if escape in (Escape.CLIMB, Escape.CLIMB_LEFT, Escape.CLIMB_RIGHT):
                climb = cfg.max_climb_rate
        psi += turn * dt
        vh = np.sqrt(max(v * v - climb * climb, 0.0))
        p = p + np.array([vh * np.cos(psi), vh * np.sin(psi), climb]) * dt
        path.append(p.copy())
    return np.array(path)


def choose_escape(v: float, heading: float, threats: list[Threat], cfg: FixedWingConfig,
                  agl: float, terrain_clearance_fn=None, horizon: float = 20.0,
                  dt: float = 0.25) -> tuple[Escape, float]:
    """Pick the manoeuvre maximising the minimum predicted miss distance.

    terrain_clearance_fn(path_rel) -> min clearance (m) above terrain/obstacles
    along a relative path; manoeuvres breaching cfg.min_agl * 0.5 are rejected.
    Returns (escape, predicted minimum miss distance)."""
    if not threats:
        return Escape.NONE, float("inf")
    times = (np.arange(int(horizon / dt)) + 1) * dt
    best, best_miss = Escape.NONE, -np.inf
    for esc in Escape:
        path = simulate_escape(v, heading, esc, cfg, horizon, dt)
        if terrain_clearance_fn is not None and terrain_clearance_fn(path) < 0.5 * cfg.min_agl:
            continue
        # below minimum height, never pick a manoeuvre that does not climb
        if agl < cfg.min_agl and esc in (Escape.LEFT, Escape.RIGHT):
            continue
        miss = np.inf
        for th in threats:
            # both paths are relative to own start position
            th_path = th.position[None] + th.velocity[None] * times[:, None]
            d = np.linalg.norm(path - th_path, axis=1) - th.radius
            miss = min(miss, float(d.min()))
        if miss > best_miss:
            best, best_miss = esc, miss
    return best, best_miss


def right_of_way_turn(threat_bearing_rel: float) -> Escape:
    """Head-on / converging traffic: give way by turning right (rules of the
    air). threat_bearing_rel in radians, 0 = dead ahead, positive = left."""
    return Escape.RIGHT if abs(threat_bearing_rel) < np.radians(70) else Escape.CLIMB


@dataclass
class LandingSite:
    name: str
    position: np.ndarray       # ENU
    elevation: float
    suitability: float = 1.0   # 0..1 from downward segmentation (field, no obstacles)


def glide_reachable(sites: list[LandingSite], position: np.ndarray, glide_ratio: float = 9.0,
                    reserve_m: float = 60.0, wind: np.ndarray | None = None) -> list[LandingSite]:
    """Engine-out: landing sites reachable in still-air glide (with a height
    reserve for the pattern), ranked by suitability then distance. Wind
    shortens the upwind range; apply a simple headwind penalty."""
    out = []
    for s in sites:
        rel = s.position[:2] - position[:2]
        dist = float(np.linalg.norm(rel))
        height = position[2] - s.elevation - reserve_m
        if height <= 0:
            continue
        reach = glide_ratio * height
        if wind is not None and dist > 1e-6:
            headwind = -float(np.dot(wind[:2], rel / dist))
            reach *= max(0.3, 1 - headwind / 25.0)
        if dist <= reach:
            out.append((s, dist))
    out.sort(key=lambda x: (-x[0].suitability, x[1]))
    return [s for s, _ in out]
