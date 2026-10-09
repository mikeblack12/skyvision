"""Speed governor: the fastest speed from which the vehicle can still stop
(multirotor) inside the range it can currently see reliably.

    v^2 / (2 a) + v * t_lat + d_margin <= R_eff

R_eff comes from live perception health, not a constant, so the cap falls
automatically at night, in fog, near wire corridors or when a modality fails.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..core.config import GovernorConfig
from ..core.types import HealthReport


def max_safe_speed(r_eff: float, a_max: float, t_lat: float, margin: float) -> float:
    """Largest v >= 0 with v^2/(2a) + v t + margin <= R (closed-form root)."""
    budget = r_eff - margin
    if budget <= 0:
        return 0.0
    # v^2 + 2 a t v - 2 a budget = 0
    disc = (a_max * t_lat) ** 2 + 2 * a_max * budget
    return float(-a_max * t_lat + math.sqrt(disc))


def stopping_distance(v: float, a_max: float, t_lat: float) -> float:
    return v * t_lat + v * v / (2 * a_max)


@dataclass
class RangeModel:
    """Nominal reliable detection range per condition (m). Calibrate from the
    evaluation campaign (detection range for the smallest obstacle class)."""
    stereo_good: float = 20.0
    clutter: float = 12.0
    wire_corridor: float = 8.0
    night_thermal_nir: float = 6.0
    degraded: float = 3.0


class SpeedGovernor:
    def __init__(self, cfg: GovernorConfig, ranges: RangeModel | None = None):
        self.cfg = cfg
        self.ranges = ranges or RangeModel()

    def effective_range(self, health: HealthReport, in_clutter: bool = False,
                        near_wires: bool = False, night: bool = False) -> float:
        r = self.ranges.stereo_good
        if in_clutter:
            r = min(r, self.ranges.clutter)
        if near_wires:
            r = min(r, self.ranges.wire_corridor)
        if night:
            r = min(r, self.ranges.night_thermal_nir)
        # scale with how much of the forward cone has valid depth
        r *= max(0.0, min(1.0, health.depth_valid_fraction / 0.9))
        if not health.stereo_ok or health.modalities_degraded() >= 2:
            r = min(r, self.ranges.degraded)
        return r

    def cap(self, health: HealthReport, **conditions) -> float:
        r = self.effective_range(health, **conditions)
        v = max_safe_speed(r, self.cfg.max_decel, self.cfg.latency, self.cfg.margin)
        return float(min(max(v, self.cfg.min_speed), self.cfg.absolute_max_speed))


# --------------------------------------------------------------------------
# Sensor-aware limit: every sensor, its live range, its frame rate, its blur
# --------------------------------------------------------------------------
@dataclass
class SensorStatus:
    """What one sensor can do right now.

    ranges        object class -> metres at which this sensor reliably detects
                  it now (live: scaled by weather, light and health)
    rate_hz       frame / scan rate; `frames_needed` consecutive frames must
                  confirm an obstacle, so a slow sensor adds frames_needed / rate
                  to the reaction time
    exposure_s    cameras only: motion blur grows with speed. An obstacle that
                  matters is near the flight corridor (lateral offset X, at most
                  `corridor_m`) at range R; flying forward at v it moves across the
                  image at f*v*X/R^2 px/s, so blur <= max_blur_px needs
                  v <= max_blur_px * R^2 / (f * X * t_exp)
    """
    name: str
    rate_hz: float
    latency_s: float
    ranges: dict
    frames_needed: int = 2
    exposure_s: float = 0.0
    focal_px: float = 0.0
    half_fov_rad: float = 0.785
    max_blur_px: float = 2.0
    corridor_m: float = 2.0
    healthy: bool = True

    def limit(self, cls: str, a_max: float, base_latency: float, margin: float) -> tuple[float, str]:
        r = float(self.ranges.get(cls, 0.0)) if self.healthy else 0.0
        if r <= 0.0:
            return 0.0, "cannot see it"
        lat = base_latency + self.latency_s + self.frames_needed / max(self.rate_hz, 1e-6)
        v = max_safe_speed(r, a_max, lat, margin)
        why = f"stopping within {r:.0f} m, reaction {lat:.2f} s"
        if self.exposure_s > 0 and self.focal_px > 0:
            x = min(self.corridor_m, r * math.tan(self.half_fov_rad))
            vb = self.max_blur_px * r * r / (self.focal_px * x * self.exposure_s)
            if vb < v:
                v, why = vb, f"motion blur ({self.exposure_s * 1000:.0f} ms exposure)"
        return float(v), why


@dataclass
class SpeedDecision:
    cap: float
    limiting_class: str = ""
    limiting_sensor: str = ""
    reason: str = ""
    per_class: dict = None


def suite_cap(sensors: list[SensorStatus], required: tuple[str, ...], a_max: float, base_latency: float,
              margin: float, v_max: float) -> SpeedDecision:
    """For each class that must be seen, the BEST sensor for it sets that
    class's speed; the slowest class sets the cap."""
    per = {}
    for cls in required:
        best = (0.0, "", "no sensor can see it")
        for s in sensors:
            v, why = s.limit(cls, a_max, base_latency, margin)
            if v > best[0]:
                best = (v, s.name, why)
        per[cls] = best
    cls_min = min(per, key=lambda c: per[c][0]) if per else ""
    v, sensor, why = per[cls_min] if per else (v_max, "", "")
    return SpeedDecision(float(min(v, v_max)), cls_min, sensor, why if v < v_max else "airframe maximum", per)


def braking_from_rotors(rpm_hover: float, rpm_max: float, tilt_max_deg: float = 35.0, use: float = 0.7,
                        g: float = 9.81) -> float:
    """Usable horizontal braking (m/s^2) from motor speeds: thrust ~ rpm^2, so
    T_max / weight = (rpm_max / rpm_hover)^2. Hovering closer to full rpm
    (heavy payload, strong wind, hot thin air, worn battery) leaves less
    thrust to brake with. Limited also by the tilt the autopilot allows, and
    only `use` of it is planned with."""
    if rpm_hover <= 0 or rpm_max <= rpm_hover:
        return 0.5
    ratio2 = (rpm_max / rpm_hover) ** 2
    a_thrust = g * math.sqrt(max(ratio2 ** 2 - 1.0, 0.0))
    a_tilt = g * math.tan(math.radians(tilt_max_deg))
    return float(use * min(a_thrust, a_tilt))
