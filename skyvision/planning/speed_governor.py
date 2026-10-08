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
