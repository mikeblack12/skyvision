"""Run-time assurance supervisor: Perception Integrity Level state machine.

Runs as an isolated real-time process. Downgrades are immediate; upgrades
need the better condition to hold for `hysteresis_s` (no mode chatter).

    NOMINAL      full mission, governor speed cap
    DEGRADED     cap x0.5, margins x1.5, exploration paused
    CONSERVATIVE <= 1 m/s, yaw-scan to rebuild the map, only recently-seen free space
    SAFE_STOP    brake to hover; after a timeout return along breadcrumbs or land
    FC_FAILSAFE  companion lost: flight controller's native failsafe owns the aircraft

For the fixed-wing variant the same levels map to: climb + widen margins,
orbit at safe altitude, divert to the nearest pre-surveyed alternate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..core.config import SafetyConfig
from ..core.types import HealthReport, IntegrityLevel


class Action(str, Enum):
    CONTINUE = "continue"
    SLOW = "slow"
    SCAN = "scan"
    HOVER = "hover"
    RETURN_BREADCRUMBS = "return_breadcrumbs"
    LAND_IN_PLACE = "land_in_place"
    HANDOFF_FC = "handoff_flight_controller"


@dataclass
class Directive:
    level: IntegrityLevel
    action: Action
    speed_scale: float
    speed_ceiling: float | None
    margin_scale: float
    explore_allowed: bool
    reasons: list[str] = field(default_factory=list)


class Supervisor:
    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        self.level = IntegrityLevel.NOMINAL
        self._candidate_up: IntegrityLevel | None = None
        self._candidate_since = 0.0
        self._entered_at = 0.0
        self._no_depth_since: float | None = None
        self._last_heartbeat: float | None = None
        self.transitions: list[tuple[float, IntegrityLevel, IntegrityLevel, list[str]]] = []

    def assess(self, h: HealthReport) -> tuple[IntegrityLevel, list[str]]:
        """Instantaneous level implied by the health report alone."""
        reasons: list[str] = []
        c = self.cfg
        if h.companion_heartbeat:
            self._last_heartbeat = h.stamp
        if self._last_heartbeat is not None and h.stamp - self._last_heartbeat > c.heartbeat_timeout_s:
            return IntegrityLevel.FC_FAILSAFE, ["companion heartbeat lost"]

        if h.depth_valid_fraction < 0.05:
            if self._no_depth_since is None:
                self._no_depth_since = h.stamp
        else:
            self._no_depth_since = None
        if self._no_depth_since is not None and h.stamp - self._no_depth_since >= c.no_depth_safe_stop_s:
            reasons.append("no valid forward depth")
        if h.vio < c.vio_fail:
            reasons.append("VIO failure")
        if not h.planner_ok:
            reasons.append("planner and reactive layer cannot produce a safe command")
        if reasons:
            return IntegrityLevel.SAFE_STOP, reasons

        if h.depth_valid_fraction < c.depth_valid_conservative:
            reasons.append(f"forward depth valid {h.depth_valid_fraction:.0%}")
        if h.modalities_degraded() >= 2:
            reasons.append("two modalities degraded")
        if h.vio < c.vio_degraded * 0.6:
            reasons.append("VIO near limits")
        if reasons:
            return IntegrityLevel.CONSERVATIVE, reasons

        if h.modalities_degraded() == 1:
            reasons.append("one modality lost")
        if h.ood_score > c.ood_degraded:
            reasons.append(f"out-of-distribution score {h.ood_score:.2f}")
        if h.vio < c.vio_degraded:
            reasons.append("VIO covariance elevated")
        if h.calibration_fault:
            reasons.append("calibration fault")
        if reasons:
            return IntegrityLevel.DEGRADED, reasons
        return IntegrityLevel.NOMINAL, []

    def step(self, h: HealthReport, localized: bool = True, area_below_clear: bool = False) -> Directive:
        target, reasons = self.assess(h)
        now = h.stamp
        prev = self.level
        if target < self.level:                       # downgrade: immediate
            self.level = target
            self._candidate_up = None
        elif target > self.level:                     # upgrade: needs hysteresis
            if self._candidate_up != target:
                self._candidate_up, self._candidate_since = target, now
            elif now - self._candidate_since >= self.cfg.hysteresis_s:
                self.level = target
                self._candidate_up = None
        else:
            self._candidate_up = None
        if self.level != prev:
            self._entered_at = now
            self.transitions.append((now, prev, self.level, reasons))
        return self._directive(now, reasons, localized, area_below_clear)

    def _directive(self, now: float, reasons: list[str], localized: bool, area_below_clear: bool) -> Directive:
        L = self.level
        if L == IntegrityLevel.NOMINAL:
            return Directive(L, Action.CONTINUE, 1.0, None, 1.0, True, reasons)
        if L == IntegrityLevel.DEGRADED:
            return Directive(L, Action.SLOW, 0.5, None, 1.5, False, reasons)
        if L == IntegrityLevel.CONSERVATIVE:
            act = Action.SCAN
            if now - self._entered_at > self.cfg.recover_timeout_s:
                act = Action.RETURN_BREADCRUMBS if localized else Action.HOVER
            return Directive(L, act, 1.0, self.cfg.conservative_speed, 2.0, False, reasons)
        if L == IntegrityLevel.SAFE_STOP:
            act = Action.HOVER
            if now - self._entered_at > self.cfg.recover_timeout_s:
                if localized:
                    act = Action.RETURN_BREADCRUMBS
                elif area_below_clear:
                    act = Action.LAND_IN_PLACE
            return Directive(L, act, 0.0, 0.0 if act == Action.HOVER else self.cfg.conservative_speed,
                             2.0, False, reasons)
        return Directive(L, Action.HANDOFF_FC, 0.0, 0.0, 2.0, False, reasons)
