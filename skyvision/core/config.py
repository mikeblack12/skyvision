"""Typed configuration loaded from YAML.

Every tunable used by the stack lives here so that a deployment is fully
described by one file (configs/multirotor.yaml or configs/fixed_wing.yaml).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GovernorConfig:
    max_decel: float = 6.0          # m/s^2 usable braking
    latency: float = 0.1            # s, perception + control + actuator
    margin: float = 2.0             # m
    absolute_max_speed: float = 14.0
    min_speed: float = 0.0


@dataclass
class PlannerConfig:
    horizon: float = 3.0            # s
    dt: float = 0.1
    n_primitives: int = 25
    replan_hz: float = 20.0
    clearance_static: float = 1.0   # m soft clearance to static obstacles
    clearance_people: float = 5.0   # m minimum clearance to people/animals
    sigma_k: float = 2.0            # obstacle inflation in std devs
    cvar_alpha: float = 0.1         # worst-fraction of predicted motions
    w_collision: float = 1000.0
    w_clearance: float = 20.0
    w_goal: float = 1.0
    w_smooth: float = 0.2
    w_semantic: float = 1.0
    w_unknown: float = 2.0


@dataclass
class SafetyConfig:
    cbf_gamma: float = 1.5          # class-K gain for CBF
    cbf_margin: float = 0.6         # m added to stopping distance
    hysteresis_s: float = 3.0
    depth_valid_conservative: float = 0.6
    vio_degraded: float = 0.5
    vio_fail: float = 0.15
    ood_degraded: float = 0.5
    no_depth_safe_stop_s: float = 0.3
    heartbeat_timeout_s: float = 0.5
    recover_timeout_s: float = 10.0
    conservative_speed: float = 1.0
    geofence_sigma: float = 3.0


@dataclass
class MapConfig:
    resolution: float = 0.2
    size_xy: float = 40.0
    size_z: float = 10.0
    max_range: float = 20.0
    log_odds_hit: float = 0.85
    log_odds_miss: float = -0.4
    log_odds_clamp: float = 4.0
    occupied_threshold: float = 0.7


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 400
    fx: float = 500.0
    fy: float = 500.0
    cx: float = 320.0
    cy: float = 200.0
    baseline: float = 0.10          # stereo only


@dataclass
class FixedWingConfig:
    cruise_speed: float = 42.0
    stall_speed: float = 16.0
    approach_speed: float = 25.0
    max_bank_deg: float = 30.0
    max_climb_rate: float = 4.0     # m/s
    miss_distance: float = 50.0
    traffic_miss_distance: float = 150.0
    min_agl: float = 150.0
    latency: float = 1.0


@dataclass
class Config:
    airframe: str = "multirotor"
    governor: GovernorConfig = field(default_factory=GovernorConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    map: MapConfig = field(default_factory=MapConfig)
    stereo: CameraConfig = field(default_factory=CameraConfig)
    fixed_wing: FixedWingConfig = field(default_factory=FixedWingConfig)


def _merge(dc_obj: Any, data: dict) -> Any:
    """Recursively overwrite dataclass fields from a dict; unknown keys raise."""
    names = {f.name: f for f in dataclasses.fields(dc_obj)}
    for key, value in (data or {}).items():
        if key not in names:
            raise KeyError(f"Unknown config key '{key}' for {type(dc_obj).__name__}")
        current = getattr(dc_obj, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(dc_obj, key, type(current)(value) if current is not None else value)
    return dc_obj


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is None:
        return cfg
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return _merge(cfg, data)
