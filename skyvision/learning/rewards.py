"""Navigation reward from the design spec.

r_t = w_p * progress - w_c * collision - w_s * max(0, d_safe - d_min)
      - w_j * ||a_t - a_{t-1}||^2 - w_f * filter_active - w_u * unknown_overspeed
      - w_e * energy + R_goal * reached
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardWeights:
    w_p: float = 1.0
    w_c: float = 100.0
    w_s: float = 2.0
    w_j: float = 0.1
    w_f: float = 1.0
    w_u: float = 0.5
    w_e: float = 0.01
    r_goal: float = 50.0
    d_safe_static: float = 1.0
    d_safe_people: float = 5.0


@dataclass
class StepInfo:
    progress: float              # reduction in distance to goal this step (m)
    collided: bool
    min_static_dist: float
    min_people_dist: float
    action: np.ndarray
    prev_action: np.ndarray
    filter_active: bool
    speed: float
    speed_cap: float
    in_unknown: bool
    energy: float                # e.g. sum of squared accelerations * dt
    reached: bool


def navigation_reward(s: StepInfo, w: RewardWeights | None = None) -> tuple[float, dict]:
    w = w or RewardWeights()
    terms = {
        "progress": w.w_p * s.progress,
        "collision": -w.w_c * float(s.collided),
        "clearance": -w.w_s * (max(0.0, w.d_safe_static - s.min_static_dist)
                               + max(0.0, w.d_safe_people - s.min_people_dist)),
        "smooth": -w.w_j * float(np.sum((s.action - s.prev_action) ** 2)),
        "filter": -w.w_f * float(s.filter_active),
        "unknown": -w.w_u * (max(0.0, s.speed - s.speed_cap) if s.in_unknown else 0.0),
        "energy": -w.w_e * s.energy,
        "goal": w.r_goal * float(s.reached),
    }
    return float(sum(terms.values())), terms
