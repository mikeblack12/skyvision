"""Active-learning triggers: decide which moments are worth uploading.

Each trigger maps to a priority; the event logger persists the ring buffer
around high-priority events and the uploader sends the highest first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FrameSignals:
    stamp: float
    seg_entropy: float = 0.0                 # mean per-pixel entropy (nats)
    fused_thermal_disagreement: int = 0      # vulnerable objects seen by one detector only
    ood_score: float = 0.0
    cbf_intervened: bool = False
    operator_takeover: bool = False
    integrity_downgrade: bool = False
    stereo_mono_disagreement: float = 0.0    # median relative depth diff


PRIORITIES = {
    "operator_takeover": 100,
    "cbf_intervened": 90,
    "integrity_downgrade": 80,
    "detector_disagreement": 70,
    "ood": 60,
    "depth_disagreement": 40,
    "high_entropy": 30,
}


def triggers(s: FrameSignals, entropy_thr: float = 1.2, ood_thr: float = 0.5,
             depth_thr: float = 0.25) -> list[str]:
    out = []
    if s.operator_takeover:
        out.append("operator_takeover")
    if s.cbf_intervened:
        out.append("cbf_intervened")
    if s.integrity_downgrade:
        out.append("integrity_downgrade")
    if s.fused_thermal_disagreement > 0:
        out.append("detector_disagreement")
    if s.ood_score > ood_thr:
        out.append("ood")
    if s.stereo_mono_disagreement > depth_thr:
        out.append("depth_disagreement")
    if s.seg_entropy > entropy_thr:
        out.append("high_entropy")
    return out


def priority(trigs: list[str]) -> int:
    return max((PRIORITIES[t] for t in trigs), default=0)


def mean_entropy(probs: np.ndarray, axis: int = 0) -> float:
    p = np.clip(probs, 1e-8, 1.0)
    return float(np.mean(-np.sum(p * np.log(p), axis=axis)))
