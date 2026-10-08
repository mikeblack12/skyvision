"""Thermal (LWIR) pre-processing.

The camera's own AGC changes between scenes and destroys the absolute
temperature cue, so the pipeline consumes 14-bit radiometric counts and
applies a *fixed* normalisation. Also tracks flat-field-correction (FFC)
events, during which the Boson freezes for ~0.5 s and must be treated as a
missing modality.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ThermalNormalizer:
    """Map raw counts to approximately [0,1] with fixed, scene-independent
    bounds. For radiometric cores in T-linear mode, counts are 0.01 K/LSB, so
    the defaults span roughly -20 C .. +60 C."""
    lo_count: float = 25315.0   # (273.15 - 20) * 100
    hi_count: float = 33315.0   # (273.15 + 60) * 100
    tlinear_resolution: float = 0.01

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        x = (raw.astype(np.float32) - self.lo_count) / (self.hi_count - self.lo_count)
        return np.clip(x, 0.0, 1.0)

    def to_celsius(self, raw: np.ndarray) -> np.ndarray:
        return raw.astype(np.float32) * self.tlinear_resolution - 273.15


class FfcMonitor:
    """Detect frozen frames (FFC / shutter events or a stalled driver).

    A frame is considered frozen when it is bit-identical (or nearly) to the
    previous one. The modality is reported unavailable while frozen and for a
    short settle period afterwards.
    """

    def __init__(self, settle_s: float = 0.2, tol: float = 0.5):
        self.prev: np.ndarray | None = None
        self.frozen_since: float | None = None
        self.unfrozen_at: float | None = None
        self.settle_s = settle_s
        self.tol = tol
        self.external_ffc = False   # set from the camera SDK status if available

    def update(self, raw: np.ndarray, stamp: float) -> bool:
        """Returns True if the frame is usable."""
        frozen = False
        if self.prev is not None and self.prev.shape == raw.shape:
            frozen = float(np.mean(np.abs(raw.astype(np.float32) - self.prev))) < self.tol
        self.prev = raw.astype(np.float32)
        if frozen or self.external_ffc:
            if self.frozen_since is None:
                self.frozen_since = stamp
            self.unfrozen_at = None
            return False
        if self.frozen_since is not None:
            self.frozen_since = None
            self.unfrozen_at = stamp
        if self.unfrozen_at is not None and stamp - self.unfrozen_at < self.settle_s:
            return False
        return True


def hotspot_mask(celsius: np.ndarray, ambient_c: float | None = None, delta_c: float = 6.0) -> np.ndarray:
    """Pixels markedly warmer than ambient (median), a cheap cue for people,
    animals and engines used by the quality gate and for pseudo-label checks."""
    amb = float(np.median(celsius)) if ambient_c is None else ambient_c
    return celsius > amb + delta_c
