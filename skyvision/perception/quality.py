"""Per-modality image quality features.

These feed (a) the learned modality gate in the fusion network and (b) the
safety supervisor's health report. They are cheap, computed on downsampled
images, and deliberately simple so their behaviour is predictable.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage


@dataclass
class QualityFeatures:
    contrast: float          # robust local contrast, 0..1
    saturation: float        # fraction of pixels clipped low or high
    sharpness: float         # variance of Laplacian (normalised)
    motion_blur_px: float    # predicted blur from angular rate x exposure
    droplet_score: float     # fraction of small bright/dark blobs (lens water)
    available: bool = True

    def as_vector(self) -> np.ndarray:
        d = asdict(self)
        return np.array([d["contrast"], d["saturation"], d["sharpness"],
                         min(d["motion_blur_px"] / 10.0, 1.0), d["droplet_score"],
                         float(d["available"])], dtype=np.float32)

    def usable(self, min_contrast: float = 0.04, max_saturation: float = 0.4,
               max_blur_px: float = 6.0) -> bool:
        return (self.available and self.contrast >= min_contrast
                and self.saturation <= max_saturation and self.motion_blur_px <= max_blur_px)


def predicted_motion_blur(angular_rate: float, exposure_s: float, focal_px: float) -> float:
    """Pixels of blur ~ f * omega * t_exp (small-angle, rotation-dominated)."""
    return float(abs(angular_rate) * exposure_s * focal_px)


def max_exposure_for_blur(angular_rate: float, focal_px: float, max_blur_px: float = 2.0,
                          ceiling_s: float = 0.02) -> float:
    """Auto-exposure cap so rotation blur stays below `max_blur_px`."""
    if abs(angular_rate) < 1e-6:
        return ceiling_s
    return float(min(ceiling_s, max_blur_px / (abs(angular_rate) * focal_px)))


def compute_quality(img01: np.ndarray, angular_rate: float = 0.0, exposure_s: float = 0.0,
                    focal_px: float = 500.0, available: bool = True) -> QualityFeatures:
    """img01: single-channel image scaled to [0,1]."""
    if not available or img01 is None:
        return QualityFeatures(0.0, 1.0, 0.0, 0.0, 0.0, available=False)
    x = img01.astype(np.float32)
    if x.ndim == 3:
        x = x.mean(axis=2)
    step = max(1, x.shape[1] // 160)
    x = x[::step, ::step]
    p5, p95 = np.percentile(x, [5, 95])
    contrast = float(p95 - p5)
    saturation = float(np.mean((x <= 0.01) | (x >= 0.99)))
    lap = ndimage.laplace(x)
    sharpness = float(min(lap.var() * 100.0, 1.0))
    # droplet heuristic: small isolated blobs that differ strongly from a
    # local median (water on the window shows as round artefacts)
    med = ndimage.median_filter(x, size=7)
    blobs = np.abs(x - med) > 0.25
    lab, n = ndimage.label(blobs)
    if n:
        sizes = ndimage.sum(blobs, lab, index=np.arange(1, n + 1))
        droplet = float(np.sum(sizes[(sizes >= 2) & (sizes <= 30)]) / x.size)
    else:
        droplet = 0.0
    return QualityFeatures(contrast, saturation, sharpness,
                           predicted_motion_blur(angular_rate, exposure_s, focal_px),
                           min(droplet * 20.0, 1.0), available=True)


def vibration_exposure(rpm: float, blades: int = 2, max_exposure_s: float = 0.02) -> float:
    """Exposure that does not smear propeller vibration into the image: one
    full vibration period (blade-pass frequency rpm/60*blades) averages out
    to a steady image; if that is too long for motion blur, use a quarter
    period or less so the frame is a near-still sample."""
    f = max(rpm, 1.0) / 60.0 * blades
    period = 1.0 / f
    return float(period if period <= max_exposure_s else min(max_exposure_s, 0.25 * period))
