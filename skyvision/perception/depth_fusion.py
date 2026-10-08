"""Metric depth from stereo + monocular network.

The multi-spectral network predicts *relative* (affine-invariant inverse)
depth. Each frame it is aligned to metric scale with a robust least-squares
fit against valid stereo pixels, then merged per pixel by inverse-variance
weighting: stereo dominates inside its trusted range, mono beyond it and in
stereo holes (textureless walls, glass edges, sky boundaries).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ScaleFit:
    scale: float
    shift: float
    inlier_ratio: float
    n: int
    ok: bool


def fit_scale_shift(rel_inv_depth: np.ndarray, metric_depth: np.ndarray, valid: np.ndarray,
                    iters: int = 3, thresh: float = 0.15, min_points: int = 200) -> ScaleFit:
    """Fit metric_inv = s * rel_inv + t with iteratively re-weighted inliers.

    Fitting in inverse depth matches how monocular models (Depth Anything,
    MiDaS) are trained and keeps far points from dominating.
    """
    m = valid & np.isfinite(metric_depth) & (metric_depth > 0) & np.isfinite(rel_inv_depth)
    if m.sum() < min_points:
        return ScaleFit(1.0, 0.0, 0.0, int(m.sum()), False)
    x = rel_inv_depth[m].astype(np.float64)
    y = 1.0 / metric_depth[m].astype(np.float64)
    inl = np.ones_like(x, dtype=bool)
    s, t = 1.0, 0.0
    for _ in range(iters):
        A = np.stack([x[inl], np.ones(inl.sum())], 1)
        sol, *_ = np.linalg.lstsq(A, y[inl], rcond=None)
        s, t = float(sol[0]), float(sol[1])
        pred = s * x + t
        rel_err = np.abs(pred - y) / np.maximum(y, 1e-6)
        inl = rel_err < thresh
        if inl.sum() < min_points // 2:
            break
    ratio = float(inl.mean())
    return ScaleFit(s, t, ratio, int(m.sum()), ok=(s > 0 and ratio > 0.5))


def mono_to_metric(rel_inv_depth: np.ndarray, fit: ScaleFit, max_depth: float = 80.0) -> np.ndarray:
    inv = fit.scale * rel_inv_depth + fit.shift
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(inv > 1.0 / max_depth, 1.0 / inv, np.nan)
    return d.astype(np.float32)


def fuse_depth(stereo_depth: np.ndarray, stereo_sigma: np.ndarray, mono_depth: np.ndarray,
               mono_rel_sigma: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance fusion. Returns (depth, sigma)."""
    mono_sigma = mono_rel_sigma * mono_depth
    ws = np.where(np.isfinite(stereo_depth), 1.0 / np.maximum(stereo_sigma, 1e-3) ** 2, 0.0)
    wm = np.where(np.isfinite(mono_depth), 1.0 / np.maximum(mono_sigma, 1e-3) ** 2, 0.0)
    wsum = ws + wm
    with np.errstate(invalid="ignore", divide="ignore"):
        fused = (np.nan_to_num(stereo_depth) * ws + np.nan_to_num(mono_depth) * wm) / wsum
        sigma = np.sqrt(1.0 / wsum)
    fused = np.where(wsum > 0, fused, np.nan).astype(np.float32)
    sigma = np.where(wsum > 0, sigma, np.inf).astype(np.float32)
    return fused, sigma
