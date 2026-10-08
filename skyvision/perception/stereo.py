"""Stereo depth for the safety path.

Production path on Jetson: NVIDIA VPI semi-global matching (OFA/CUDA
backend) followed by an ESS-class refinement network (TensorRT). This module
provides the same interface with two portable back-ends so the rest of the
stack is testable anywhere:

* OpenCV StereoSGBM when cv2 is installed;
* a vectorised NumPy census/SAD block matcher with left-right consistency.

Output: metric depth (m, NaN where invalid) plus a validity mask.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

try:  # optional accelerated backend
    import cv2  # type: ignore
except Exception:  # pragma: no cover - depends on environment
    cv2 = None


@dataclass
class StereoResult:
    depth: np.ndarray            # (H,W) metres, NaN invalid
    valid: np.ndarray            # (H,W) bool
    disparity: np.ndarray        # (H,W) pixels

    def valid_fraction(self, roi: tuple[slice, slice] | None = None) -> float:
        v = self.valid if roi is None else self.valid[roi]
        return float(v.mean()) if v.size else 0.0

    def depth_sigma(self, fx: float, baseline: float, disp_sigma: float = 0.25) -> np.ndarray:
        """1-sigma depth error: sigma_z = z^2 * sigma_d / (f * b)."""
        return self.depth ** 2 * disp_sigma / (fx * baseline)


class StereoMatcher:
    def __init__(self, fx: float, baseline: float, max_disp: int = 64, block: int = 7,
                 min_depth: float = 0.3, max_depth: float = 40.0, lr_tol: float = 1.0,
                 uniqueness: float = 0.95, backend: str = "auto"):
        self.fx, self.baseline = fx, baseline
        self.max_disp, self.block = max_disp, block
        self.min_depth, self.max_depth = min_depth, max_depth
        self.lr_tol, self.uniqueness = lr_tol, uniqueness
        if backend == "auto":
            backend = "opencv" if cv2 is not None else "numpy"
        if backend == "opencv" and cv2 is None:
            raise RuntimeError("OpenCV backend requested but cv2 is not installed")
        self.backend = backend

    # ------------------------------------------------------------ backends
    def _cost_volume(self, left: np.ndarray, right: np.ndarray, reverse: bool = False) -> np.ndarray:
        """Aggregated SAD cost volume (D,H,W). reverse=True matches right->left."""
        h, w = left.shape
        D = self.max_disp
        vol = np.full((D, h, w), np.inf, dtype=np.float32)
        for d in range(D):
            if d == 0:
                diff = np.abs(left - right)
                vol[0] = ndimage.uniform_filter(diff, self.block, mode="nearest")
                continue
            if not reverse:
                diff = np.abs(left[:, d:] - right[:, :-d])
                vol[d, :, d:] = ndimage.uniform_filter(diff, self.block, mode="nearest")
            else:
                diff = np.abs(right[:, :-d] - left[:, d:])
                vol[d, :, :-d] = ndimage.uniform_filter(diff, self.block, mode="nearest")
        return vol

    @staticmethod
    def _subpixel(vol: np.ndarray, idx: np.ndarray) -> np.ndarray:
        D = vol.shape[0]
        i0 = np.clip(idx - 1, 0, D - 1)
        i2 = np.clip(idx + 1, 0, D - 1)
        c0 = np.take_along_axis(vol, i0[None], 0)[0]
        c1 = np.take_along_axis(vol, idx[None], 0)[0]
        c2 = np.take_along_axis(vol, i2[None], 0)[0]
        denom = c0 - 2 * c1 + c2
        with np.errstate(invalid="ignore", divide="ignore"):
            off = np.where(np.isfinite(denom) & (denom > 1e-6), 0.5 * (c0 - c2) / denom, 0.0)
        return idx + np.clip(off, -0.5, 0.5)

    def _numpy_disparity(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        L = left.astype(np.float32)
        R = right.astype(np.float32)
        vol = self._cost_volume(L, R)
        idx = np.argmin(vol, axis=0)
        best = np.take_along_axis(vol, idx[None], 0)[0]
        # uniqueness: best must beat the second best outside +-1 by a ratio
        masked = vol.copy()
        for o in (-1, 0, 1):
            j = np.clip(idx + o, 0, vol.shape[0] - 1)
            np.put_along_axis(masked, j[None], np.inf, 0)
        second = masked.min(axis=0)
        unique = best <= self.uniqueness * second
        disp = self._subpixel(vol, idx).astype(np.float32)
        # textureless guard: reject flat patches where all costs are equal
        texture = ndimage.uniform_filter(np.abs(ndimage.sobel(L, axis=1)), self.block)
        unique &= texture > 1.0
        # left-right consistency
        vol_r = self._cost_volume(L, R, reverse=True)
        disp_r = np.argmin(vol_r, axis=0).astype(np.float32)
        h, w = L.shape
        cols = np.arange(w)[None, :].repeat(h, 0)
        xr = np.clip(np.round(cols - disp).astype(int), 0, w - 1)
        back = np.take_along_axis(disp_r, xr, 1)
        lr_ok = np.abs(disp - back) <= self.lr_tol
        valid = unique & lr_ok & np.isfinite(best) & (disp > 0.5)
        return disp, valid

    def _opencv_disparity(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nd = int(np.ceil(self.max_disp / 16) * 16)
        sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=self.block,
                                     P1=8 * self.block ** 2, P2=32 * self.block ** 2,
                                     disp12MaxDiff=int(self.lr_tol), uniquenessRatio=10,
                                     speckleWindowSize=100, speckleRange=2,
                                     mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        disp = sgbm.compute(left.astype(np.uint8), right.astype(np.uint8)).astype(np.float32) / 16.0
        return disp, disp > 0.5

    # ---------------------------------------------------------------- API
    def compute(self, left: np.ndarray, right: np.ndarray) -> StereoResult:
        if left.ndim == 3:
            left = left.mean(axis=2)
            right = right.mean(axis=2)
        if self.backend == "opencv":
            disp, valid = self._opencv_disparity(left, right)
        else:
            disp, valid = self._numpy_disparity(left, right)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(valid, self.fx * self.baseline / np.maximum(disp, 1e-6), np.nan)
        valid &= (depth >= self.min_depth) & (depth <= self.max_depth)
        depth = np.where(valid, depth, np.nan).astype(np.float32)
        return StereoResult(depth=depth, valid=valid, disparity=disp)
