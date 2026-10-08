"""Camera models, RGB-thermal reprojection and online extrinsic refinement."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..core.timesync import so3_exp


@dataclass
class PinholeCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def scaled(self, width: int, height: int) -> "PinholeCamera":
        """Same camera at a different resolution (e.g. network input size)."""
        sx, sy = width / self.width, height / self.height
        return PinholeCamera(width, height, self.fx * sx, self.fy * sy, self.cx * sx,
                             self.cy * sy, self.k1, self.k2)

    def project(self, pts_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N,3) camera-frame points. Returns (uv (N,2), valid (N,))."""
        z = pts_cam[:, 2]
        valid = z > 1e-6
        x = np.where(valid, pts_cam[:, 0] / np.where(valid, z, 1), 0)
        y = np.where(valid, pts_cam[:, 1] / np.where(valid, z, 1), 0)
        r2 = x * x + y * y
        d = 1 + self.k1 * r2 + self.k2 * r2 * r2
        u = self.fx * x * d + self.cx
        v = self.fy * y * d + self.cy
        valid &= (u >= 0) & (u <= self.width - 1) & (v >= 0) & (v <= self.height - 1)
        return np.stack([u, v], axis=1), valid

    def unproject(self, depth: np.ndarray) -> np.ndarray:
        """Depth image (H,W) -> (H,W,3) camera-frame points (distortion ignored;
        assumes rectified / undistorted input)."""
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        x = (u - self.cx) / self.fx * depth
        y = (v - self.cy) / self.fy * depth
        return np.stack([x, y, depth], axis=-1)


@dataclass
class Extrinsics:
    """Rigid transform T_b_a: maps points from frame a into frame b."""
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.R.T + self.t

    def inverse(self) -> "Extrinsics":
        return Extrinsics(self.R.T, -self.R.T @ self.t)


def reproject_to_reference(src_image: np.ndarray, src_cam: PinholeCamera,
                           ref_depth: np.ndarray, ref_cam: PinholeCamera,
                           T_src_ref: Extrinsics, fill: float = np.nan) -> np.ndarray:
    """Resample `src_image` into the reference camera's pixel grid using the
    reference depth map. Correct at every depth (unlike a homography), which
    matters because RGB and thermal are 3-5 cm apart.

    Used for thermal-on-RGB overlays and cross-modal pseudo-label transfer.
    """
    pts_ref = ref_cam.unproject(ref_depth).reshape(-1, 3)
    pts_src = T_src_ref.apply(pts_ref)
    uv, valid = src_cam.project(pts_src)
    valid &= np.isfinite(ref_depth.reshape(-1)) & (ref_depth.reshape(-1) > 0)
    out = np.full(ref_depth.size, fill, dtype=np.float32)
    if np.any(valid):
        coords = np.stack([uv[valid, 1], uv[valid, 0]])
        out[valid] = ndimage.map_coordinates(src_image.astype(np.float32), coords, order=1,
                                             mode="nearest")
    return out.reshape(ref_depth.shape)


def thermal_intrinsics_at(temp_c: float, lut: dict[float, PinholeCamera]) -> PinholeCamera:
    """Linear interpolation of thermal intrinsics in housing temperature.

    Germanium lens focal length drifts with temperature, so thermal cameras
    are calibrated at 2-3 housing temperatures on the bench.
    """
    temps = sorted(lut)
    if temp_c <= temps[0]:
        return lut[temps[0]]
    if temp_c >= temps[-1]:
        return lut[temps[-1]]
    for lo, hi in zip(temps[:-1], temps[1:]):
        if lo <= temp_c <= hi:
            a = (temp_c - lo) / (hi - lo)
            A, B = lut[lo], lut[hi]
            mix = lambda p, q: (1 - a) * p + a * q  # noqa: E731
            return PinholeCamera(A.width, A.height, mix(A.fx, B.fx), mix(A.fy, B.fy),
                                 mix(A.cx, B.cx), mix(A.cy, B.cy), mix(A.k1, B.k1),
                                 mix(A.k2, B.k2))
    return lut[temps[-1]]


# --------------------------------------------------------------------------
# Online RGB-thermal rotation refinement
# --------------------------------------------------------------------------

def gradient_magnitude(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    gx = ndimage.sobel(img, axis=1)
    gy = ndimage.sobel(img, axis=0)
    return np.hypot(gx, gy)


def normalized_mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    """NMI = (H(A)+H(B))/H(A,B), in [1, 2]; higher means better aligned."""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 100:
        return 1.0
    a, b = a[mask], b[mask]
    hist, _, _ = np.histogram2d(a, b, bins=bins)
    pxy = hist / hist.sum()
    px, py = pxy.sum(1), pxy.sum(0)
    h = lambda p: -np.sum(p[p > 0] * np.log(p[p > 0]))  # noqa: E731
    hxy = h(pxy)
    return float((h(px) + h(py)) / hxy) if hxy > 0 else 1.0


class OnlineRotationRefiner:
    """Bounded in-flight correction of the RGB->thermal extrinsic rotation.

    Every few seconds it compares edge maps by NMI over a small window of
    rotation perturbations around the current estimate. Only rotation is
    refined (translation fixed from the bench), corrections are limited to
    `bound_deg` from the bench value, and a new estimate is accepted only if
    it wins `confirm_windows` consecutive evaluations. A request beyond the
    bound raises a calibration fault instead of being applied.
    """

    def __init__(self, bench: Extrinsics, bound_deg: float = 0.5, step_deg: float = 0.1,
                 confirm_windows: int = 3, min_gain: float = 0.002):
        self.bench = bench
        self.current = Extrinsics(bench.R.copy(), bench.t.copy())
        self.bound = np.deg2rad(bound_deg)
        self.step = np.deg2rad(step_deg)
        self.confirm = confirm_windows
        self.min_gain = min_gain
        self._candidate: np.ndarray | None = None
        self._streak = 0
        self._offset = np.zeros(3)
        self.fault = False

    def _score(self, offset: np.ndarray, thermal: np.ndarray, t_cam: PinholeCamera,
               rgb_edges: np.ndarray, depth: np.ndarray, r_cam: PinholeCamera) -> float:
        T = Extrinsics(so3_exp(offset) @ self.bench.R, self.bench.t)
        warped = reproject_to_reference(gradient_magnitude(thermal), t_cam, depth, r_cam, T)
        return normalized_mutual_information(warped, rgb_edges)

    def update(self, rgb: np.ndarray, rgb_cam: PinholeCamera, thermal: np.ndarray,
               thermal_cam: PinholeCamera, depth: np.ndarray) -> Extrinsics:
        rgb_edges = gradient_magnitude(rgb if rgb.ndim == 2 else rgb.mean(axis=2))
        base = self._score(self._offset, thermal, thermal_cam, rgb_edges, depth, rgb_cam)
        best, best_off = base, self._offset
        for axis in range(3):
            for sign in (-1, 1):
                off = self._offset.copy()
                off[axis] += sign * self.step
                s = self._score(off, thermal, thermal_cam, rgb_edges, depth, rgb_cam)
                if s > best + self.min_gain:
                    best, best_off = s, off
        if best_off is self._offset:
            self._streak = 0
            self._candidate = None
            return self.current
        if np.linalg.norm(best_off) > self.bound:
            self.fault = True
            return self.current
        if self._candidate is not None and np.allclose(self._candidate, best_off):
            self._streak += 1
        else:
            self._candidate, self._streak = best_off, 1
        if self._streak >= self.confirm:
            self._offset = best_off
            self.current = Extrinsics(so3_exp(self._offset) @ self.bench.R, self.bench.t.copy())
            self._streak = 0
            self._candidate = None
        return self.current
