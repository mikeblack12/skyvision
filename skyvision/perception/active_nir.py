"""Active NIR on/off differencing (the optical sorter's controlled lighting).

A sorter lights every grain with the same lamp so only the grain changes the
picture. Outdoors the sun and sky change everything, so we do the next best
thing: fire our own NIR illuminator on alternate frames and subtract.

    D = lit - aligned(unlit)

Sunlight, sky and anything far away cancel; what is left is light that
came back from OUR lamp, which falls off with range squared. So D is

  * a near-field mask: anything bright in D is within a few metres, even if
    it has no texture for stereo and no colour or thermal contrast;
  * a thin-structure detector: a wire 1-2 px wide against a grey sky has
    almost no contrast in a normal image, but it is the only thing near the
    lamp in that part of the frame, so it stands out in D. A Hessian ridge
    filter then finds line-shaped responses and rejects blobs;
  * a coarse range: for reflectance rho, D ~ I0 * rho / r^2, so with rho
    unknown in [rho_min, rho_max] the range lies in an interval; the safety
    layer uses the NEAR end.

Motion between the two frames is removed with phase correlation (global
shift), which is right for small inter-frame motion at 60+ fps. Residual
parallax at depth edges leaves thin artefacts; they are short and are
removed by the length test on ridge components.

Hardware: `OakDFloodToggler` (bottom of file) alternates the flood light of
an OAK-D Pro / Pro W. It is written against the DepthAI API but has NOT been
run on hardware here: test it on the bench before flight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


# --------------------------------------------------------------------------
# alignment and differencing
# --------------------------------------------------------------------------
def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(dy, dx) such that b shifted by (dy, dx) best matches a (sub-pixel)."""
    A = np.fft.fft2(a - a.mean())
    B = np.fft.fft2(b - b.mean())
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    r = np.fft.ifft2(R).real
    iy, ix = np.unravel_index(np.argmax(r), r.shape)
    # parabolic sub-pixel refinement
    def sub(m, p, n):
        y0, y1, y2 = m[(p - 1) % n], m[p], m[(p + 1) % n]
        den = y0 - 2 * y1 + y2
        return 0.0 if abs(den) < 1e-12 else 0.5 * (y0 - y2) / den
    dy = iy + sub(r[:, ix], iy, r.shape[0])
    dx = ix + sub(r[iy, :], ix, r.shape[1])
    if dy > r.shape[0] / 2:
        dy -= r.shape[0]
    if dx > r.shape[1] / 2:
        dx -= r.shape[1]
    return float(dy), float(dx)


@dataclass
class DiffResult:
    diff: np.ndarray            # lit - aligned unlit
    shift: tuple[float, float]
    noise: float                # robust noise estimate of diff
    near_mask: np.ndarray       # diff significantly above noise: lamp return


def difference(lit: np.ndarray, unlit: np.ndarray, k_sigma: float = 5.0) -> DiffResult:
    lit = np.asarray(lit, float)
    unlit = np.asarray(unlit, float)
    dy, dx = phase_shift(lit, unlit)
    aligned = ndimage.shift(unlit, (dy, dx), order=1, mode="nearest")
    D = lit - aligned
    mad = float(np.median(np.abs(D - np.median(D)))) * 1.4826 + 1e-9
    near = D > k_sigma * mad
    return DiffResult(D, (dy, dx), mad, near)


# --------------------------------------------------------------------------
# thin structures
# --------------------------------------------------------------------------
def ridge_strength(img: np.ndarray, sigmas=(1.0, 1.5)) -> tuple[np.ndarray, np.ndarray]:
    """Bright-line response (scale-normalised Hessian): curvature across the
    line minus curvature along it, signed. Each scale is divided by its own
    robust noise level, so the result is in units of sigma and comparable
    across scales. Returns (response, angle of the line direction)."""
    best = np.full(img.shape, -np.inf)
    ang = np.zeros(img.shape)
    for s in sigmas:
        Ixx = ndimage.gaussian_filter(img, s, order=(0, 2)) * s * s
        Iyy = ndimage.gaussian_filter(img, s, order=(2, 0)) * s * s
        Ixy = ndimage.gaussian_filter(img, s, order=(1, 1)) * s * s
        tmp = np.sqrt(((Ixx - Iyy) / 2) ** 2 + Ixy ** 2)
        l1 = (Ixx + Iyy) / 2 - tmp           # most negative eigenvalue (across a bright line)
        l2 = (Ixx + Iyy) / 2 + tmp
        line = -l1 - np.abs(l2)
        line /= float(np.median(np.abs(l1 - np.median(l1)))) * 1.4826 + 1e-12
        theta = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy) + np.pi / 2
        upd = line > best
        best[upd] = line[upd]
        ang[upd] = theta[upd]
    return best, ang


@dataclass
class LineSegment:
    p0: np.ndarray            # (x, y) pixels
    p1: np.ndarray
    length_px: float
    strength: float
    pixels: np.ndarray        # (N, 2) (row, col)


def find_wires(D: np.ndarray, noise: float, k_ridge: float = 4.0, k_level: float = 1.5,
               min_length_px: float = 40.0, max_width_px: float = 6.0) -> list[LineSegment]:
    """Long, thin, bright components of the difference image: ridge response
    above `k_ridge` sigma and level above `k_level` x noise; then only
    components that are long, narrow and straight survive."""
    s, ang = ridge_strength(D)
    mask = (s > k_ridge) & (D > k_level * noise)
    out: list[LineSegment] = []
    taken = np.zeros(D.shape, bool)
    # group pixels by line ORIENTATION as well as adjacency, so a wire is not
    # merged with parallax artefacts or branches that touch it at an angle
    cands = []
    for b in np.deg2rad(np.arange(0, 180, 15)):
        dth = np.abs(((ang - b) + np.pi / 2) % np.pi - np.pi / 2)
        lab, n = ndimage.label(mask & (dth <= np.deg2rad(15)), structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            px = np.argwhere(lab == k)
            if len(px) < min_length_px:
                continue
            seg = _segment(px, D, min_length_px, max_width_px)
            if seg is not None:
                cands.append(seg)
    for seg in sorted(cands, key=lambda g: -g.length_px):     # keep the longest of overlapping detections
        if taken[tuple(seg.pixels.T)].mean() > 0.5:
            continue
        taken[tuple(seg.pixels.T)] = True
        out.append(seg)
    return out


def _segment(px: np.ndarray, D: np.ndarray, min_length_px: float, max_width_px: float) -> LineSegment | None:
    c = px.mean(0)
    _, S, Vt = np.linalg.svd(px - c, full_matrices=False)
    sd = S / np.sqrt(len(px))
    length = 2 * np.sqrt(3) * sd[0]          # extent of a uniform segment
    width = 2 * np.sqrt(3) * sd[1]
    if length < min_length_px or width > max_width_px or length < 6 * width:
        return None
    proj = (px - c) @ Vt[0]
    a, b = c + proj.min() * Vt[0], c + proj.max() * Vt[0]
    return LineSegment(a[::-1].copy(), b[::-1].copy(), float(proj.max() - proj.min()),
                       float(np.median(D[tuple(px.T)])), px)


def range_interval(diff_value: float, i0: float, rho_min: float = 0.05, rho_max: float = 0.8) -> tuple[float, float]:
    """Range bounds from the lamp return: D = i0 * rho / r^2."""
    d = max(float(diff_value), 1e-9)
    return float(np.sqrt(i0 * rho_min / d)), float(np.sqrt(i0 * rho_max / d))


def wire_hazard_points(seg: LineSegment, K: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray, i0: float,
                       step_px: float = 8.0, extra: float = 0.6) -> np.ndarray:
    """Hazard points (x, y, z, extra) along a detected wire, placed at the
    NEAR end of its range interval (conservative). K: 3x3 intrinsics; R_wc,
    t_wc: camera-to-world rotation and camera position."""
    n = max(2, int(seg.length_px / step_px) + 1)
    uv = seg.p0[None] + np.linspace(0, 1, n)[:, None] * (seg.p1 - seg.p0)[None]
    r_near, _ = range_interval(seg.strength, i0)
    rays = np.linalg.solve(K, np.c_[uv, np.ones(n)].T).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    pts = t_wc[None] + (R_wc @ rays.T).T * r_near
    return np.c_[pts, np.full(n, extra)]


# --------------------------------------------------------------------------
# synthetic frames (tests and bench)
# --------------------------------------------------------------------------
def synth_pair(h: int = 240, w: int = 320, wire: bool = True, wire_range: float = 4.0,
               wire_rho: float = 0.35, sky_level: float = 0.6, shift=(1.4, -2.3), i0: float = 2.0,
               noise: float = 0.004, seed: int = 0, wire_width: float = 1.2, angle_deg: float = 12.0,
               camouflage: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lit, unlit, wire_mask). Ambient: bright overcast sky over a textured
    far tree line. The wire's AMBIENT brightness equals the sky behind it
    (`camouflage`), so it is invisible without the lamp. Lamp return is
    i0*rho/r^2 for the wire and ~0 for the far scene."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    pad = 8
    H, W = h + 2 * pad, w + 2 * pad
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    tree_line = 0.65 * H + 6 * np.sin(X / 17.0) + 4 * np.sin(X / 5.3)
    amb = np.where(Y < tree_line, sky_level + 0.02 * np.sin(X / 40.0),
                   0.18 + 0.06 * ndimage.gaussian_filter(rng.random((H, W)), 1.2) * 4)
    amb += 0.01 * ndimage.gaussian_filter(rng.random((H, W)), 3)
    a = np.deg2rad(angle_deg)
    mask_big = np.zeros((H, W))
    if wire:
        d = np.abs((Y - 0.35 * H) * np.cos(a) - (X - W / 2) * np.sin(a))
        mask_big = np.clip(wire_width / 2 + 0.5 - d, 0, 1)
        if not camouflage:
            amb = amb * (1 - mask_big) + 0.1 * mask_big
    lamp = i0 * wire_rho / wire_range ** 2 * mask_big
    lamp += i0 * 0.3 / 60.0 ** 2          # far scene: essentially no return
    unlit_big = ndimage.shift(amb, shift, order=1, mode="nearest")
    lit = (amb + lamp)[pad:pad + h, pad:pad + w] + rng.normal(0, noise, (h, w))
    unlit = unlit_big[pad:pad + h, pad:pad + w] + rng.normal(0, noise, (h, w))
    return lit, unlit, mask_big[pad:pad + h, pad:pad + w] > 0.3


# --------------------------------------------------------------------------
# hardware hook (UNTESTED on hardware)
# --------------------------------------------------------------------------
class OakDFloodToggler:
    """Alternate the OAK-D Pro IR flood light every frame and pair frames
    as (lit, unlit). Written for DepthAI v2; NOT verified on a device here.

        tog = OakDFloodToggler(device, intensity=0.6)
        for frame in mono_queue:              # 60 fps mono/NIR stream
            pair = tog.push(frame.getCvFrame(), frame.getSequenceNum())
            if pair: res = difference(*pair)
    """

    def __init__(self, device, intensity: float = 0.6, dot_projector_off: bool = True):
        self.device = device
        self.intensity = float(np.clip(intensity, 0.0, 1.0))
        self._on = False
        self._prev = None
        if dot_projector_off:
            self._set_dots(0.0)     # the dot pattern would add texture to D; keep it off for differencing
        self._set_flood(0.0)

    def _set_flood(self, v: float) -> None:
        if hasattr(self.device, "setIrFloodLightIntensity"):       # DepthAI >= 2.21
            self.device.setIrFloodLightIntensity(v)
        elif hasattr(self.device, "setIrFloodLightBrightness"):    # older: milliamps 0..1500
            self.device.setIrFloodLightBrightness(v * 1500.0)
        else:
            raise RuntimeError("device has no IR flood light control (needs an OAK-D Pro / Pro W)")

    def _set_dots(self, v: float) -> None:
        if hasattr(self.device, "setIrLaserDotProjectorIntensity"):
            self.device.setIrLaserDotProjectorIntensity(v)
        elif hasattr(self.device, "setIrLaserDotProjectorBrightness"):
            self.device.setIrLaserDotProjectorBrightness(v * 1200.0)

    def push(self, image: np.ndarray, seq: int):
        """Feed frames in order; toggles the lamp and returns (lit, unlit)
        when a lit frame directly follows an unlit one. The lamp setting
        takes effect with a frame of latency on most sensors, so frames are
        labelled by the state commanded one frame earlier."""
        was_on = self._on
        self._on = not self._on
        self._set_flood(self.intensity if self._on else 0.0)
        out = None
        if self._prev is not None and self._prev[2] == seq - 1 and self._prev[1] != was_on:
            lit, unlit = (image, self._prev[0]) if was_on else (self._prev[0], image)
            out = (np.asarray(lit, float), np.asarray(unlit, float))
        self._prev = (image, was_on, seq)
        return out
