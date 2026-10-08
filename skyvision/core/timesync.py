"""Multi-sensor time synchronisation and motion compensation.

* Corrects raw capture stamps to exposure mid-point using calibrated
  per-sensor delays (estimated with Kalibr, refined by VIO).
* Pairs RGB and thermal frames by nearest corrected timestamp, rejecting
  pairs further apart than a tolerance.
* Computes the rotation that occurred between two stamps by integrating the
  gyro, so the thermal feature map can be warped to the RGB stamp. Rotation
  dominates image motion on a drone and a pure-rotation warp needs no depth.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .types import Frame, ImuSample, Modality


@dataclass
class SensorTiming:
    transport_delay: float = 0.0     # s, capture-stamp minus true exposure end
    exposure: float = 0.0            # s
    thermal_time_constant: float = 0.0  # s (microbolometer lag, ~0.010)

    def correction(self) -> float:
        """Seconds to subtract from the driver stamp to get exposure mid-point."""
        return self.transport_delay + 0.5 * self.exposure + self.thermal_time_constant


class TimeSync:
    def __init__(self, timings: dict[Modality, SensorTiming], max_pair_gap: float = 0.020,
                 buffer_len: int = 8, imu_buffer_s: float = 2.0):
        self.timings = timings
        self.max_pair_gap = max_pair_gap
        self.buffers: dict[Modality, deque[Frame]] = {m: deque(maxlen=buffer_len) for m in Modality}
        self.imu: deque[ImuSample] = deque()
        self.imu_buffer_s = imu_buffer_s

    # ----------------------------------------------------------------- ingest
    def add_frame(self, frame: Frame, raw_stamp: Optional[float] = None) -> Frame:
        stamp = frame.stamp if raw_stamp is None else raw_stamp
        timing = self.timings.get(frame.modality, SensorTiming())
        frame.stamp = stamp - timing.correction()
        self.buffers[frame.modality].append(frame)
        return frame

    def add_imu(self, sample: ImuSample) -> None:
        self.imu.append(sample)
        while self.imu and sample.stamp - self.imu[0].stamp > self.imu_buffer_s:
            self.imu.popleft()

    # ---------------------------------------------------------------- pairing
    def latest(self, modality: Modality) -> Optional[Frame]:
        buf = self.buffers[modality]
        return buf[-1] if buf else None

    def pair(self, anchor: Modality, other: Modality) -> Optional[tuple[Frame, Frame, float]]:
        """Newest anchor frame with the nearest `other` frame.

        Returns (anchor_frame, other_frame, other_age) where other_age =
        anchor.stamp - other.stamp (positive if `other` is older), or None if
        no frame of `other` lies within max_pair_gap.
        """
        a = self.latest(anchor)
        buf = self.buffers[other]
        if a is None or not buf:
            return None
        best = min(buf, key=lambda f: abs(f.stamp - a.stamp))
        gap = a.stamp - best.stamp
        if abs(gap) > self.max_pair_gap:
            return None
        return a, best, gap

    def staleness(self, modality: Modality, now: float) -> float:
        f = self.latest(modality)
        return float("inf") if f is None else now - f.stamp

    # --------------------------------------------------- motion compensation
    def integrate_rotation(self, t0: float, t1: float) -> np.ndarray:
        """Rotation matrix R_{t1<-t0}: body orientation change from t0 to t1.

        Gyro samples are integrated with the exponential map (first order per
        sample). If t1 < t0 the inverse rotation is returned.
        """
        if t1 < t0:
            return self.integrate_rotation(t1, t0).T
        samples = list(self.imu)
        if len(samples) < 2:
            return np.eye(3)
        stamps = [s.stamp for s in samples]
        R = np.eye(3)
        i = max(bisect_left(stamps, t0) - 1, 0)
        t = t0
        while t < t1 and i < len(samples):
            nxt = samples[i + 1].stamp if i + 1 < len(samples) else t1
            seg_end = min(nxt, t1)
            dt = seg_end - t
            if dt > 0:
                R = R @ so3_exp(samples[i].gyro * dt)
            t = seg_end
            i += 1
        # body rotated by R from t0 to t1; points seen in camera rotate by R^T
        return R

    def rotation_homography(self, K: np.ndarray, R_cam_body: np.ndarray, t_from: float,
                            t_to: float) -> np.ndarray:
        """Homography warping an image taken at t_from to the view at t_to.

        H = K * R_rel * K^-1, with R_rel the camera-frame rotation between
        the two stamps (pure rotation; translation is neglected).
        """
        R_body = self.integrate_rotation(t_from, t_to)
        R_cam = R_cam_body @ R_body.T @ R_cam_body.T
        return K @ R_cam @ np.linalg.inv(K)


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues' formula."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + skew(w)
    k = w / theta
    K = skew(k)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def so3_log(R: np.ndarray) -> np.ndarray:
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    theta = np.arccos(cos)
    if theta < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return theta / (2 * np.sin(theta)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
