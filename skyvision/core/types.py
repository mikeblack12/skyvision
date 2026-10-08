"""Shared data types passed between pipeline stages.

All positions are in a local East-North-Up (ENU) world frame in metres unless
stated otherwise. Timestamps are seconds on the system monotonic clock,
already corrected to exposure mid-point (see core.timesync).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Optional

import numpy as np


class Modality(str, Enum):
    RGB = "rgb"
    THERMAL = "thermal"
    STEREO_LEFT = "stereo_left"
    STEREO_RIGHT = "stereo_right"
    NIR = "nir"


class ObjectClass(IntEnum):
    PERSON = 0
    VEHICLE = 1
    ANIMAL = 2
    POLE = 3
    WIRE = 4
    STATIC_OBSTACLE = 5
    UNKNOWN = 6


# Classes that must be protected with a larger clearance and that the
# thermal-only redundancy channel is allowed to add on its own.
VULNERABLE_CLASSES = frozenset({ObjectClass.PERSON, ObjectClass.ANIMAL})


class SemanticClass(IntEnum):
    """Navigation segmentation classes (12) used by the semantic cost layer."""
    SKY = 0
    GROUND = 1
    ROAD = 2
    VEGETATION_SOFT = 3
    TREE_TRUNK = 4
    BUILDING = 5
    WATER = 6
    GLASS = 7
    WIRE = 8
    POLE = 9
    DYNAMIC_AGENT = 10
    UNKNOWN = 11


@dataclass
class Frame:
    modality: Modality
    stamp: float                 # corrected exposure mid-point (s)
    image: np.ndarray            # HxW or HxWxC; thermal is raw uint16 counts
    seq: int = 0
    meta: dict = field(default_factory=dict)


@dataclass
class ImuSample:
    stamp: float
    gyro: np.ndarray             # rad/s, body frame (3,)
    accel: np.ndarray            # m/s^2, body frame (3,)


@dataclass
class State:
    """Vehicle state estimate."""
    stamp: float
    position: np.ndarray                       # (3,) ENU
    velocity: np.ndarray                       # (3,) ENU
    yaw: float = 0.0
    position_cov: np.ndarray = field(default_factory=lambda: np.eye(3) * 0.01)
    gnss_valid: bool = False

    def position_sigma(self) -> float:
        """Largest 1-sigma horizontal position uncertainty (m)."""
        return float(np.sqrt(np.max(np.linalg.eigvalsh(self.position_cov[:2, :2]))))


@dataclass
class Detection2D:
    box: np.ndarray              # (4,) x1, y1, x2, y2 in pixels
    cls: ObjectClass
    score: float
    source: str = "fused"        # "fused" or "thermal"


@dataclass
class Detection3D:
    center: np.ndarray           # (3,) world
    size: np.ndarray             # (3,) metres
    cls: ObjectClass
    score: float
    stamp: float
    source: str = "fused"


@dataclass
class Track:
    track_id: int
    cls: ObjectClass
    mean: np.ndarray             # (6,) px py pz vx vy vz
    cov: np.ndarray              # (6,6)
    size: np.ndarray
    last_stamp: float
    hits: int = 1
    misses: int = 0

    @property
    def position(self) -> np.ndarray:
        return self.mean[:3]

    @property
    def velocity(self) -> np.ndarray:
        return self.mean[3:]

    def predict_path(self, horizon: float, dt: float = 0.1) -> list[tuple[np.ndarray, float]]:
        """Constant-velocity prediction: list of (position, 1-sigma radius)."""
        out = []
        steps = int(round(horizon / dt))
        pos_sig = float(np.sqrt(np.trace(self.cov[:3, :3]) / 3.0))
        vel_sig = float(np.sqrt(np.trace(self.cov[3:, 3:]) / 3.0))
        for k in range(1, steps + 1):
            t = k * dt
            out.append((self.position + self.velocity * t, pos_sig + vel_sig * t))
        return out


class IntegrityLevel(IntEnum):
    """Perception Integrity Level: higher is healthier."""
    FC_FAILSAFE = 0
    SAFE_STOP = 1
    CONSERVATIVE = 2
    DEGRADED = 3
    NOMINAL = 4


@dataclass
class HealthReport:
    """Per-module health published each cycle; values in [0,1], 1 = healthy."""
    stamp: float
    vio: float = 1.0
    depth_valid_fraction: float = 1.0
    rgb_ok: bool = True
    thermal_ok: bool = True
    stereo_ok: bool = True
    ood_score: float = 0.0           # 0 in-distribution, 1 far out
    planner_ok: bool = True
    companion_heartbeat: bool = True
    calibration_fault: bool = False

    def modalities_degraded(self) -> int:
        return int(not self.rgb_ok) + int(not self.thermal_ok) + int(not self.stereo_ok)


@dataclass
class VelocityCommand:
    stamp: float
    velocity: np.ndarray             # (3,) ENU m/s
    yaw_rate: float = 0.0
    source: str = "planner"

    def copy(self) -> "VelocityCommand":
        return VelocityCommand(self.stamp, self.velocity.copy(), self.yaw_rate, self.source)


@dataclass
class Trajectory:
    """Time-parameterised trajectory sampled at fixed dt."""
    t0: float
    dt: float
    positions: np.ndarray            # (N,3)
    velocities: np.ndarray           # (N,3)
    cost: float = float("inf")
    feasible: bool = False
    label: Optional[str] = None

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        idx = int(np.clip((t - self.t0) / self.dt, 0, len(self.positions) - 1))
        return self.positions[idx], self.velocities[idx]
