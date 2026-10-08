"""Vehicle abstraction layer: one interface, one adapter per autopilot."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..core.types import State, VelocityCommand


@dataclass
class VehicleCapabilities:
    velocity_setpoints: bool = True
    attitude_setpoints: bool = False
    max_setpoint_rate_hz: float = 50.0
    native_geofence: bool = True
    speed_cap_scale: float = 1.0      # e.g. <1 on airframes with slower command paths


class VehicleInterface(ABC):
    caps = VehicleCapabilities()

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def state(self) -> State: ...

    @abstractmethod
    def send_velocity(self, cmd: VelocityCommand) -> None: ...

    @abstractmethod
    def hold(self) -> None:
        """Brake and hover (multirotor) / loiter (fixed-wing)."""

    @abstractmethod
    def land(self) -> None: ...

    @abstractmethod
    def upload_geofence(self, polygon_enu: np.ndarray, z_max: float) -> None: ...

    def heartbeat(self) -> None:
        """Companion heartbeat to the flight controller; FC failsafe triggers
        if this stops (configure the FC's offboard-loss timeout to ~0.5 s)."""
