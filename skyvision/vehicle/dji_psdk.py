"""DJI enterprise adapter (Matrice 350 RTK, Matrice 30/3D series) via the
DJI Payload SDK (PSDK v3).

PSDK is a C library that runs on the companion computer connected through
the E-Port / SkyPort. This module defines the Python side; the native part
is a small C extension (`skyvision_psdk`, built from deploy/psdk_bridge.c in
your PSDK workspace) exposing:

    init(app_id, app_key, dev_cert) -> None
    obtain_joystick_authority() -> bool
    set_joystick_mode(horizontal="VELOCITY", vertical="VELOCITY", yaw="RATE",
                      frame="GROUND", stable=True)
    send_joystick(vx_north, vy_east, vz_up, yaw_rate_deg_s)
    get_state() -> dict(lat, lon, alt, vn, ve, vu, yaw_deg, gps_fix)
    emergency_brake(); land()

Command authority and rates through PSDK are lower than PX4 offboard, so the
capabilities advertise a reduced speed scale. Consumer DJI drones without an
SDK cannot be controlled by any third-party autonomy stack.
"""
from __future__ import annotations

import numpy as np

from ..core.types import State, VelocityCommand
from .base import VehicleCapabilities, VehicleInterface

try:
    import skyvision_psdk as _psdk  # type: ignore
except Exception:  # pragma: no cover - only on DJI hardware
    _psdk = None


class DJIPayloadSDKVehicle(VehicleInterface):
    caps = VehicleCapabilities(velocity_setpoints=True, max_setpoint_rate_hz=25.0,
                               native_geofence=True, speed_cap_scale=0.7)

    def __init__(self, app_id: str, app_key: str, dev_cert_path: str):
        if _psdk is None:
            raise ImportError("skyvision_psdk native bridge not built (see module docstring)")
        self.creds = (app_id, app_key, dev_cert_path)
        self._origin = None

    def connect(self) -> None:
        _psdk.init(*self.creds)
        if not _psdk.obtain_joystick_authority():
            raise RuntimeError("could not obtain DJI joystick authority (RC may hold it)")
        _psdk.set_joystick_mode(horizontal="VELOCITY", vertical="VELOCITY", yaw="RATE",
                                frame="GROUND", stable=True)

    def state(self) -> State:
        s = _psdk.get_state()
        R = 6378137.0
        if self._origin is None:
            self._origin = (s["lat"], s["lon"], s["alt"])
        lat0, lon0, alt0 = self._origin
        e = np.radians(s["lon"] - lon0) * R * np.cos(np.radians(lat0))
        n = np.radians(s["lat"] - lat0) * R
        return State(0.0, np.array([e, n, s["alt"] - alt0]), np.array([s["ve"], s["vn"], s["vu"]]),
                     float(np.radians(90 - s["yaw_deg"])), gnss_valid=s["gps_fix"] >= 3)

    def send_velocity(self, cmd: VelocityCommand) -> None:
        v = cmd.velocity
        _psdk.send_joystick(float(v[1]), float(v[0]), float(v[2]), float(-np.degrees(cmd.yaw_rate)))

    def hold(self) -> None:
        _psdk.emergency_brake()

    def land(self) -> None:
        _psdk.land()

    def upload_geofence(self, polygon_enu, z_max) -> None:
        # DJI enforces its own GEO zones; custom fences are enforced in the
        # SkyVision planner + CBF layer for DJI airframes.
        pass
