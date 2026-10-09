"""PX4 and ArduPilot adapters over MAVLink (pymavlink).

PX4 can alternatively be driven natively over ROS 2 with uXRCE-DDS
(px4_msgs/TrajectorySetpoint + OffboardControlMode); the ROS 2 node in
ros2/skyvision_node.py shows that path. This MAVLink version works with both
autopilots and from a plain Python process (PX4 SITL: udpin:0.0.0.0:14540).

Threading model: ONE receive thread owns the socket. It updates the state
snapshot and files every other message into per-type queues, so command
acknowledgements and mission-protocol replies are never "stolen" between
threads. Sends are serialised with a lock (control loop at 50-100 Hz plus
commands from the mission thread).

Frames: SkyVision uses ENU; MAVLink LOCAL_NED uses NED. Conversion:
    x_ned = y_enu, y_ned = x_enu, z_ned = -z_enu
"""
from __future__ import annotations

import collections
import threading
import time

import numpy as np

from ..core.types import State, VelocityCommand
from .base import VehicleCapabilities, VehicleInterface

try:
    from pymavlink import mavutil  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    mavutil = None

# SET_POSITION_TARGET_LOCAL_NED type_mask: use velocity + yaw rate only
# (ignore position bits 0-2, acceleration bits 6-8 and yaw bit 10)
VEL_YAWRATE_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 10)

# PX4 custom modes (main, sub) used with MAV_CMD_DO_SET_MODE
PX4_MODES = {
    "OFFBOARD": (6, 0),
    "POSCTL": (3, 0),
    "AUTO.LOITER": (4, 3),
    "AUTO.RTL": (4, 5),
    "AUTO.LAND": (4, 6),
    "AUTO.TAKEOFF": (4, 2),
}

_STATE_MSGS = {"ESC_STATUS", "ESC_TELEMETRY_1_TO_4", "ESC_TELEMETRY_5_TO_8",   # motor rpm (PX4 / ArduPilot)
               "LOCAL_POSITION_NED", "ATTITUDE", "GPS_RAW_INT", "HEARTBEAT", "HOME_POSITION",
               "GLOBAL_POSITION_INT", "EXTENDED_SYS_STATE", "ESTIMATOR_STATUS"}


def enu_to_ned(v: np.ndarray) -> np.ndarray:
    return np.array([v[1], v[0], -v[2]])


def ned_to_enu(v: np.ndarray) -> np.ndarray:
    return np.array([v[1], v[0], -v[2]])


class MavlinkVehicle(VehicleInterface):
    """Common MAVLink logic. Subclasses define how modes are set."""

    caps = VehicleCapabilities(velocity_setpoints=True, max_setpoint_rate_hz=50.0)

    def __init__(self, url: str = "udpin:0.0.0.0:14540", source_system: int = 191):
        if mavutil is None:
            raise ImportError("pip install pymavlink")
        self.url = url
        self.source_system = source_system
        self.master = None
        self._state = State(0.0, np.zeros(3), np.zeros(3))
        self._lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self._queues: dict[str, collections.deque] = collections.defaultdict(lambda: collections.deque(maxlen=200))
        self._qcond = threading.Condition()
        self._rx: threading.Thread | None = None
        self._running = False
        self._boot = time.monotonic()
        self.armed = False
        self.custom_mode = 0
        self.home_lat_lon_alt: tuple[float, float, float] | None = None
        self.home_local_enu: np.ndarray | None = None     # home in the EKF local frame
        self.local_pos_stamp = 0.0
        self.landed_state = 0
        self.statustext: collections.deque = collections.deque(maxlen=100)
        self.motor_rpm: dict[int, float] = {}     # motor index -> rpm (needs ESC telemetry / bidirectional DShot)
        self.motor_rpm_stamp = 0.0

    # ---------------------------------------------------------- connection
    def connect(self, timeout: float = 15.0) -> None:
        self.master = mavutil.mavlink_connection(self.url, source_system=self.source_system)
        if not self.master.wait_heartbeat(timeout=timeout):
            raise TimeoutError(f"no heartbeat on {self.url}")
        self._running = True
        self._rx = threading.Thread(target=self._rx_loop, daemon=True, name="mavlink-rx")
        self._rx.start()
        m = mavutil.mavlink
        for msg_id, hz in ((m.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 50), (m.MAVLINK_MSG_ID_ATTITUDE, 50),
                           (m.MAVLINK_MSG_ID_HOME_POSITION, 1), (m.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 5),
                           (m.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10), (291, 10)):    # 291 = ESC_STATUS
            self.command_long(m.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, 1e6 / hz, wait_ack=False)

    def _rx_loop(self) -> None:
        while self._running:
            try:
                msg = self.master.recv_match(blocking=True, timeout=0.5)
            except Exception:
                continue
            if msg is None:
                continue
            t = msg.get_type()
            if t == "BAD_DATA":
                continue
            if msg.get_srcSystem() != self.master.target_system:
                continue
            if t in _STATE_MSGS:
                self._update_state(t, msg)
            if t == "STATUSTEXT":
                self.statustext.append((time.monotonic(), msg.text))
            with self._qcond:
                self._queues[t].append(msg)
                self._qcond.notify_all()

    def _update_state(self, t: str, msg) -> None:
        with self._lock:
            if t == "LOCAL_POSITION_NED":
                self._state.position = ned_to_enu(np.array([msg.x, msg.y, msg.z]))
                self._state.velocity = ned_to_enu(np.array([msg.vx, msg.vy, msg.vz]))
                self._state.stamp = time.monotonic()
                self.local_pos_stamp = self._state.stamp
            elif t == "ATTITUDE":
                # NED yaw (from north, clockwise) -> ENU yaw (from east, CCW)
                self._state.yaw = float(np.pi / 2 - msg.yaw)
            elif t == "GPS_RAW_INT":
                self._state.gnss_valid = msg.fix_type >= 3
            elif t == "HEARTBEAT" and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self.custom_mode = msg.custom_mode
            elif t == "HOME_POSITION":
                self.home_lat_lon_alt = (msg.latitude * 1e-7, msg.longitude * 1e-7, msg.altitude * 1e-3)
                self.home_local_enu = ned_to_enu(np.array([msg.x, msg.y, msg.z]))
            elif t == "EXTENDED_SYS_STATE":
                self.landed_state = msg.landed_state
            elif t == "ESC_STATUS":                              # PX4: 4 ESCs per message from `index`
                for i, r in enumerate(msg.rpm):
                    self.motor_rpm[msg.index + i] = float(r)
                self.motor_rpm_stamp = time.monotonic()
            elif t in ("ESC_TELEMETRY_1_TO_4", "ESC_TELEMETRY_5_TO_8"):   # ArduPilot
                base = 0 if t.endswith("1_TO_4") else 4
                for i, r in enumerate(msg.rpm):
                    self.motor_rpm[base + i] = float(r)
                self.motor_rpm_stamp = time.monotonic()

    def rotor_rpms(self, max_age_s: float = 0.5) -> np.ndarray:
        """Latest motor speeds (rpm) of spinning motors, empty if stale/absent.
        Feed to Autonomy.update_rotors() with the motors' maximum rpm.
        (Not verified against a real flight controller here.)"""
        with self._lock:
            if time.monotonic() - self.motor_rpm_stamp > max_age_s:
                return np.zeros(0)
            r = np.array([v for v in self.motor_rpm.values() if v > 0])
        return r

    def wait_msg(self, types: str | list[str], timeout: float = 3.0, cond=None):
        """Next queued message of the given type(s) (optionally matching cond)."""
        types = [types] if isinstance(types, str) else types
        end = time.monotonic() + timeout
        with self._qcond:
            while True:
                for t in types:
                    q = self._queues[t]
                    while q:
                        m = q.popleft()
                        if cond is None or cond(m):
                            return m
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._qcond.wait(left)

    def flush(self, types: list[str]) -> None:
        with self._qcond:
            for t in types:
                self._queues[t].clear()

    def state(self) -> State:
        with self._lock:
            s = self._state
            return State(s.stamp, s.position.copy(), s.velocity.copy(), s.yaw, s.position_cov.copy(),
                         s.gnss_valid)

    def _time_boot_ms(self) -> int:
        return int((time.monotonic() - self._boot) * 1000) & 0xFFFFFFFF

    # ------------------------------------------------------------ commands
    def command_long(self, cmd: int, p1=0, p2=0, p3=0, p4=0, p5=0, p6=0, p7=0, wait_ack: bool = True,
                     timeout: float = 3.0):
        if wait_ack:
            self.flush(["COMMAND_ACK"])
        with self._tx_lock:
            self.master.mav.command_long_send(self.master.target_system, self.master.target_component,
                                              cmd, 0, p1, p2, p3, p4, p5, p6, p7)
        if not wait_ack:
            return None
        ack = self.wait_msg("COMMAND_ACK", timeout, cond=lambda m: m.command == cmd)
        if ack is None:
            raise TimeoutError(f"no COMMAND_ACK for command {cmd}")
        return ack.result

    def set_param(self, name: str, value: float, is_int: bool = True, timeout: float = 3.0) -> float:
        ptype = (mavutil.mavlink.MAV_PARAM_TYPE_INT32 if is_int else mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
        self.flush(["PARAM_VALUE"])
        # PX4 encodes INT32 params bytewise inside the float field
        if is_int:
            import struct
            wire = struct.unpack("<f", struct.pack("<i", int(value)))[0]
        else:
            wire = float(value)
        with self._tx_lock:
            self.master.mav.param_set_send(self.master.target_system, self.master.target_component,
                                           name.encode(), wire, ptype)
        pv = self.wait_msg("PARAM_VALUE", timeout, cond=lambda m: m.param_id.rstrip("\x00") == name)
        if pv is None:
            raise TimeoutError(f"param {name} not acknowledged")
        return pv.param_value

    def heartbeat(self) -> None:
        with self._tx_lock:
            self.master.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                                           mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)

    def send_velocity(self, cmd: VelocityCommand) -> None:
        v = enu_to_ned(cmd.velocity)
        with self._tx_lock:
            self.master.mav.set_position_target_local_ned_send(
                self._time_boot_ms(), self.master.target_system, self.master.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED, VEL_YAWRATE_MASK,
                0, 0, 0, float(v[0]), float(v[1]), float(v[2]), 0, 0, 0, 0, float(-cmd.yaw_rate))

    def hold(self) -> None:
        self.send_velocity(VelocityCommand(0.0, np.zeros(3)))

    def arm(self, timeout: float = 5.0) -> None:
        res = self.command_long(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        if res != mavutil.mavlink.MAV_RESULT_ACCEPTED:
            raise RuntimeError(f"arming rejected (result {res}); recent: {list(self.statustext)[-3:]}")
        end = time.monotonic() + timeout
        while not self.armed and time.monotonic() < end:
            time.sleep(0.05)
        if not self.armed:
            raise TimeoutError("vehicle did not report armed")

    def upload_geofence(self, polygon_enu: np.ndarray, z_max: float, home_lat: float | None = None,
                        home_lon: float | None = None) -> None:
        """Upload an inclusion polygon via the MAVLink mission protocol
        (MAV_MISSION_TYPE_FENCE). Polygon given in the autopilot's LOCAL ENU
        frame (the same frame as state()); it is expressed relative to home
        and converted with a local flat-earth approximation. z_max is applied
        via the autopilot's max-altitude fence parameter."""
        offset = np.zeros(2)
        if home_lat is None:
            if self.home_lat_lon_alt is None:
                raise RuntimeError("home position unknown; wait for HOME_POSITION")
            home_lat, home_lon, _ = self.home_lat_lon_alt
            if self.home_local_enu is not None:
                offset = self.home_local_enu[:2]
        R = 6378137.0
        pts = []
        for e, n in np.asarray(polygon_enu, float) - offset:
            lat = home_lat + np.degrees(n / R)
            lon = home_lon + np.degrees(e / (R * np.cos(np.radians(home_lat))))
            pts.append((lat, lon))
        m = mavutil.mavlink
        self.flush(["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"])
        with self._tx_lock:
            self.master.mav.mission_count_send(self.master.target_system, self.master.target_component,
                                               len(pts), m.MAV_MISSION_TYPE_FENCE)
        sent = set()
        while len(sent) < len(pts):
            req = self.wait_msg(["MISSION_REQUEST_INT", "MISSION_REQUEST"], 3.0)
            if req is None:
                raise TimeoutError("fence upload: no MISSION_REQUEST")
            lat, lon = pts[req.seq]
            with self._tx_lock:
                self.master.mav.mission_item_int_send(
                    self.master.target_system, self.master.target_component, req.seq,
                    m.MAV_FRAME_GLOBAL, m.MAV_CMD_NAV_FENCE_POLYGON_VERTEX_INCLUSION,
                    0, 1, len(pts), 0, 0, 0, int(lat * 1e7), int(lon * 1e7), 0, m.MAV_MISSION_TYPE_FENCE)
            sent.add(req.seq)
        ack = self.wait_msg("MISSION_ACK", 3.0)
        if ack is None or ack.type != m.MAV_MISSION_ACCEPTED:
            raise RuntimeError(f"fence upload rejected: {ack}")
        self.on_fence_uploaded(z_max)

    def on_fence_uploaded(self, z_max: float) -> None:
        pass

    def close(self) -> None:
        self._running = False
        if self._rx is not None:
            self._rx.join(timeout=1.0)
        if self.master is not None:
            self.master.close()


class PX4Vehicle(MavlinkVehicle):
    """PX4: stream setpoints at >2 Hz BEFORE switching to OFFBOARD, or PX4
    rejects the mode switch. COM_OF_LOSS_T (offboard loss timeout) and
    COM_OBL_RC_ACT (action) make the FC act if the companion stops."""

    def set_mode(self, name: str) -> None:
        main, sub = PX4_MODES[name]
        base = mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        res = self.command_long(mavutil.mavlink.MAV_CMD_DO_SET_MODE, base, main, sub)
        if res != mavutil.mavlink.MAV_RESULT_ACCEPTED:
            raise RuntimeError(f"mode {name} rejected (result {res}); recent: {list(self.statustext)[-3:]}")

    def in_mode(self, name: str) -> bool:
        main, sub = PX4_MODES[name]
        return ((self.custom_mode >> 16) & 0xFF) == main and ((self.custom_mode >> 24) & 0xFF) == sub

    def prepare_for_arming(self) -> None:
        """PX4 does not allow arming in AUTO.LAND/RTL (e.g. right after a
        landing); switch to Hold (AUTO.LOITER), which is armable without RC."""
        if not (self.in_mode("AUTO.LOITER") or self.in_mode("POSCTL")):
            self.set_mode("AUTO.LOITER")
            time.sleep(0.3)

    def enter_offboard(self, prestream_s: float = 1.0, rate_hz: float = 20.0) -> None:
        t_end = time.monotonic() + prestream_s
        while time.monotonic() < t_end:
            self.hold()
            self.heartbeat()
            time.sleep(1.0 / rate_hz)
        self.set_mode("OFFBOARD")

    def land(self) -> None:
        self.set_mode("AUTO.LAND")

    def on_fence_uploaded(self, z_max: float) -> None:
        self.set_param("GF_MAX_VER_DIST", float(z_max), is_int=False)


class ArduPilotVehicle(MavlinkVehicle):
    """ArduPilot Copter in GUIDED. Set FS_GCS / FS_OPTIONS for companion loss
    behaviour. For Plane, velocity setpoints are not supported; use
    fixed-wing guidance targets (see fixedwing/) instead."""

    COPTER_MODES = {"GUIDED": 4, "LAND": 9, "RTL": 6, "LOITER": 5}

    def set_mode(self, name: str) -> None:
        res = self.command_long(mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, self.COPTER_MODES[name])
        if res != mavutil.mavlink.MAV_RESULT_ACCEPTED:
            raise RuntimeError(f"mode {name} rejected (result {res})")

    def land(self) -> None:
        self.set_mode("LAND")

    def on_fence_uploaded(self, z_max: float) -> None:
        self.set_param("FENCE_ALT_MAX", float(z_max), is_int=False)
