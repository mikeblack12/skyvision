"""ROS 2 integration node (Humble / Jazzy) for PX4 over uXRCE-DDS.

Subscribes
    /skyvision/depth_points   sensor_msgs/PointCloud2  world-frame raw stereo points (from the
                                                       Isaac ROS ESS / VPI node, transformed by TF)
    /skyvision/detections3d   vision_msgs/Detection3DArray  lifted fused + thermal detections
    /skyvision/health         diagnostic_msgs/DiagnosticArray  per-module health
    /fmu/out/vehicle_odometry px4_msgs/VehicleOdometry
    /skyvision/goal           geometry_msgs/PoseStamped
Publishes
    /fmu/in/offboard_control_mode, /fmu/in/trajectory_setpoint (velocity)
    /skyvision/telemetry      std_msgs/String (JSON)

Executors: control timer 100 Hz on a real-time-priority thread (pin it to
the isolated cores, see deploy/jetson_setup.sh), planning 20 Hz.

This file requires rclpy, px4_msgs, vision_msgs and sensor_msgs_py on the
Jetson; it is not exercised by the unit tests.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rclpy  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleOdometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402
from sensor_msgs_py import point_cloud2  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from vision_msgs.msg import Detection3DArray  # noqa: E402

from skyvision.core.config import load_config  # noqa: E402
from skyvision.core.types import (Detection3D, HealthReport, ObjectClass, State,  # noqa: E402
                                  VelocityCommand)
from skyvision.runtime.pipeline import Autonomy  # noqa: E402
from skyvision.vehicle.base import VehicleCapabilities, VehicleInterface  # noqa: E402

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


def ned_to_enu(v):
    return np.array([v[1], v[0], -v[2]])


class Px4DdsVehicle(VehicleInterface):
    caps = VehicleCapabilities(velocity_setpoints=True, max_setpoint_rate_hz=100.0)

    def __init__(self, node: Node):
        self.node = node
        self._state = State(0.0, np.zeros(3), np.zeros(3))
        node.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._odom, PX4_QOS)
        self.pub_mode = node.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", PX4_QOS)
        self.pub_sp = node.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", PX4_QOS)

    def _odom(self, m: VehicleOdometry) -> None:
        q = m.q  # w, x, y, z (FRD->NED)
        yaw_ned = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        cov = np.diag(np.maximum(np.asarray(m.position_variance, float), 1e-4))
        self._state = State(m.timestamp * 1e-6, ned_to_enu(m.position), ned_to_enu(m.velocity),
                            float(np.pi / 2 - yaw_ned), cov[[1, 0, 2]][:, [1, 0, 2]])

    def connect(self):
        pass

    def state(self):
        return self._state

    def _stamp_us(self) -> int:
        return self.node.get_clock().now().nanoseconds // 1000

    def send_velocity(self, cmd: VelocityCommand):
        mode = OffboardControlMode()
        mode.timestamp = self._stamp_us()
        mode.velocity = True
        self.pub_mode.publish(mode)
        sp = TrajectorySetpoint()
        sp.timestamp = mode.timestamp
        v = cmd.velocity
        sp.position = [float("nan")] * 3
        sp.velocity = [float(v[1]), float(v[0]), float(-v[2])]
        sp.yaw = float("nan")
        sp.yawspeed = float(-cmd.yaw_rate)
        self.pub_sp.publish(sp)

    def hold(self):
        self.send_velocity(VelocityCommand(0.0, np.zeros(3)))

    def land(self):
        self.node.get_logger().warn("land requested: send VEHICLE_CMD_NAV_LAND via /fmu/in/vehicle_command")

    def upload_geofence(self, polygon_enu, z_max):
        self.node.get_logger().info("upload the fence with QGroundControl / MAVLink mission protocol")


CLASS_MAP = {"person": ObjectClass.PERSON, "vehicle": ObjectClass.VEHICLE, "animal": ObjectClass.ANIMAL,
             "pole": ObjectClass.POLE, "wire": ObjectClass.WIRE}


class SkyVisionNode(Node):
    def __init__(self):
        super().__init__("skyvision")
        cfg_path = self.declare_parameter("config", "configs/multirotor.yaml").value
        self.vehicle = Px4DdsVehicle(self)
        self.auto = Autonomy(load_config(cfg_path), self.vehicle)
        self.dets: list[Detection3D] = []
        self.health = HealthReport(stamp=0.0)
        self.create_subscription(PointCloud2, "/skyvision/depth_points", self._points, 5)
        self.create_subscription(Detection3DArray, "/skyvision/detections3d", self._dets, 5)
        self.create_subscription(DiagnosticArray, "/skyvision/health", self._health, 5)
        self.create_subscription(PoseStamped, "/skyvision/goal", self._goal, 1)
        self.pub_tel = self.create_publisher(String, "/skyvision/telemetry", 5)
        self.create_timer(0.05, self._plan)
        self.create_timer(0.01, self._control)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _points(self, msg: PointCloud2):
        pts = np.array([[p[0], p[1], p[2]] for p in point_cloud2.read_points(msg, ("x", "y", "z"), skip_nans=True)])
        st = self.vehicle.state()
        self.auto.perception_update(self._now(), st.position, pts if len(pts) else np.zeros((0, 3)),
                                    self.dets, self.health)

    def _dets(self, msg: Detection3DArray):
        out = []
        for d in msg.detections:
            if not d.results:
                continue
            hyp = max(d.results, key=lambda r: r.hypothesis.score)
            c = d.bbox.center.position
            s = d.bbox.size
            out.append(Detection3D(np.array([c.x, c.y, c.z]), np.array([s.x, s.y, s.z]),
                                   CLASS_MAP.get(hyp.hypothesis.class_id, ObjectClass.UNKNOWN),
                                   float(hyp.hypothesis.score), self._now()))
        self.dets = out

    def _health(self, msg: DiagnosticArray):
        kv = {v.key: v.value for s in msg.status for v in s.values}
        self.health = HealthReport(
            stamp=self._now(), vio=float(kv.get("vio", 1.0)),
            depth_valid_fraction=float(kv.get("depth_valid_fraction", 1.0)),
            rgb_ok=kv.get("rgb_ok", "true") == "true", thermal_ok=kv.get("thermal_ok", "true") == "true",
            stereo_ok=kv.get("stereo_ok", "true") == "true", ood_score=float(kv.get("ood", 0.0)),
            calibration_fault=kv.get("calibration_fault", "false") == "true")

    def _goal(self, msg: PoseStamped):
        p = msg.pose.position
        self.auto.set_goal(np.array([p.x, p.y, p.z]))

    def _plan(self):
        self.auto.plan_step(self._now())

    def _control(self):
        self.auto.control_step(self._now())
        t = self.auto.telemetry
        self.pub_tel.publish(String(data=json.dumps({"level": t.level.name, "cap": t.speed_cap,
                                                     "cbf": t.cbf_active, "plan": t.plan_label,
                                                     "action": t.action, "reasons": t.reasons})))


def main():
    rclpy.init()
    node = SkyVisionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
