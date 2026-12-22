import json
import math
import time
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import psutil
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Image, Imu
from nav_msgs.msg import Odometry
from std_msgs.msg import UInt16


class SensorState:
    def __init__(self, stale_after):
        self.stale_after = stale_after
        self.arrivals = deque(maxlen=200)
        self.last_received = None
        self.count = 0
        self.data = {}

    def update(self, data):
        now = time.monotonic()
        self.arrivals.append(now)
        self.last_received = now
        self.count += 1
        self.data = data

    def snapshot(self):
        now = time.monotonic()

        age = (
            None if self.last_received is None
            else now - self.last_received
        )

        recent = [
            t for t in self.arrivals
            if now - t <= 5.0
        ]

        hz = 0.0

        if len(recent) >= 2:
            duration = recent[-1] - recent[0]
            if duration > 0:
                hz = (len(recent) - 1) / duration

        if age is None:
            status = "waiting"
        elif age > self.stale_after:
            status = "stale"
        else:
            status = "receiving"

        return {
            "status": status,
            "rate_hz": round(hz, 3),
            "age_sec": None if age is None else round(age, 3),
            "message_count": self.count,
            "data": self.data
        }


def vector3(v):
    return [float(v.x), float(v.y), float(v.z)]


def quaternion(q):
    return [float(q.x), float(q.y), float(q.z), float(q.w)]


def timestamp(msg):
    return {
        "sec": msg.header.stamp.sec,
        "nanosec": msg.header.stamp.nanosec
    }


def json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


class ObservationAdapter(Node):

    def __init__(self):
        super().__init__("mlcarp_observation_adapter")

        self.lock = threading.Lock()
        self.started = time.monotonic()

        self.sensors = {
            "lidar": SensorState(0.5),
            "camera": SensorState(1.0),
            "odometry": SensorState(0.5),
            "imu_raw": SensorState(0.5),
            "imu_filtered": SensorState(0.5),
            "battery": SensorState(10.0)
        }

        interfaces = [
            (
                LaserScan, "/scan_raw",
                self.on_lidar
            ),
            (
                Image,
                "/ascamera/camera_publisher/rgb0/image",
                self.on_camera
            ),
            (
                Odometry, "/odom",
                self.on_odometry
            ),
            (
                Imu, "/ros_robot_controller/imu_raw",
                lambda msg: self.on_imu("imu_raw", msg)
            ),
            (
                Imu, "/imu",
                lambda msg: self.on_imu("imu_filtered", msg)
            ),
            (
                UInt16, "/ros_robot_controller/battery",
                self.on_battery
            )
        ]

        self.subs = [
            self.create_subscription(
                msg_type, topic, callback,
                qos_profile_sensor_data
            )
            for msg_type, topic, callback in interfaces
        ]

        self.get_logger().info(
            "ML-CARP observation adapter started"
        )

    def update(self, name, data):
        with self.lock:
            self.sensors[name].update(data)

    def on_lidar(self, msg):
        ranges = np.asarray(msg.ranges, dtype=float)

        valid = (
            np.isfinite(ranges)
            & (ranges >= msg.range_min)
            & (ranges <= msg.range_max)
        )

        good = ranges[valid]

        clean_ranges = [
            float(r) if ok else None
            for r, ok in zip(ranges, valid)
        ]

        self.update("lidar", {
            "stamp": timestamp(msg),
            "frame": msg.header.frame_id,
            "positions": len(ranges),
            "valid_count": int(valid.sum()),
            "valid_percent": (
                float(valid.mean() * 100)
                if len(ranges) else 0.0
            ),
            "minimum_m": (
                float(good.min()) if good.size else None
            ),
            "median_m": (
                float(np.median(good)) if good.size else None
            ),
            "maximum_m": (
                float(good.max()) if good.size else None
            ),
            "angle_min": float(msg.angle_min),
            "angle_increment": float(msg.angle_increment),
            "ranges": clean_ranges
        })

    def on_camera(self, msg):
        self.update("camera", {
            "stamp": timestamp(msg),
            "frame": msg.header.frame_id,
            "width": msg.width,
            "height": msg.height,
            "encoding": msg.encoding,
            "data_bytes": len(msg.data)
        })

    def on_odometry(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z)
        )

        self.update("odometry", {
            "stamp": timestamp(msg),
            "frame": msg.header.frame_id,
            "child_frame": msg.child_frame_id,
            "position_m": vector3(p),
            "orientation": quaternion(q),
            "yaw_deg": math.degrees(yaw),
            "linear_velocity": vector3(
                msg.twist.twist.linear
            ),
            "angular_velocity": vector3(
                msg.twist.twist.angular
            )
        })

    def on_imu(self, name, msg):
        self.update(name, {
            "stamp": timestamp(msg),
            "frame": msg.header.frame_id,
            "orientation": quaternion(msg.orientation),
            "angular_velocity": vector3(
                msg.angular_velocity
            ),
            "linear_acceleration": vector3(
                msg.linear_acceleration
            )
        })

    def on_battery(self, msg):
        self.update("battery", {
            "raw_value": int(msg.data),
            "unit": "unverified"
        })

    def snapshot(self):
        with self.lock:
            sensors = {
                name: state.snapshot()
                for name, state in self.sensors.items()
            }

        return json_safe({
            "project": "ML-CARP",
            "version": "3.0-dev",
            "schema_version": 1,
            "mode": "observation_only",
            "motion_interface": False,
            "timestamp_unix": time.time(),
            "uptime_sec": round(
                time.monotonic() - self.started, 2
            ),
            "system": {
                "cpu_percent": psutil.cpu_percent(),
                "memory_percent": (
                    psutil.virtual_memory().percent
                )
            },
            "sensors": sensors
        })


def make_handler(adapter):

    class Handler(BaseHTTPRequestHandler):

        def do_GET(self):
            if self.path not in ("/", "/telemetry"):
                self.send_error(404)
                return

            payload = json.dumps(
                adapter.snapshot(),
                indent=2,
                allow_nan=False
            ).encode("utf-8")

            self.send_response(200)
            self.send_header(
                "Content-Type", "application/json"
            )
            self.send_header(
                "Content-Length", str(len(payload))
            )
            self.send_header(
                "Cache-Control", "no-store"
            )
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    rclpy.init()
    adapter = ObservationAdapter()
    server = None

    try:
        server = ThreadingHTTPServer(
            ("0.0.0.0", 8082),
            make_handler(adapter)
        )

        thread = threading.Thread(
            target=server.serve_forever,
            daemon=True
        )
        thread.start()

        print("ML-CARP telemetry server: port 8082", flush=True)
        print("Mode: observation only", flush=True)

        rclpy.spin(adapter)

    except KeyboardInterrupt:
        pass

    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

        adapter.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
