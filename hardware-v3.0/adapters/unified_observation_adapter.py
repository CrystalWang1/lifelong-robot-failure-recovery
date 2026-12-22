import json
import math
import time
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import cv2
import numpy as np
import psutil
import rclpy

from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Image, Imu
from nav_msgs.msg import Odometry
from std_msgs.msg import UInt16, Bool


VERSION = "3.0-dev-unified"
HTTP_PORT = 8082
JPEG_MAX_FPS = 10
JPEG_QUALITY = 75
CAMERA_STALE_SEC = 1.0


def vector3(v):
    return [float(v.x), float(v.y), float(v.z)]


def quaternion(q):
    return [float(q.x), float(q.y),
            float(q.z), float(q.w)]


def yaw_deg(q):
    return math.degrees(math.atan2(
        2.0 * (q.w*q.z + q.x*q.y),
        1.0 - 2.0 * (q.y*q.y + q.z*q.z)
    ))


def stamp(msg):
    return {
        "sec": msg.header.stamp.sec,
        "nanosec": msg.header.stamp.nanosec
    }


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class SensorState:
    def __init__(self, stale_after):
        self.stale_after = stale_after
        self.arrivals = deque(maxlen=400)
        self.last_received = None
        self.count = 0
        self.data = {}

    def update(self, data, now=None):
        now = time.monotonic() if now is None else now
        self.arrivals.append(now)
        self.last_received = now
        self.count += 1
        self.data = data

    def snapshot(self, now):
        recent = [t for t in self.arrivals if now-t <= 5.0]
        rate = 0.0

        if len(recent) > 1 and recent[-1] > recent[0]:
            rate = (len(recent)-1)/(recent[-1]-recent[0])

        age = None
        status = "waiting"

        if self.last_received is not None:
            age = now-self.last_received
            status = (
                "receiving" if age <= self.stale_after
                else "stale"
            )

        return {
            "status": status,
            "rate_hz": round(rate, 3),
            "age_sec": round(age, 3) if age is not None else None,
            "message_count": self.count,
            "stale_after_sec": self.stale_after,
            "data": self.data
        }


class UnifiedObservationAdapter(Node):

    def __init__(self):
        super().__init__("mlcarp_unified_observation_adapter")

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.started = time.monotonic()
        self.bridge = CvBridge()

        self.sensors = {
            "lidar": SensorState(0.5),
            "camera": SensorState(1.0),
            "odometry": SensorState(0.5),
            "odometry_raw": SensorState(0.5),
            "imu_raw": SensorState(0.5),
            "imu_corrected": SensorState(0.5),
            "imu_filtered": SensorState(0.5),
            "imu_steady_state": SensorState(1.0),
            "battery": SensorState(10.0)
        }

        self.latest_image = None
        self.image_sequence = 0
        self.image_received = None

        self.latest_jpeg = None
        self.jpeg_sequence = 0
        self.jpeg_source_time = None
        self.jpeg_encoded_time = None
        self.jpeg_count = 0
        self.jpeg_errors = 0
        self.jpeg_arrivals = deque(maxlen=100)
        self.jpeg_last_error = None

        self.system = {
            "cpu_percent": None,
            "memory_percent": None
        }

        self.subs = []

        def subscribe(msg_type, topic, callback):
            self.subs.append(self.create_subscription(
                msg_type, topic, callback,
                qos_profile_sensor_data
            ))

        subscribe(LaserScan, "/scan_raw", self.on_lidar)

        subscribe(
            Image,
            "/ascamera/camera_publisher/rgb0/image",
            self.on_camera
        )

        subscribe(
            Odometry, "/odom",
            lambda m: self.on_odom(m, "odometry")
        )

        subscribe(
            Odometry, "/odom_raw",
            lambda m: self.on_odom(m, "odometry_raw")
        )

        subscribe(
            Imu, "/ros_robot_controller/imu_raw",
            lambda m: self.on_imu(m, "imu_raw")
        )

        subscribe(
            Imu, "/imu_corrected",
            lambda m: self.on_imu(m, "imu_corrected")
        )

        subscribe(
            Imu, "/imu",
            lambda m: self.on_imu(m, "imu_filtered")
        )

        subscribe(
            Bool, "/imu/steady_state",
            self.on_steady_state
        )

        subscribe(
            UInt16, "/ros_robot_controller/battery",
            self.on_battery
        )

        self.workers = [
            threading.Thread(
                target=self.jpeg_worker, daemon=True
            ),
            threading.Thread(
                target=self.system_worker, daemon=True
            )
        ]

        for worker in self.workers:
            worker.start()

        self.get_logger().info(
            "Unified observation adapter started"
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

        values = ranges[valid]
        count = int(valid.sum())

        self.update("lidar", {
            "stamp": stamp(msg),
            "frame_id": msg.header.frame_id,
            "positions": len(ranges),
            "valid_count": count,
            "valid_percent": (
                round(100.0*count/len(ranges), 2)
                if len(ranges) else 0.0
            ),
            "minimum_m": float(values.min()) if count else None,
            "median_m": float(np.median(values)) if count else None,
            "maximum_m": float(values.max()) if count else None,
            "angle_min": float(msg.angle_min),
            "angle_increment": float(msg.angle_increment),
            "range_min": float(msg.range_min),
            "range_max": float(msg.range_max),
            "ranges": [
                float(v) if ok else None
                for v, ok in zip(ranges, valid)
            ]
        })

    def on_camera(self, msg):
        now = time.monotonic()

        with self.lock:
            self.image_sequence += 1
            self.latest_image = msg
            self.image_received = now

            self.sensors["camera"].update({
                "stamp": stamp(msg),
                "frame_id": msg.header.frame_id,
                "width": msg.width,
                "height": msg.height,
                "encoding": msg.encoding,
                "data_bytes": len(msg.data),
                "sequence": self.image_sequence
            }, now)

    def on_odom(self, msg, name):
        p = msg.pose.pose
        t = msg.twist.twist

        self.update(name, {
            "stamp": stamp(msg),
            "frame_id": msg.header.frame_id,
            "child_frame_id": msg.child_frame_id,
            "position_m": vector3(p.position),
            "orientation": quaternion(p.orientation),
            "yaw_deg": yaw_deg(p.orientation),
            "linear_velocity": vector3(t.linear),
            "angular_velocity": vector3(t.angular),
            "pose_covariance": list(msg.pose.covariance),
            "twist_covariance": list(msg.twist.covariance)
        })

    def on_imu(self, msg, name):
        self.update(name, {
            "stamp": stamp(msg),
            "frame_id": msg.header.frame_id,
            "orientation": quaternion(msg.orientation),
            "angular_velocity": vector3(msg.angular_velocity),
            "linear_acceleration": vector3(msg.linear_acceleration),
            "acceleration_magnitude": math.sqrt(
                msg.linear_acceleration.x**2
                + msg.linear_acceleration.y**2
                + msg.linear_acceleration.z**2
            ),
            "orientation_covariance": list(
                msg.orientation_covariance
            )
        })

    def on_steady_state(self, msg):
        self.update("imu_steady_state", {
            "steady": bool(msg.data)
        })

    def on_battery(self, msg):
        self.update("battery", {
            "raw_value": int(msg.data),
            "unit": "unverified"
        })

    def jpeg_worker(self):
        last_attempt = 0
        period = 1.0/JPEG_MAX_FPS

        while not self.stop_event.is_set():
            started = time.monotonic()

            with self.lock:
                msg = self.latest_image
                seq = self.image_sequence
                received = self.image_received

            if (
                msg is not None
                and seq != last_attempt
                and received is not None
                and started-received <= CAMERA_STALE_SEC
            ):
                last_attempt = seq

                try:
                    frame = self.bridge.imgmsg_to_cv2(
                        msg, desired_encoding="bgr8"
                    )

                    ok, encoded = cv2.imencode(
                        ".jpg", frame,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                    )

                    if not ok:
                        raise RuntimeError("JPEG encoding failed")

                    jpeg = encoded.tobytes()
                    now = time.monotonic()

                    with self.lock:
                        self.latest_jpeg = jpeg
                        self.jpeg_sequence = seq
                        self.jpeg_source_time = received
                        self.jpeg_encoded_time = now
                        self.jpeg_count += 1
                        self.jpeg_arrivals.append(now)
                        self.jpeg_last_error = None

                except Exception as exc:
                    with self.lock:
                        self.jpeg_errors += 1
                        self.jpeg_last_error = str(exc)

            delay = max(
                0.0, period-(time.monotonic()-started)
            )
            self.stop_event.wait(delay)

    def system_worker(self):
        psutil.cpu_percent(interval=None)

        while not self.stop_event.wait(1.0):
            cpu = psutil.cpu_percent(interval=None)
            memory = psutil.virtual_memory().percent

            with self.lock:
                self.system = {
                    "cpu_percent": cpu,
                    "memory_percent": memory
                }

    def jpeg_status_locked(self, now):
        age = (
            now-self.jpeg_source_time
            if self.jpeg_source_time is not None
            else None
        )

        recent = [
            t for t in self.jpeg_arrivals
            if now-t <= 5.0
        ]

        rate = 0.0
        if len(recent) > 1 and recent[-1] > recent[0]:
            rate = (len(recent)-1)/(recent[-1]-recent[0])

        status = "waiting"

        if age is not None:
            status = (
                "receiving" if age <= CAMERA_STALE_SEC
                else "stale"
            )

        return {
            "status": status,
            "rate_hz": round(rate, 3),
            "age_sec": round(age, 3) if age is not None else None,
            "sequence": self.jpeg_sequence,
            "encoded_count": self.jpeg_count,
            "error_count": self.jpeg_errors,
            "last_error": self.jpeg_last_error,
            "size_bytes": len(self.latest_jpeg or b""),
            "max_fps": JPEG_MAX_FPS,
            "quality": JPEG_QUALITY
        }

    def get_jpeg(self):
        with self.lock:
            status = self.jpeg_status_locked(time.monotonic())

            if status["status"] != "receiving":
                return None, status

            return self.latest_jpeg, status

    def snapshot(self):
        with self.lock:
            now = time.monotonic()

            data = {
                "project": "ML-CARP",
                "version": VERSION,
                "schema_version": 2,
                "mode": "observation_only",
                "motion_interface": False,
                "timestamp_unix": time.time(),
                "uptime_sec": round(now-self.started, 2),
                "system": dict(self.system),
                "sensors": {
                    name: sensor.snapshot(now)
                    for name, sensor in self.sensors.items()
                },
                "camera_jpeg": self.jpeg_status_locked(now),
                "localization": {
                    "navigation_validated": False,
                    "heading_reliability": "unvalidated",
                    "known_heading_drift": True,
                    "rf2o_expected_active": False
                }
            }

        return json_safe(data)

    def stop_workers(self):
        self.stop_event.set()

        for worker in self.workers:
            worker.join(timeout=2.0)


def make_handler(adapter):

    class Handler(BaseHTTPRequestHandler):

        def respond(self, status, content_type, body, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")

            for key, value in (headers or {}).items():
                self.send_header(key, str(value))

            self.end_headers()

            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlsplit(self.path).path

            if path in ("/", "/telemetry"):
                body = json.dumps(
                    adapter.snapshot(),
                    allow_nan=False
                ).encode("utf-8")

                self.respond(200, "application/json", body)

            elif path == "/camera.jpg":
                jpeg, status = adapter.get_jpeg()

                if jpeg is None:
                    self.respond(
                        503,
                        "application/json",
                        json.dumps(status).encode("utf-8")
                    )
                else:
                    self.respond(
                        200, "image/jpeg", jpeg,
                        {
                            "X-Frame-Sequence": status["sequence"],
                            "X-Frame-Age-Sec": status["age_sec"]
                        }
                    )

            else:
                self.respond(
                    404, "text/plain", b"Not found"
                )

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    rclpy.init()
    adapter = UnifiedObservationAdapter()
    server = None
    server_thread = None

    try:
        server = ThreadingHTTPServer(
            ("0.0.0.0", HTTP_PORT),
            make_handler(adapter)
        )

        server.daemon_threads = True

        server_thread = threading.Thread(
            target=server.serve_forever,
            daemon=True
        )
        server_thread.start()

        print("ML-CARP unified adapter", flush=True)
        print("Telemetry: port 8082/telemetry", flush=True)
        print("Camera: port 8082/camera.jpg", flush=True)
        print("Mode: observation only", flush=True)

        rclpy.spin(adapter)

    except KeyboardInterrupt:
        pass

    finally:
        if server is not None:
            if server_thread is not None:
                server.shutdown()
            server.server_close()

        adapter.stop_workers()
        adapter.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
