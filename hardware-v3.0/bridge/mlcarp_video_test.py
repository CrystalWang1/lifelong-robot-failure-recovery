import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import rclpy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data

latest_jpeg = None
lock = threading.Lock()
bridge = CvBridge()

def camera_callback(msg):
    global latest_jpeg

    frame = bridge.imgmsg_to_cv2(
        msg, desired_encoding='bgr8'
    )

    ok, encoded = cv2.imencode(
        '.jpg', frame,
        [cv2.IMWRITE_JPEG_QUALITY, 80]
    )

    if ok:
        with lock:
            latest_jpeg = encoded.tobytes()

class VideoHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(b'''
                <html>
                <head><title>ML-CARP Camera</title></head>
                <body style="background:#202020;color:white;text-align:center">
                <h2>ML-CARP V3.0 - MentorPi Live Camera</h2>
                <img src="/stream" width="640" height="480">
                </body>
                </html>
            ''')
            return

        if self.path != '/stream':
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header(
            'Content-Type',
            'multipart/x-mixed-replace; boundary=frame'
        )
        self.end_headers()

        try:
            while rclpy.ok():
                with lock:
                    jpeg = latest_jpeg

                if jpeg is not None:
                    self.wfile.write(b'--frame\r\n')
                    self.wfile.write(
                        b'Content-Type: image/jpeg\r\n'
                    )
                    self.wfile.write(
                        f'Content-Length: {len(jpeg)}\r\n\r\n'.encode()
                    )
                    self.wfile.write(jpeg)
                    self.wfile.write(b'\r\n')
                    self.wfile.flush()

                time.sleep(0.1)

        except (BrokenPipeError, ConnectionResetError):
            pass

rclpy.init()
node = rclpy.create_node('mlcarp_video_bridge')

subscription = node.create_subscription(
    Image,
    '/ascamera/camera_publisher/rgb0/image',
    camera_callback,
    qos_profile_sensor_data
)

server = ThreadingHTTPServer(
    ('0.0.0.0', 8081), VideoHandler
)

threading.Thread(
    target=server.serve_forever,
    daemon=True
).start()

print("ML-CARP video server started on port 8081", flush=True)
print("Waiting for camera frames...", flush=True)

try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    server.shutdown()
    server.server_close()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
