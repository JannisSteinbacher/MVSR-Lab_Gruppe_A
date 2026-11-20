"""Monocular distance estimation for persons detected by the YOLO node.

Two pinhole-camera methods (camera assumed level, no pitch):
  height: Z = fy * person_height / box_height_px     (whole person visible)
  ground: Z = fy * camera_height / (v_feet - cy)     (feet visible, head cut off)
The height method is preferred because it is less sensitive to pixel errors at range.

Subscribes /yolo/detections, /yolo/overlay, /yolo/camera_info.
Publishes /yolo/persons (PoseArray, feet position in the camera optical frame)
and /yolo/distance_overlay (bgr8).
ros2 run yolo_detector distance
"""
import math
import signal

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray
from message_filters import Subscriber, TimeSynchronizer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2DArray


class DistanceEstimator(Node):
    def __init__(self):
        super().__init__('person_distance')
        # Warehouse actor is 1.72 m tall (T-pose); slightly less while walking.
        self.person_h = self.declare_parameter('person_height', 1.70).value
        # base_footprint -> base_link 0.01 m + camera mount 0.20 m.
        self.cam_h = self.declare_parameter('camera_height', 0.21).value
        # Boxes closer than this to the image border count as cut off.
        self.margin = self.declare_parameter('border_margin', 3).value
        self.K = None
        self.bridge = CvBridge()
        self.create_subscription(CameraInfo, '/yolo/camera_info', self.on_info,
                                 qos_profile_sensor_data)
        self.pub_poses = self.create_publisher(PoseArray, '/yolo/persons', 10)
        self.pub_img = self.create_publisher(Image, '/yolo/distance_overlay', 10)
        # Detections and overlay carry the identical camera header -> exact sync.
        sync = TimeSynchronizer([Subscriber(self, Detection2DArray, '/yolo/detections'),
                                 Subscriber(self, Image, '/yolo/overlay')], 10)
        sync.registerCallback(self.on_detections)
        self.get_logger().info(
            f'person_height={self.person_h} m, camera_height={self.cam_h} m')

    def on_info(self, msg):
        self.K = msg.k
        self.size = (msg.width, msg.height)

    def estimate(self, det):
        """Return (Z depth, method) or (None, reason) for one detection."""
        fx, cx, fy, cy = self.K[0], self.K[2], self.K[4], self.K[5]
        b = det.bbox
        top = b.center.position.y - b.size_y / 2
        bottom = b.center.position.y + b.size_y / 2
        h_img = self.size[1]
        head_ok = top > self.margin
        feet_ok = bottom < h_img - self.margin
        if head_ok and feet_ok:
            return fy * self.person_h / b.size_y, 'height'
        if feet_ok and bottom - cy > 1.0:
            return fy * self.cam_h / (bottom - cy), 'ground'
        return None, 'cut off'

    def on_detections(self, dets, overlay):
        if self.K is None:
            self.get_logger().warn('Waiting for /yolo/camera_info', throttle_duration_sec=5)
            return
        fx, cx = self.K[0], self.K[2]
        img = self.bridge.imgmsg_to_cv2(overlay, 'bgr8')
        poses = PoseArray(header=dets.header)
        for det in dets.detections:
            if not det.results or det.results[0].hypothesis.class_id != 'person':
                continue
            z, method = self.estimate(det)
            b = det.bbox
            u = b.center.position.x
            x1, y2 = int(u - b.size_x / 2), int(b.center.position.y + b.size_y / 2)
            if z is None:
                label = 'dist: ? (cut off)'
            else:
                x = (u - cx) * z / fx
                p = Pose()
                p.position.x, p.position.y, p.position.z = x, self.cam_h, z  # optical: y down
                p.orientation.w = 1.0
                poses.poses.append(p)
                label = f'{math.hypot(x, z):.2f} m ({method})'
            y = min(y2 + 18, img.shape[0] - 5)
            cv2.putText(img, label, (max(x1, 0), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, label, (max(x1, 0), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1, cv2.LINE_AA)
        self.pub_poses.publish(poses)
        out = self.bridge.cv2_to_imgmsg(img, 'bgr8')
        out.header = overlay.header
        self.pub_img.publish(out)


def main():
    rclpy.init()
    try:
        rclpy.spin(DistanceEstimator())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C / launch shutdown (SIGINT can arrive twice)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # don't interrupt the cleanup
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
