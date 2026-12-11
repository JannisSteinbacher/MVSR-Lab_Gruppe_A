"""
ROS 2 node: report whether a person is at the stairs (camera image only).

Runs the stairs detector (YOLO11s fine-tuned on the warehouse stairs) on the
camera image and combines it with the person boxes of person_detector and
the yellow line mask of yellow_line_unet; the image logic is in
person_at_stairs.py. Person detection and line segmentation are not run a
second time.

Subscribes:
    image_topic        (sensor_msgs/Image)              [/camera/image_raw]
    camera_info_topic  (sensor_msgs/CameraInfo)    [/camera/camera_info]
    mask_topic         (sensor_msgs/Image, mono8)       [/yellow_lines/mask]
    detections_topic   (vision_msgs/Detection2DArray)
                                            [/person_detector/detections]

Publishes:
    ~/at_stairs       (std_msgs/Bool)  per detection message: true while the
                                       person is at the stairs
    ~/stairs_visible  (std_msgs/Bool)  per camera image: stairs detected in
                                       the last ``confirm`` images in a row
                                       and at most ``max_distance`` away
    ~/debug_image     (sensor_msgs/Image)  zones and state; only rendered
                                       while somebody subscribes to it
"""

import dataclasses
import math
import os
from typing import Optional

from cv_bridge import CvBridge
from dl_autonomous_driving.ground_projection import GroundPlaneProjector
from dl_autonomous_driving.person_at_stairs import (PersonAtStairs,
                                                    StairsWatchConfig)
from dl_autonomous_driving.person_detector_node import resolve_model_path
from dl_autonomous_driving.visualization import draw_stairs_watch
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from ultralytics import YOLO
from vision_msgs.msg import Detection2DArray


def stamp_to_seconds(stamp) -> float:
    """Convert a builtin_interfaces/Time message to seconds."""
    return Time.from_msg(stamp).nanoseconds * 1e-9


class PersonAtStairsNode(Node):
    """Stairs detector + image logic, publishes the at-stairs state."""

    def __init__(self) -> None:
        """Declare parameters, load the stairs model, set up ROS interfaces."""
        super().__init__('person_at_stairs')
        self.declare_parameter('model', 'yolo11s_stiegen.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('image_size', 640)
        self.declare_parameter('device', '')
        self.declare_parameter('max_age', 1.0)
        self.declare_parameter('max_distance', 4.0)
        self.declare_parameter('camera_height', 0.21)
        self.declare_parameter('camera_pitch', 0.0)
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('mask_topic', '/yellow_lines/mask')
        self.declare_parameter('detections_topic',
                               '/person_detector/detections')
        param = lambda name: self.get_parameter(name).value  # noqa: E731

        values = {}
        for field in dataclasses.fields(StairsWatchConfig):
            self.declare_parameter(field.name, field.default)
            values[field.name] = self.get_parameter(field.name).value
        self._logic = PersonAtStairs(StairsWatchConfig(**values))

        model_path = resolve_model_path(param('model'))
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f'Stairs model not found: {model_path}. It is trained with '
                'tools/stiegen_dataset.py and not downloaded by install.sh; '
                'copy it to dl_autonomous_driving/models/ and rebuild.')
        self.get_logger().info(f'Loading stairs model {model_path} ...')
        self._model = YOLO(model_path)
        self._conf = param('confidence_threshold')
        self._image_size = param('image_size')
        self._device = param('device') or None
        self._max_age = param('max_age')
        self._max_distance = param('max_distance')
        self._camera_height = param('camera_height')
        self._camera_pitch = param('camera_pitch')
        self._projector: Optional[GroundPlaneProjector] = None
        self._stairs_distance = math.inf
        self._detect_stairs(np.zeros((480, 640, 3), np.uint8))   # warm-up
        self.get_logger().info('Stairs model loaded.')

        self._bridge = CvBridge()
        self._image: Optional[np.ndarray] = None
        self._mask: Optional[np.ndarray] = None
        self._mask_stamp = 0.0
        self._stairs_box = None
        self._stairs_stamp = 0.0

        latest_only = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                 history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, param('image_topic'), self._on_image,
                                 latest_only)
        self.create_subscription(Image, param('mask_topic'), self._on_mask,
                                 latest_only)
        self.create_subscription(CameraInfo, param('camera_info_topic'),
                                 self._on_camera_info, latest_only)
        self.create_subscription(Detection2DArray, param('detections_topic'),
                                 self._on_detections, 10)
        self._at_stairs_pub = self.create_publisher(Bool, '~/at_stairs', 10)
        self._visible_pub = self.create_publisher(Bool, '~/stairs_visible',
                                                  10)
        self._debug_pub = self.create_publisher(Image, '~/debug_image', 1)

    def _detect_stairs(self, bgr: np.ndarray):
        """Most confident stairs box (x0, y0, x1, y1) or None."""
        result = self._model.predict(bgr, conf=self._conf,
                                     imgsz=self._image_size,
                                     device=self._device, verbose=False)[0]
        if len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        return tuple(float(v) for v in result.boxes.xyxy[best].tolist())

    def _on_camera_info(self, msg: CameraInfo) -> None:
        # The intrinsics are constant, so the first message is sufficient.
        if self._projector is not None:
            return
        self._projector = GroundPlaneProjector(
            fx=msg.k[0], fy=msg.k[4], cx=msg.k[2], cy=msg.k[5],
            camera_height=self._camera_height, image_height=msg.height,
            camera_pitch=self._camera_pitch)

    def _distance(self, box) -> float:
        """
        Floor distance (m) from the camera to the bottom centre of the box.

        The bottom edge of the stairs box is where the stairs stand on the
        floor. Box cut off at the image bottom: the stairs are at most at the
        closest visible floor distance. inf if unknown or above the horizon.
        """
        if box is None or self._projector is None:
            return math.inf
        u, v = (box[0] + box[2]) / 2.0, box[3]
        if self._projector.is_cut_off_at_bottom(v):
            return self._projector.min_visible_distance
        point = self._projector.project(u, v)
        if point is None:
            return math.inf
        return math.hypot(point.x_right, point.z_forward)

    def _on_image(self, msg: Image) -> None:
        self._image = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self._stairs_box = self._detect_stairs(self._image)
        self._stairs_stamp = stamp_to_seconds(msg.header.stamp)
        event = self._logic.observe_stairs(self._stairs_box,
                                           self._image.shape[1])
        if event:
            self.get_logger().info(event)
        self._stairs_distance = self._distance(self._stairs_box)
        near = self._stairs_distance <= self._max_distance
        self._visible_pub.publish(
            Bool(data=self._logic.stairs_visible and near))

    def _on_mask(self, msg: Image) -> None:
        self._mask = self._bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        self._mask_stamp = stamp_to_seconds(msg.header.stamp)

    def _on_detections(self, msg: Detection2DArray) -> None:
        stamp = stamp_to_seconds(msg.header.stamp)
        if self._mask is None or abs(stamp - self._mask_stamp) > self._max_age:
            self.get_logger().warn('No current yellow line mask, is '
                                   'yellow_line_unet/detect running?',
                                   throttle_duration_sec=5.0)
            return
        stairs_box = (self._stairs_box
                      if abs(stamp - self._stairs_stamp) <= self._max_age
                      else None)
        boxes = []
        for detection in msg.detections:
            if (detection.results and detection.results[0].hypothesis.class_id
                    != 'person'):
                continue
            cx = detection.bbox.center.position.x
            cy = detection.bbox.center.position.y
            hw, hh = detection.bbox.size_x / 2.0, detection.bbox.size_y / 2.0
            boxes.append((cx - hw, cy - hh, cx + hw, cy + hh))

        persons, event = self._logic.observe_persons(stamp, self._mask, boxes,
                                                     stairs_box)
        if event:
            self.get_logger().info(event)
        self._at_stairs_pub.publish(Bool(data=self._logic.at_stairs))

        if (self._debug_pub.get_subscription_count() > 0
                and self._image is not None):
            debug = draw_stairs_watch(self._image, self._mask, stairs_box,
                                      persons, self._logic.at_stairs,
                                      self._logic.stairs_side,
                                      self._stairs_distance)
            out = self._bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            out.header = msg.header
            self._debug_pub.publish(out)


def main(args=None) -> None:
    """Run the person-at-stairs node until shutdown."""
    rclpy.init(args=args)
    node = PersonAtStairsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
