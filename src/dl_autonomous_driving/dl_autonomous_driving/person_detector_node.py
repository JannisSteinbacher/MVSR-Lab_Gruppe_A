"""
ROS 2 node: detect persons in the robot camera and estimate their distance.

Subscribes:
    image_topic        (sensor_msgs/Image)       RGB camera stream
    camera_info_topic  (sensor_msgs/CameraInfo)  intrinsics for distance

Publishes:
    ~/detections   (vision_msgs/Detection2DArray)
        One Detection2D per person. results[0].pose.pose.position holds the
        estimated foot point on the floor relative to the camera, in a level
        (pitch-compensated) optical frame: x right, y down (= camera height),
        z forward. It is NaN if no
        intrinsics have been received yet or the box bottom does not see the
        floor. If the box is cut off at the lower image border, z is an
        upper bound (the person is at most that far away).
    ~/debug_image  (sensor_msgs/Image)
        Camera image with boxes and distances; only rendered while somebody
        subscribes to it.
"""

import math
import os
import time
from typing import List, Optional

from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from dl_autonomous_driving.ground_projection import (GroundPlaneProjector,
                                                     GroundPoint)
from dl_autonomous_driving.visualization import draw_detections
from dl_autonomous_driving.yolo_person_detector import (PersonDetection,
                                                        YoloPersonDetector)
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import (Detection2D, Detection2DArray,
                             ObjectHypothesisWithPose)

PACKAGE_NAME = 'dl_autonomous_driving'
STATS_LOG_PERIOD_S = 5.0


def resolve_model_path(model: str) -> str:
    """Resolve a bare weights file name against the package's models dir."""
    if os.path.isabs(model):
        return model
    return os.path.join(get_package_share_directory(PACKAGE_NAME), 'models',
                        model)


class PersonDetectorNode(Node):
    """Runs YOLO on every camera frame and publishes person detections."""

    def __init__(self) -> None:
        """Declare parameters, load the model and set up ROS interfaces."""
        super().__init__('person_detector')
        self.declare_parameter('model', 'yolo11s.pt')
        self.declare_parameter('confidence_threshold', 0.4)
        self.declare_parameter('iou_threshold', 0.5)
        self.declare_parameter('image_size', 640)
        self.declare_parameter('device', '')
        self.declare_parameter('camera_height', 0.21)
        self.declare_parameter('camera_pitch', 0.0)
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')

        model_path = resolve_model_path(self._param('model'))
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f'YOLO weights not found: {model_path}. '
                'Run install.sh to download them.')
        self.get_logger().info(f'Loading YOLO model {model_path} ...')
        self._detector = YoloPersonDetector(
            model_path=model_path,
            confidence_threshold=self._param('confidence_threshold'),
            iou_threshold=self._param('iou_threshold'),
            image_size=self._param('image_size'),
            device=self._param('device'),
        )
        self._detector.warmup()
        self.get_logger().info('Model loaded and warmed up.')

        self._camera_height = self._param('camera_height')
        self._camera_pitch = self._param('camera_pitch')
        self._projector: Optional[GroundPlaneProjector] = None
        self._bridge = CvBridge()

        # Keep only the newest frame: if inference is slower than the camera,
        # stale frames are dropped instead of queueing up and adding latency.
        image_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                               history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, self._param('image_topic'),
                                 self._on_image, image_qos)
        self.create_subscription(CameraInfo, self._param('camera_info_topic'),
                                 self._on_camera_info, image_qos)
        self._detections_pub = self.create_publisher(
            Detection2DArray, '~/detections', 10)
        self._debug_pub = self.create_publisher(Image, '~/debug_image', 1)

        self._stats_frames = 0
        self._stats_inference_ms = 0.0
        self._stats_since = time.monotonic()

    def _param(self, name: str):
        return self.get_parameter(name).value

    def _on_camera_info(self, msg: CameraInfo) -> None:
        # The intrinsics are constant, so the first message is sufficient.
        if self._projector is not None:
            return
        fx, fy, cx, cy = msg.k[0], msg.k[4], msg.k[2], msg.k[5]
        self._projector = GroundPlaneProjector(
            fx=fx, fy=fy, cx=cx, cy=cy,
            camera_height=self._camera_height, image_height=msg.height,
            camera_pitch=self._camera_pitch)
        self.get_logger().info(
            f'Camera intrinsics received (fx={fx:.1f}, fy={fy:.1f}, '
            f'cx={cx:.1f}, cy={cy:.1f}); minimum visible floor distance '
            f'{self._projector.min_visible_distance:.2f} m.')

    def _on_image(self, msg: Image) -> None:
        image = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        start = time.perf_counter()
        detections = self._detector.detect(image)
        inference_ms = (time.perf_counter() - start) * 1000.0

        ground_points = [self._project(d) for d in detections]
        cut_off = [self._projector is not None
                   and self._projector.is_cut_off_at_bottom(d.y_max)
                   for d in detections]

        self._detections_pub.publish(
            self._to_message(msg, detections, ground_points))

        if self._debug_pub.get_subscription_count() > 0:
            horizon = (self._projector.horizon_row
                       if self._projector is not None else None)
            debug = draw_detections(image, detections, ground_points, cut_off,
                                    horizon, inference_ms)
            debug_msg = self._bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            debug_msg.header = msg.header
            self._debug_pub.publish(debug_msg)

        self._update_stats(inference_ms)

    def _project(self, detection: PersonDetection) -> Optional[GroundPoint]:
        if self._projector is None:
            return None
        return self._projector.project(*detection.foot_point)

    def _to_message(self, image_msg: Image,
                    detections: List[PersonDetection],
                    ground_points: List[Optional[GroundPoint]]
                    ) -> Detection2DArray:
        array = Detection2DArray()
        array.header = image_msg.header
        for detection, point in zip(detections, ground_points):
            item = Detection2D()
            item.header = image_msg.header
            item.bbox.center.position.x, item.bbox.center.position.y = (
                detection.center)
            item.bbox.size_x = detection.width
            item.bbox.size_y = detection.height

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = 'person'
            hypothesis.hypothesis.score = detection.score
            position = hypothesis.pose.pose.position
            if point is None:
                position.x = position.y = position.z = math.nan
            else:
                position.x = point.x_right
                position.y = self._camera_height
                position.z = point.z_forward
            item.results.append(hypothesis)
            array.detections.append(item)
        return array

    def _update_stats(self, inference_ms: float) -> None:
        """Log throughput and mean inference time periodically."""
        self._stats_frames += 1
        self._stats_inference_ms += inference_ms
        elapsed = time.monotonic() - self._stats_since
        if elapsed < STATS_LOG_PERIOD_S:
            return
        self.get_logger().info(
            f'{self._stats_frames / elapsed:.1f} frames/s, mean inference '
            f'{self._stats_inference_ms / self._stats_frames:.1f} ms')
        self._stats_frames = 0
        self._stats_inference_ms = 0.0
        self._stats_since = time.monotonic()


def main(args=None) -> None:
    """Run the person detector node until shutdown."""
    rclpy.init(args=args)
    node = PersonDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
