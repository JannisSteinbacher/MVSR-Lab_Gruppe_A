"""Live YOLO26 pose detection with ByteTrack tracking on the camera stream.

Publishes /yolo/detections (vision_msgs/Detection2DArray, Detection2D.id = track ID),
/yolo/overlay (bgr8, boxes + skeletons + IDs) and relays /camera/camera_info to
/yolo/camera_info.
ros2 run yolo_detector detect
"""
import os
import signal

import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

MODEL_PATH = os.path.join(get_package_share_directory('yolo_detector'), 'models',
                          'yolo26s-pose.pt')


class Detector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        topic = self.declare_parameter('image_topic', '/camera/image_raw').value
        # Path to weights (.pt) or name of an official model (auto-downloaded).
        model_path = self.declare_parameter('model_path', MODEL_PATH).value
        # Detector threshold. ByteTrack needs the low-score boxes (0.1..0.25) for its second
        # matching stage; new tracks only start above new_track_thresh (0.25) in the
        # tracker config, so 0.1 does not add false tracks.
        self.conf = self.declare_parameter('conf', 0.1).value
        self.iou = self.declare_parameter('iou', 0.45).value
        self.imgsz = self.declare_parameter('imgsz', 640).value
        # Ultralytics tracker config: 'bytetrack.yaml', 'botsort.yaml' or a path.
        self.tracker = self.declare_parameter('tracker', 'bytetrack.yaml').value
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(model_path)
        self.names = self.model.names
        # Comma-separated class names to keep, e.g. 'person,car'; empty = all classes.
        wanted = [c.strip() for c in
                  self.declare_parameter('classes', 'person').value.split(',') if c.strip()]
        name_to_id = {n: i for i, n in self.names.items()}
        unknown = [c for c in wanted if c not in name_to_id]
        if unknown:
            raise ValueError(f'Unknown classes {unknown}, available: {list(name_to_id)}')
        self.classes = [name_to_id[c] for c in wanted] or None
        self.bridge = CvBridge()
        self.pub_det = self.create_publisher(Detection2DArray, '/yolo/detections', 10)
        self.pub_overlay = self.create_publisher(Image, '/yolo/overlay', 10)
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        # Relay camera intrinsics so RViz "Camera" displays work on the overlay topic.
        info_topic = self.declare_parameter('camera_info_topic', '/camera/camera_info').value
        self.pub_info = self.create_publisher(CameraInfo, '/yolo/camera_info', 10)
        self.create_subscription(CameraInfo, info_topic, self.pub_info.publish,
                                 qos_profile_sensor_data)
        self.get_logger().info(f'Loaded {model_path} on {self.dev}, tracker {self.tracker}, '
                               f'listening on {topic}')

    def on_image(self, msg):
        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        # persist=True keeps the tracker state between the single-frame calls.
        res = self.model.track(bgr, persist=True, tracker=self.tracker, conf=self.conf,
                               iou=self.iou, imgsz=self.imgsz, classes=self.classes,
                               device=self.dev, verbose=False)[0]
        # Without any track in this frame Ultralytics passes the raw boxes through
        # (no IDs, down to conf 0.1): drop them so only tracked persons are published.
        if res.boxes.id is None:
            res = res[:0]

        out = Detection2DArray(header=msg.header)
        boxes = res.boxes
        for (cx, cy, w, h), score, cls, tid in zip(boxes.xywh.tolist(), boxes.conf.tolist(),
                                                   boxes.cls.int().tolist(),
                                                   boxes.id.int().tolist() if len(boxes) else []):
            d = Detection2D(header=msg.header)
            d.id = str(tid)
            d.bbox.center.position.x, d.bbox.center.position.y = cx, cy
            d.bbox.size_x, d.bbox.size_y = w, h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.names[cls]
            hyp.hypothesis.score = score
            d.results.append(hyp)
            out.detections.append(d)
        self.pub_det.publish(out)

        o = self.bridge.cv2_to_imgmsg(res.plot(), 'bgr8')
        o.header = msg.header
        self.pub_overlay.publish(o)


def main():
    rclpy.init()
    try:
        rclpy.spin(Detector())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C / launch shutdown (SIGINT can arrive twice)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # don't interrupt the cleanup
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
