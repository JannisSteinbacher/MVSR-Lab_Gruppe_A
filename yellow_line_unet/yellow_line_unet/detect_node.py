"""Live yellow-line segmentation with the trained U-Net.

Publishes /yellow_lines/mask (mono8), /yellow_lines/overlay (bgr8)
and relays /camera/camera_info to /yellow_lines/camera_info.
ros2 run yellow_line_unet detect
"""
import os

import cv2
import numpy as np
import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from yellow_line_unet.common import MODEL_PATH, build_model, to_tensor


class Detector(Node):
    def __init__(self):
        super().__init__('yellow_line_detector')
        topic = self.declare_parameter('image_topic', '/camera/image_raw').value
        # Prefer the (possibly retrained) model in the source folder, else the installed one.
        default = MODEL_PATH if os.path.exists(MODEL_PATH) else os.path.join(
            get_package_share_directory('yellow_line_unet'), 'models', 'yellow_lines_unet.pt')
        model_path = self.declare_parameter('model_path', default).value
        self.threshold = self.declare_parameter('threshold', 0.5).value
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = build_model(encoder_weights=None)
        self.model.load_state_dict(torch.load(model_path, map_location=self.dev))
        self.model.to(self.dev).eval()
        self.bridge = CvBridge()
        self.pub_mask = self.create_publisher(Image, '/yellow_lines/mask', 10)
        self.pub_overlay = self.create_publisher(Image, '/yellow_lines/overlay', 10)
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        # Relay camera intrinsics so RViz "Camera" displays work on the output topics
        # (mask/overlay keep the original resolution and frame).
        info_topic = self.declare_parameter('camera_info_topic', '/camera/camera_info').value
        self.pub_info = self.create_publisher(CameraInfo, '/yellow_lines/camera_info', 10)
        self.create_subscription(CameraInfo, info_topic, self.pub_info.publish,
                                 qos_profile_sensor_data)
        self.get_logger().info(f'Loaded {model_path} on {self.dev}, listening on {topic}')

    @torch.no_grad()
    def on_image(self, msg):
        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        x = torch.from_numpy(to_tensor(bgr))[None].to(self.dev)
        prob = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (bgr.shape[1], bgr.shape[0]))
        mask = (prob > self.threshold).astype(np.uint8) * 255

        overlay = bgr.copy()
        overlay[mask > 0] = (0.4 * overlay[mask > 0] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)

        m = self.bridge.cv2_to_imgmsg(mask, 'mono8')
        o = self.bridge.cv2_to_imgmsg(overlay, 'bgr8')
        m.header = o.header = msg.header
        self.pub_mask.publish(m)
        self.pub_overlay.publish(o)


def main():
    rclpy.init()
    node = Detector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
