"""Record camera frames plus automatic HSV masks as U-Net training data.

ros2 run yellow_line_unet collect --ros-args -p interval:=0.5
"""
import os
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from yellow_line_unet.common import IMAGE_DIR, MASK_DIR, hsv_yellow_mask


class Collector(Node):
    def __init__(self):
        super().__init__('yellow_line_collector')
        self.interval = self.declare_parameter('interval', 0.5).value
        self.min_yellow = self.declare_parameter('min_yellow_pixels', 0).value
        self.topic = self.declare_parameter('image_topic', '/camera/image_raw').value
        os.makedirs(IMAGE_DIR, exist_ok=True)
        os.makedirs(MASK_DIR, exist_ok=True)
        self.bridge = CvBridge()
        self.last = 0.0
        self.count = len(os.listdir(IMAGE_DIR))
        self.create_subscription(Image, self.topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'Saving every {self.interval}s from {self.topic} to {IMAGE_DIR}')

    def on_image(self, msg):
        now = time.monotonic()
        if now - self.last < self.interval:
            return
        self.last = now
        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        mask = hsv_yellow_mask(bgr)
        if cv2.countNonZero(mask) < self.min_yellow:
            return
        name = f'{int(time.time() * 1000)}.png'
        cv2.imwrite(os.path.join(IMAGE_DIR, name), bgr)
        cv2.imwrite(os.path.join(MASK_DIR, name), mask)
        self.count += 1
        if self.count % 20 == 0:
            self.get_logger().info(f'{self.count} images saved')


def main():
    rclpy.init()
    node = Collector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f'Done, {node.count} images in {IMAGE_DIR}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
