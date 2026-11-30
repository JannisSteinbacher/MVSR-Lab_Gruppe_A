"""Edge + Hough line detection on the U-Net mask.

Subscribes /yellow_lines/mask (mono8) and /yellow_lines/overlay (bgr8),
publishes /yellow_lines/hough (bgr8, detected lines drawn) and
/yellow_lines/segments (Float32MultiArray, [x1, y1, x2, y2] per line).
ros2 run yellow_line_unet kantenerkennung
"""
# Ablauf pro Maske: glätten -> Canny-Kanten -> probabilistische Hough-Transformation ->
# Liniensegmente ins Overlay zeichnen und als Zahlenliste publizieren.

import math  # Winkel der Linien berechnen

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, MultiArrayDimension


class Kantenerkennung(Node):
    def __init__(self):
        super().__init__('yellow_line_hough')
        p = self.declare_parameter
        # Eingänge (Ausgaben von detect_node).
        mask_topic = p('mask_topic', '/yellow_lines/mask').value
        overlay_topic = p('overlay_topic', '/yellow_lines/overlay').value
        # Canny: Gradienten unter low -> keine Kante, über high -> sichere Kante.
        # Die Maske ist binär (0/255), daher sind die Werte unkritisch.
        self.canny_low = p('canny_low', 50).value
        self.canny_high = p('canny_high', 150).value
        # Hough-Parameter:
        #   rho/theta  -> Auflösung des Akkumulators (1 Pixel, 1 Grad)
        #   threshold  -> Mindestanzahl "Stimmen", damit eine Linie zählt
        #   min_line_length -> kürzere Segmente werden verworfen
        #   max_line_gap    -> Lücken bis zu so vielen Pixeln werden überbrückt
        self.rho = p('rho', 1.0).value
        self.theta_deg = p('theta_deg', 1.0).value
        self.hough_threshold = p('hough_threshold', 40).value
        self.min_line_length = p('min_line_length', 40).value
        self.max_line_gap = p('max_line_gap', 20).value
        # True: Canny auf der Maske (zwei Kanten pro Linie, links/rechts).
        # False: Hough direkt auf die Maske (eine Mittellinie wird eher "dick" erkannt).
        self.use_canny = p('use_canny', True).value

        self.bridge = CvBridge()
        self.last_overlay = None  # zuletzt empfangenes Overlay als Zeichenhintergrund
        self.pub_img = self.create_publisher(Image, '/yellow_lines/hough', 10)
        self.pub_seg = self.create_publisher(Float32MultiArray, '/yellow_lines/segments', 10)
        # detect_node publiziert mit Standard-QoS (reliable, depth 10) -> hier ebenso.
        self.create_subscription(Image, overlay_topic, self.on_overlay, 10)
        self.create_subscription(Image, mask_topic, self.on_mask, 10)
        self.get_logger().info(f'Hough lines on {mask_topic} -> /yellow_lines/hough, /yellow_lines/segments')

    def on_overlay(self, msg):
        # Nur merken; gezeichnet wird, sobald die passende Maske kommt.
        self.last_overlay = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    @staticmethod
    def keep_center_pair(segs, width):
        """Nur die beiden Linien behalten, die der Bildmitte am nächsten sind:
        die nächste links und die nächste rechts der Mitte."""
        if len(segs) == 0:
            return segs
        cx = width / 2.0
        # Horizontale Lage jedes Segments = x-Koordinate seines Mittelpunkts.
        mid_x = (segs[:, 0] + segs[:, 2]) / 2.0
        keep = []
        left = np.where(mid_x < cx)[0]
        right = np.where(mid_x >= cx)[0]
        if len(left):   # links: größtes x = am nächsten an der Mitte
            keep.append(left[np.argmax(mid_x[left])])
        if len(right):  # rechts: kleinstes x = am nächsten an der Mitte
            keep.append(right[np.argmin(mid_x[right])])
        return segs[keep]

    def on_mask(self, msg):
        mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        # Leichtes Weichzeichnen glättet ausgefranste Maskenränder -> sauberere Kanten.
        blur = cv2.GaussianBlur(mask, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high) if self.use_canny else blur

        # Probabilistische Hough-Transformation: liefert Segmente (x1, y1, x2, y2)
        # statt unendlicher Geraden. Ergebnis: None oder Array der Form (N, 1, 4).
        lines = cv2.HoughLinesP(edges, self.rho, math.radians(self.theta_deg),
                                self.hough_threshold, minLineLength=self.min_line_length,
                                maxLineGap=self.max_line_gap)
        segs = lines.reshape(-1, 4) if lines is not None else np.empty((0, 4), np.int32)
        segs = self.keep_center_pair(segs, mask.shape[1])

        # Hintergrund: Overlay, falls Größe passt, sonst die Kanten in Graustufen.
        bg = self.last_overlay
        if bg is None or bg.shape[:2] != mask.shape[:2]:
            bg = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        out = bg.copy()
        for x1, y1, x2, y2 in segs:
            # Farbe nach Winkel: eher waagrecht -> blau, eher senkrecht -> grün.
            ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180
            color = (255, 0, 0) if ang < 30 or ang > 150 else (0, 255, 0)
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2, cv2.LINE_AA)
        cv2.putText(out, f'{len(segs)} lines', (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2, cv2.LINE_AA)

        img = self.bridge.cv2_to_imgmsg(out, 'bgr8')
        img.header = msg.header  # gleicher Zeitstempel/Frame wie die Maske
        self.pub_img.publish(img)

        # Segmente als flache Liste [x1, y1, x2, y2, x1, y1, ...] mit Layout N x 4.
        arr = Float32MultiArray()
        arr.layout.dim = [MultiArrayDimension(label='lines', size=len(segs), stride=len(segs) * 4),
                          MultiArrayDimension(label='xyxy', size=4, stride=4)]
        arr.data = segs.astype(np.float32).ravel().tolist()
        self.pub_seg.publish(arr)


def main():
    rclpy.init()
    node = Kantenerkennung()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
