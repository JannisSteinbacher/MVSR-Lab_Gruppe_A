"""Live yellow-line segmentation with the trained U-Net.

Publishes /yellow_lines/mask (mono8), /yellow_lines/overlay (bgr8)
and relays /camera/camera_info to /yellow_lines/camera_info.
ros2 run yellow_line_unet detect
"""
# Ablauf pro Kamerabild: vorverarbeiten -> U-Net -> Wahrscheinlichkeitskarte ->
# auf Originalgröße skalieren -> Schwellwert -> Maske + eingefärbtes Overlay publizieren.

import os  # prüfen, ob die Modelldatei existiert

import cv2
import numpy as np
import rclpy
import torch
from ament_index_python.packages import get_package_share_directory  # install/share-Pfad des Pakets
from cv_bridge import CvBridge                 # ROS-Image <-> NumPy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data  # "best effort"-QoS wie beim Kamera-Publisher
from sensor_msgs.msg import CameraInfo, Image

from yellow_line_unet.common import MODEL_PATH, build_model, to_tensor


class Detector(Node):
    def __init__(self):
        super().__init__('yellow_line_detector')
        # Eingangstopic der Kamera (als ROS-Parameter änderbar).
        topic = self.declare_parameter('image_topic', '/camera/image_raw').value
        # Prefer the (possibly retrained) model in the source folder, else the installed one.
        # Quellordner = frisch mit train erzeugt; share/ = beim colcon build mitinstalliert.
        default = MODEL_PATH if os.path.exists(MODEL_PATH) else os.path.join(
            get_package_share_directory('yellow_line_unet'), 'models', 'yellow_lines_unet.pt')
        model_path = self.declare_parameter('model_path', default).value
        # Ab welcher Wahrscheinlichkeit ein Pixel als Linie zählt.
        # Höher = weniger Fehlalarme, aber Linien können lückenhaft werden.
        self.threshold = self.declare_parameter('threshold', 0.5).value
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'  # GPU, falls vorhanden
        # Netz ohne vortrainierte Gewichte bauen (kein Download nötig) ...
        self.model = build_model(encoder_weights=None)
        # ... und dann die trainierten Gewichte laden.
        self.model.load_state_dict(torch.load(model_path, map_location=self.dev))
        self.model.to(self.dev).eval()  # eval(): Auswertemodus (BatchNorm fixiert)
        self.bridge = CvBridge()
        # Ausgänge: Binärmaske (1 Kanal) und Kamerabild mit eingefärbten Linien.
        self.pub_mask = self.create_publisher(Image, '/yellow_lines/mask', 10)
        self.pub_overlay = self.create_publisher(Image, '/yellow_lines/overlay', 10)
        # Jedes Kamerabild löst on_image aus.
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        # Relay camera intrinsics so RViz "Camera" displays work on the output topics
        # (mask/overlay keep the original resolution and frame).
        # RViz sucht die camera_info im gleichen Namespace wie das Bild -> einfach weiterleiten:
        # Callback ist direkt die publish-Funktion, jede CameraInfo wird unverändert republiziert.
        info_topic = self.declare_parameter('camera_info_topic', '/camera/camera_info').value
        self.pub_info = self.create_publisher(CameraInfo, '/yellow_lines/camera_info', 10)
        self.create_subscription(CameraInfo, info_topic, self.pub_info.publish,
                                 qos_profile_sensor_data)
        self.get_logger().info(f'Loaded {model_path} on {self.dev}, listening on {topic}')

    @torch.no_grad()  # nur Inferenz: keine Gradienten -> schneller, weniger Speicher
    def on_image(self, msg):
        # ROS-Image -> OpenCV-BGR-Bild in Originalauflösung.
        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        # Gleiche Vorverarbeitung wie im Training; [None] fügt die Batch-Dimension hinzu:
        # (3, H, W) -> (1, 3, H, W).
        x = torch.from_numpy(to_tensor(bgr))[None].to(self.dev)
        # Netz liefert Logits (1, 1, H, W); Sigmoid -> Wahrscheinlichkeiten 0..1;
        # [0, 0] nimmt das eine Bild / den einen Kanal -> 2D-Array (256 x 320).
        prob = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()
        # Zurück auf die Originalgröße der Kamera (cv2.resize erwartet (Breite, Höhe)).
        prob = cv2.resize(prob, (bgr.shape[1], bgr.shape[0]))
        # Schwellwert -> Binärmaske 0/255.
        mask = (prob > self.threshold).astype(np.uint8) * 255

        # Overlay: Linienpixel zu 40 % Original + 60 % Magenta (BGR 255,0,255) mischen.
        # Magenta, weil es sich deutlich von Gelb abhebt.
        overlay = bgr.copy()
        overlay[mask > 0] = (0.4 * overlay[mask > 0] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)

        # NumPy -> ROS-Image.
        m = self.bridge.cv2_to_imgmsg(mask, 'mono8')
        o = self.bridge.cv2_to_imgmsg(overlay, 'bgr8')
        # Header (Zeitstempel + frame_id) vom Eingangsbild übernehmen,
        # damit RViz/TF die Ausgaben dem richtigen Zeitpunkt und Kameraframe zuordnen.
        m.header = o.header = msg.header
        self.pub_mask.publish(m)
        self.pub_overlay.publish(o)


def main():
    rclpy.init()       # ROS2 initialisieren
    node = Detector()  # Modell laden, Topics anlegen
    try:
        rclpy.spin(node)  # Callbacks ausführen, bis Strg+C
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
