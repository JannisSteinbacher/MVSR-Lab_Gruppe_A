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

from yellow_line_unet.common import (MODEL_PATH, PILLAR_VALUE, build_model, merge_pillars,
                                     model_classes, to_tensor)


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
        # Säulen als Linie ausgeben (sonst Lücke hinter der Säule / Weg durch die Säule).
        # Braucht ein Modell mit Säulen-Kanal (2 Klassen).
        self.pillars = self.declare_parameter('pfeiler', True).value
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'  # GPU, falls vorhanden
        # Gewichte laden; die Anzahl Klassen steht im Modell (1 = nur Linie, 2 = Linie + Säule).
        state = torch.load(model_path, map_location=self.dev)
        self.classes = model_classes(state)
        # Netz ohne vortrainierte Gewichte bauen (kein Download nötig) und Gewichte setzen.
        self.model = build_model(encoder_weights=None, classes=self.classes)
        self.model.load_state_dict(state)
        self.pillars = self.pillars and self.classes > 1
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
        self.get_logger().info(f'Loaded {model_path} on {self.dev} ({self.classes} Klassen, '
                               f'Säulen {"an" if self.pillars else "aus"}), listening on {topic}')

    @torch.no_grad()  # nur Inferenz: keine Gradienten -> schneller, weniger Speicher
    def on_image(self, msg):
        # ROS-Image -> OpenCV-BGR-Bild in Originalauflösung.
        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        # Gleiche Vorverarbeitung wie im Training; [None] fügt die Batch-Dimension hinzu:
        # (3, H, W) -> (1, 3, H, W).
        x = torch.from_numpy(to_tensor(bgr))[None].to(self.dev)
        # Netz liefert Logits (1, C, H, W); Sigmoid -> Wahrscheinlichkeiten 0..1;
        # [0] nimmt das eine Bild -> (C, 256, 320), Kanal 0 = Linie, 1 = Säule.
        prob = torch.sigmoid(self.model(x))[0].cpu().numpy()
        size = (bgr.shape[1], bgr.shape[0])  # Originalgröße (cv2.resize erwartet (Breite, Höhe))
        # Schwellwert -> Binärmaske 0/255.
        mask = (cv2.resize(prob[0], size) > self.threshold).astype(np.uint8) * 255
        lines = mask > 0
        if self.pillars:
            # Säulen zählen als Linie (siehe common.merge_pillars).
            pil = (cv2.resize(prob[1], size) > self.threshold).astype(np.uint8) * 255
            mask, touching = merge_pillars(mask, pil)
            mask[(touching > 0) & ~lines] = PILLAR_VALUE   # von Linien unterscheidbar

        # Overlay: Linienpixel zu 40 % Original + 60 % Magenta (BGR 255,0,255) mischen.
        # Magenta, weil es sich deutlich von Gelb abhebt.
        overlay = bgr.copy()
        overlay[lines] = (0.4 * overlay[lines] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
        if self.pillars:
            # Säulen: orange = zählt als Linie, grau = ignoriert (zu klein, < PILLAR_MIN_AREA).
            t, o = touching > 0, (pil > 0) & (touching == 0)
            overlay[t] = (0.4 * overlay[t] + 0.6 * np.array([0, 140, 255])).astype(np.uint8)
            overlay[o] = (0.5 * overlay[o] + 0.5 * np.array([128, 128, 128])).astype(np.uint8)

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
