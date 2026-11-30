"""Record camera frames plus automatic HSV masks as U-Net training data.

ros2 run yellow_line_unet collect --ros-args -p interval:=0.5
"""
# Ablauf: Kamerabild empfangen -> HSV-Maske als Label erzeugen ->
# Bild + Maske unter gleichem Namen in data/images und data/masks speichern.

import os    # Ordner anlegen, Dateien zählen, Pfade bauen
import time  # Zeitstempel für Intervall und Dateinamen

import cv2                                   # Bilder speichern, Pixel zählen
import rclpy                                 # ROS2-Python-Client
from cv_bridge import CvBridge               # ROS-Image <-> OpenCV/NumPy
from rclpy.node import Node                  # Basisklasse für ROS2-Nodes
from rclpy.qos import qos_profile_sensor_data  # "best effort"-QoS, passend zu Kamera-Publishern
from sensor_msgs.msg import Image            # ROS-Nachrichtentyp für Bilder

from yellow_line_unet.common import IMAGE_DIR, MASK_DIR, PILLAR_DIR, hsv_yellow_mask, pillar_mask


class Collector(Node):
    def __init__(self):
        super().__init__('yellow_line_collector')  # Node-Name im ROS-Graphen
        # ROS-Parameter (änderbar per --ros-args -p name:=wert):
        # Mindestabstand in Sekunden zwischen zwei gespeicherten Bildern.
        self.interval = self.declare_parameter('interval', 1).value
        # Bilder mit weniger gelben Pixeln werden verworfen (0 = alles speichern).
        self.min_yellow = self.declare_parameter('min_yellow_pixels', 0).value
        # Kamera-Topic, von dem gelesen wird.
        self.topic = self.declare_parameter('image_topic', '/camera/image_raw').value
        # Zielordner anlegen, falls sie noch nicht existieren.
        os.makedirs(IMAGE_DIR, exist_ok=True)
        os.makedirs(MASK_DIR, exist_ok=True)
        os.makedirs(PILLAR_DIR, exist_ok=True)
        self.bridge = CvBridge()  # Konverter ROS-Image -> NumPy-Array
        self.last = 0.0           # Zeitpunkt des zuletzt gespeicherten Bildes
        # Zähler beginnt bei der Anzahl schon vorhandener Bilder (nur fürs Logging).
        self.count = len(os.listdir(IMAGE_DIR))
        # Abonnieren: bei jedem neuen Kamerabild wird on_image aufgerufen.
        self.create_subscription(Image, self.topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'Saving every {self.interval}s from {self.topic} to {IMAGE_DIR}')

    def on_image(self, msg):
        # monotonic(): Uhr, die nie zurückspringt -> zuverlässig für Zeitabstände.
        now = time.monotonic()
        # Intervall noch nicht vorbei -> Bild ignorieren (sonst ~30 fast gleiche Bilder/s).
        if now - self.last < self.interval:
            return
        self.last = now
        # ROS-Nachricht -> OpenCV-Bild im BGR-Format (uint8, H x W x 3).
        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        # Automatisches Label über den HSV-Farbfilter.
        mask = hsv_yellow_mask(bgr)
        # Zu wenig Gelb im Bild -> nicht speichern (nur aktiv, wenn min_yellow > 0).
        if cv2.countNonZero(mask) < self.min_yellow:
            return
        # Eindeutiger Dateiname = aktuelle Zeit in Millisekunden.
        name = f'{int(time.time() * 1000)}.png'
        # Bild und Maske mit *gleichem* Namen speichern -> train findet die Paare darüber.
        # PNG ist verlustfrei; wichtig für die Maske (JPEG würde Zwischenwerte erzeugen).
        cv2.imwrite(os.path.join(IMAGE_DIR, name), bgr)
        cv2.imwrite(os.path.join(MASK_DIR, name), mask)
        cv2.imwrite(os.path.join(PILLAR_DIR, name), pillar_mask(bgr))   # Säulen-Label
        self.count += 1
        # Alle 20 Bilder eine Fortschrittsmeldung.
        if self.count % 20 == 0:
            self.get_logger().info(f'{self.count} images saved')


def main():
    rclpy.init()        # ROS2 initialisieren
    node = Collector()  # Node erstellen (abonniert die Kamera)
    try:
        rclpy.spin(node)  # Endlosschleife: Callbacks ausführen, bis Strg+C
    except KeyboardInterrupt:
        pass              # Strg+C ist das normale Beenden, kein Fehler
    finally:
        # Wird immer ausgeführt: Abschlussmeldung und sauber herunterfahren.
        node.get_logger().info(f'Done, {node.count} images in {IMAGE_DIR}')
        node.destroy_node()
        rclpy.try_shutdown()  # "try": kein Fehler, falls ROS schon heruntergefahren ist


if __name__ == '__main__':
    main()
