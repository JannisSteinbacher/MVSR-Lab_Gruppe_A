#!/usr/bin/env python3
"""Testet, ob YOLO die Stiegen (Treppen) in der Gazebo-Lagerhalle erkennt.

Das normale YOLO (yolo11s.pt, COCO-Datensatz) hat keine Klasse "Treppe" und kann
Stiegen deshalb grundsätzlich nicht finden. Dieses Skript nutzt standardmäßig
YOLOE prompt-free (yoloe-11s-seg-pf.pt): ein Modell mit ~4600 eingebauten Klassen,
darunter "stair", "stairs" und "stairwell". Es braucht kein CLIP / keinen Text-Prompt.

Live aus Gazebo (Simulation muss laufen, z. B. autonomous_driving.launch.py):
    conda activate mvsr
    python tools/yolo_stiegen_test.py

Mit gespeicherten Bildern statt Kamera:
    python tools/yolo_stiegen_test.py --image bild1.png bild2.png

Vergleich mit dem normalen COCO-YOLO (findet keine Treppen, nur zur Kontrolle):
    python tools/yolo_stiegen_test.py --model dl_autonomous_driving/models/yolo11s.pt --all

Tasten im Fenster:  q = beenden,  s = Bild speichern,  a = alle Klassen an/aus
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(WS, 'dl_autonomous_driving', 'models')
DEFAULT_MODEL = os.path.join(MODELS, 'yoloe-11s-seg-pf.pt')
DEFAULT_CLASSES = ['stair', 'stairs', 'stairwell']

GREEN, GRAY = (0, 220, 0), (160, 160, 160)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=DEFAULT_MODEL,
                    help='YOLO-Gewichte (fehlende Standardmodelle werden heruntergeladen)')
    ap.add_argument('--classes', nargs='+', default=DEFAULT_CLASSES,
                    help='Klassennamen, die als "Stiege" zählen (default: %(default)s)')
    # 0.3: echte Stiegen lagen im Test bei ~0.4-0.5, Regale als Fehlalarm bei ~0.2-0.3
    ap.add_argument('--conf', type=float, default=0.3,
                    help='Mindest-Konfidenz (default: %(default)s)')
    ap.add_argument('--all', action='store_true',
                    help='auch alle anderen erkannten Objekte grau einzeichnen')
    ap.add_argument('--topic', default='/camera/image_raw', help='ROS-Bildtopic')
    ap.add_argument('--image', nargs='+', help='Bilddateien statt ROS-Kamera testen')
    ap.add_argument('--save-dir', default=os.path.join(WS, 'stiegen_test_bilder'),
                    help='Ordner für mit "s" gespeicherte Bilder')
    return ap.parse_args()


class StairTester:
    def __init__(self, args):
        if not os.path.isfile(args.model) and os.path.dirname(args.model) == MODELS:
            os.makedirs(MODELS, exist_ok=True)
            os.chdir(MODELS)   # Ultralytics lädt fehlende Standardgewichte ins cwd
        self.model = YOLO(args.model)
        self.conf = args.conf
        self.show_all = args.all
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        names = self.model.names
        wanted = {c.lower() for c in args.classes}
        self.target_ids = {i for i, n in names.items() if n.lower() in wanted}
        if len(names) == 1:   # eigenes 1-Klassen-Modell (Stiege, Stufen, Pfosten): immer Ziel
            self.target_ids = {0}
        print(f'Modell: {args.model}  ({len(names)} Klassen, Gerät: {self.device})')
        if self.target_ids:
            print('Gesuchte Klassen:', ', '.join(f'{names[i]} (#{i})' for i in sorted(self.target_ids)))
        else:
            print(f'WARNUNG: keine der Klassen {sorted(wanted)} ist im Modell enthalten. '
                  'Dieses Modell kann keine Stiegen erkennen (z. B. COCO-YOLO).')
            self.show_all = True

    def detect(self, bgr):
        """Gibt (Stiegen-Treffer, andere Treffer) als Listen (name, conf, box) zurück."""
        r = self.model.predict(bgr, conf=self.conf, device=self.device, verbose=False)[0]
        stairs, others = [], []
        if r.boxes is None:
            return stairs, others
        for cls, conf, box in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                  r.boxes.xyxy.cpu().numpy().astype(int)):
            hit = (self.model.names[int(cls)], conf, box)
            (stairs if int(cls) in self.target_ids else others).append(hit)
        return stairs, others

    def draw(self, bgr, stairs, others, fps=None):
        out = bgr.copy()
        if self.show_all:
            for name, conf, (x0, y0, x1, y1) in others:
                cv2.rectangle(out, (x0, y0), (x1, y1), GRAY, 1)
                cv2.putText(out, f'{name} {conf:.2f}', (x0, max(12, y0 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, GRAY, 1)
        for name, conf, (x0, y0, x1, y1) in stairs:
            cv2.rectangle(out, (x0, y0), (x1, y1), GREEN, 2)
            cv2.putText(out, f'{name} {conf:.2f}', (x0, max(16, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
        status = f'STIEGE ERKANNT ({len(stairs)})' if stairs else 'keine Stiege'
        if fps:
            status += f'   {fps:.1f} FPS'
        cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(out, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    GREEN if stairs else (0, 0, 255), 2)
        return out

    def handle_key(self, key, img, save_dir):
        """Gibt False zurück, wenn beendet werden soll."""
        if key == ord('q') or key == 27:
            return False
        if key == ord('a'):
            self.show_all = not self.show_all
        if key == ord('s'):
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, time.strftime('stiege_%Y%m%d_%H%M%S.png'))
            cv2.imwrite(path, img)
            print('gespeichert:', path)
        return True


def run_images(tester, args):
    for path in args.image:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f'{path}: kann nicht gelesen werden')
            continue
        stairs, others = tester.detect(bgr)
        found = ', '.join(f'{n} {c:.2f}' for n, c, _ in stairs) or '-'
        print(f'{path}: Stiegen: {found}')
        out = tester.draw(bgr, stairs, others)
        cv2.imshow('YOLO Stiegen-Test', out)
        print('  (Taste drücken für nächstes Bild, q = beenden)')
        if not tester.handle_key(cv2.waitKey(0) & 0xFF, out, args.save_dir):
            break


def run_ros(tester, args):
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node('yolo_stiegen_test')
    bridge = CvBridge()
    latest = {'img': None}

    def on_image(msg):
        latest['img'] = bridge.imgmsg_to_cv2(msg, 'bgr8')

    node.create_subscription(Image, args.topic, on_image, qos_profile_sensor_data)
    print(f'Warte auf Bilder von {args.topic} ... (läuft Gazebo?)')

    last_print, last_state, t_prev = 0.0, None, time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            bgr, latest['img'] = latest['img'], None
            if bgr is None:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            stairs, others = tester.detect(bgr)
            now = time.time()
            fps, t_prev = 1.0 / max(now - t_prev, 1e-6), now
            out = tester.draw(bgr, stairs, others, fps)
            cv2.imshow('YOLO Stiegen-Test', out)

            # Terminal: bei Zustandswechsel sofort, sonst höchstens 1x pro Sekunde
            state = bool(stairs)
            if state != last_state or (state and now - last_print > 1.0):
                found = ', '.join(f'{n} {c:.2f}' for n, c, _ in stairs)
                print(f'[{time.strftime("%H:%M:%S")}] ' +
                      (f'STIEGE: {found}' if stairs else 'keine Stiege'))
                last_print, last_state = now, state
            if not tester.handle_key(cv2.waitKey(1) & 0xFF, out, args.save_dir):
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    args = parse_args()
    tester = StairTester(args)
    try:
        if args.image:
            run_images(tester, args)
        else:
            run_ros(tester, args)
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    np.set_printoptions(suppress=True)
    main()
