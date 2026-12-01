#!/usr/bin/env python3
"""Zeigt an, wenn eine Person von der anderen Seite auf die Seite der Stiege wechselt.

Kombiniert drei vorhandene Modelle auf demselben Kamerabild:
  - YOLO (yolo11s.pt, COCO)            -> Personen, Fußpunkt = Mitte der Box-Unterkante
  - YOLO Stiege (yolo11s_stiegen.pt)   -> Stiegen-Box
  - U-Net (yellow_line_unet)           -> Maske der gelben Linien

Jede Person bekommt pro Bild eine Zone:
  - "Spur"          : Strecke Roboter (Bildmitte unten) -> Fußpunkt kreuzt keine gelbe Linie
  - "Stiegen-Seite" : kreuzt eine gelbe Linie und liegt auf derselben Seite (links/rechts
                      vom Roboter) wie die Stiege,
                      ODER steht seitlich nah an der Stiegen-Box (--margin Personenhöhen;
                      nötig, wenn die Stiege quer vor dem Roboter liegt)
  - "andere Seite"  : kreuzt eine gelbe Linie, aber auf der Seite ohne Stiege
  - "ausserhalb"    : kreuzt eine gelbe Linie, Seite der Stiege aber unbekannt
                      (Stiege noch nicht gesehen) -> zählt nicht als Seitenwechsel

Bewegungsrichtung: Aus den letzten Fußpunkten jeder verfolgten Person wird bestimmt, ob
sie sich seitlich "zur Stiege" oder "weg" (von der Stiege) bewegt.

Zustand (Merker):
  - "PERSON IST BEI DER STIEGE", wenn
      a) eine Person auf der Stiegen-Seite gesehen wird (--confirm Bilder), oder
      b) eine Person sich zur Stiege bewegt und auf dieser Seite aus dem Bild läuft.
  - Der Zustand bleibt, auch wenn die Person verdeckt ist oder aus dem Bild verschwindet.
  - "Person ist nicht mehr bei der Stiege" erst, wenn eine Person (und keine auf der
    Stiegen-Seite) auf der anderen Seite gesehen wird oder sich in der Spur von der
    Stiege weg bewegt (--confirm Bilder; Bilder ohne Person unterbrechen das nicht),
    oder wenn sie sich von der Stiege weg bewegt und auf der anderen Seite aus dem
    Bild läuft.
Die Seite der Stiege (links/rechts) wird ebenfalls gemerkt: Sie bleibt, bis die Stiege
auf der anderen Seite erkannt wird (auch dort erst nach --confirm Bildern hintereinander).

Live (Simulation läuft):
    conda activate mvsr
    python tools/person_bei_stiege.py
    -> Fenster + /person_bei_stiege (std_msgs/Bool, true = Person auf der Stiegen-Seite)
Mit Bildern (Reihenfolge = Zeitfolge):
    python tools/person_bei_stiege.py --image a.jpg b.jpg

Tasten im Fenster: q = beenden, s = Bild speichern
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(WS, 'dl_autonomous_driving', 'models')
sys.path.insert(0, os.path.join(WS, 'src', 'yellow_line_unet'))
from yellow_line_unet.common import MODEL_PATH, build_model, to_tensor  # noqa: E402

GREEN, ORANGE, RED, BLUE, YELLOW = (0, 200, 0), (0, 140, 255), (0, 0, 255), (255, 128, 0), (0, 220, 255)
GREY = (160, 160, 160)
LANE, OTHER, STAIRS, UNKNOWN = 'Spur', 'andere Seite', 'Stiegen-Seite', 'ausserhalb'
ZONE_COLOR = {LANE: GREEN, OTHER: ORANGE, STAIRS: RED, UNKNOWN: GREY}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--person-model', default=os.path.join(MODELS, 'yolo11s.pt'))
    ap.add_argument('--stairs-model', default=os.path.join(MODELS, 'yolo11s_stiegen.pt'))
    ap.add_argument('--unet', default=MODEL_PATH, help='U-Net-Gewichte der gelben Linien')
    ap.add_argument('--person-conf', type=float, default=0.4)
    ap.add_argument('--stairs-conf', type=float, default=0.5)
    ap.add_argument('--margin', type=float, default=0.65,
                    help='nah an der Stiege = höchstens so viele Personenhöhen neben der Box')
    ap.add_argument('--confirm', type=int, default=3,
                    help='so viele Bilder hintereinander, bis ein Wechsel (zur/weg von der '
                         'Stiege) zählt')
    ap.add_argument('--track-dist', type=float, default=0.25,
                    help='max. Sprung des Fußpunkts zwischen zwei Bildern (Anteil der Bildbreite)')
    ap.add_argument('--topic', default='/camera/image_raw')
    ap.add_argument('--image', nargs='+', help='Bilddateien statt ROS-Kamera')
    ap.add_argument('--save-dir', default=os.path.join(WS, 'person_stiege_bilder'))
    return ap.parse_args()


class PersonStairsChecker:
    def __init__(self, args):
        self.args = args
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.person = YOLO(args.person_model)
        self.stairs = YOLO(args.stairs_model)
        state = torch.load(args.unet, map_location=self.dev)
        n_cls = state[[k for k in state if k.startswith('segmentation_head')][-1]].shape[0]
        self.unet = build_model(encoder_weights=None, classes=n_cls)
        self.unet.load_state_dict(state)
        self.unet.to(self.dev).eval()
        self.stair_side = None      # Merker: 'links' / 'rechts', Seite der Stiege
        self.side_pending = 0       # Bilder hintereinander mit Stiege auf der anderen Seite
        self.tracks = []            # [{'id', 'foot', 'zone', 'came_from', 'seen'}]
        self.next_id = 1
        self.at_stairs = False      # Merker: Person ist bei der Stiege
        self.pending = 0            # Bilder hintereinander, die für einen Wechsel sprechen

    @torch.no_grad()
    def line_mask(self, bgr):
        """Nur der Linien-Kanal (ohne Säulen), Originalgröße, 0/255."""
        x = torch.from_numpy(to_tensor(bgr))[None].to(self.dev)
        prob = torch.sigmoid(self.unet(x))[0, 0].cpu().numpy()
        return (cv2.resize(prob, (bgr.shape[1], bgr.shape[0])) > 0.5).astype(np.uint8) * 255

    @staticmethod
    def crosses_line(mask, p0, p1, skip_px=6):
        """True, wenn auf der Strecke p0 -> p1 Linienpixel liegen (ohne die letzten
        skip_px vor p1, damit eine Person, die direkt auf der Linie steht, nicht zählt)."""
        n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])))
        if n <= skip_px:
            return False
        xs = np.linspace(p0[0], p1[0], n).astype(int)[:n - skip_px]
        ys = np.linspace(p0[1], p1[1], n).astype(int)[:n - skip_px]
        h, w = mask.shape
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        return bool((mask[ys[ok], xs[ok]] > 0).any())

    def check(self, bgr, now=None):
        now = time.time() if now is None else now
        h, w = bgr.shape[:2]
        robot = (w // 2, h - 1)
        lines = cv2.dilate(self.line_mask(bgr), np.ones((5, 5), np.uint8))
        side_of = lambda x: 'links' if x < robot[0] else 'rechts'  # noqa: E731

        # Stiege: Box und Seite (links/rechts vom Roboter). Die Seite bleibt gespeichert,
        # bis die Stiege --confirm Bilder hintereinander auf der anderen Seite erkannt wird.
        sr = self.stairs.predict(bgr, conf=self.args.stairs_conf, verbose=False)[0]
        stair = sr.boxes.xyxy[0].tolist() if len(sr.boxes) else None
        if stair:
            seen_side = side_of((stair[0] + stair[2]) / 2)
            if self.stair_side is None:
                self.stair_side = seen_side
                print(f'[{time.strftime("%H:%M:%S")}] Stiege erkannt: {seen_side}')
            elif seen_side != self.stair_side:
                self.side_pending += 1
                if self.side_pending >= self.args.confirm:
                    self.stair_side, self.side_pending = seen_side, 0
                    print(f'[{time.strftime("%H:%M:%S")}] Stiege jetzt: {seen_side}')
            else:
                self.side_pending = 0
        stair_side = self.stair_side

        # Personen: Zone bestimmen
        pr = self.person.predict(bgr, conf=self.args.person_conf, classes=[0], verbose=False)[0]
        persons = []
        for box in pr.boxes.xyxy.tolist():
            foot = (int((box[0] + box[2]) / 2), int(box[3]))
            near = False
            if stair:
                m = self.args.margin * (box[3] - box[1])
                near = stair[0] - m <= foot[0] <= stair[2] + m and foot[1] <= stair[3] + 0.15 * h
            if not self.crosses_line(lines, robot, foot):
                zone = LANE
            elif near or (stair_side is not None and side_of(foot[0]) == stair_side):
                zone = STAIRS
            elif stair_side is None:
                zone = UNKNOWN
            else:
                zone = OTHER
            persons.append(dict(box=box, foot=foot, zone=zone))
        exited = self._update_tracks(persons, w, now, stair_side)
        self._update_state(persons, exited)
        return dict(lines=lines, stair=stair, stair_side=stair_side, persons=persons,
                    robot=robot, now=now, at_stairs=self.at_stairs)

    def _update_state(self, persons, exited):
        """Merker setzen / zurücksetzen (siehe Modul-Doku). Keine Person im Bild,
        Zone unbekannt oder Person steht still -> Zustand bleibt."""
        zones = [p['zone'] for p in persons]
        if not self.at_stairs and exited == 'zur Stiege':
            self._switch(True, 'Person ist Richtung Stiege aus dem Bild gelaufen')
            return
        if self.at_stairs and exited == 'weg':
            self._switch(False, 'Person ist von der Stiege weg aus dem Bild gelaufen')
            return
        if not persons:
            return                                    # nichts gesehen: Zähler bleibt
        if not self.at_stairs:
            change = STAIRS in zones
        else:
            change = STAIRS not in zones and any(
                p['zone'] == OTHER or (p['zone'] == LANE and p['dir'] == 'weg')
                for p in persons)
        self.pending = self.pending + 1 if change else 0
        if self.pending >= self.args.confirm:
            self._switch(not self.at_stairs)

    def _switch(self, state, why=''):
        self.at_stairs, self.pending = state, 0
        print(f'[{time.strftime("%H:%M:%S")}] ' + ('PERSON IST BEI DER STIEGE' if state
              else 'Person ist nicht mehr bei der Stiege') + (f'  ({why})' if why else ''))

    def _update_tracks(self, persons, w, now, stair_side):
        """Personen über die Bilder verfolgen, Bewegungsrichtung bestimmen.
        Rückgabe: 'zur Stiege' / 'weg', wenn eine Person in diese Richtung am Bildrand
        aus dem Bild gelaufen ist, sonst None."""
        free = list(self.tracks)
        for p in persons:
            best = min(free, key=lambda t: np.hypot(t['foot'][0] - p['foot'][0],
                                                    t['foot'][1] - p['foot'][1]), default=None)
            if best is not None and np.hypot(best['foot'][0] - p['foot'][0],
                                             best['foot'][1] - p['foot'][1]) <= self.args.track_dist * w:
                free.remove(best)
                t = best
            else:
                t = dict(id=self.next_id, zone=None, came_from=None)
                self.next_id += 1
                self.tracks.append(t)
            if p['zone'] == STAIRS and t['zone'] in (LANE, OTHER):
                t['came_from'] = t['zone']       # Wechsel auf die Stiegen-Seite
            elif p['zone'] != STAIRS:
                t['came_from'] = None
            t.update(foot=p['foot'], box=p['box'], zone=p['zone'], seen=now, gone=False)
            t['xs'] = (t.get('xs', []) + [p['foot'][0]])[-6:]          # letzte Fußpunkte
            dx = t['xs'][-1] - t['xs'][0]
            p['dir'] = None
            if stair_side and len(t['xs']) >= 2 and abs(dx) > 0.03 * w:
                to_left = dx < 0
                p['dir'] = 'zur Stiege' if to_left == (stair_side == 'links') else 'weg'
            t['dir'] = p['dir']
            p['id'], p['came_from'] = t['id'], t['came_from']
        # Gerade verschwundene Personen: am Bildrand raus, zuletzt in diese Richtung
        # unterwegs -> 'zur Stiege' (Rand auf der Stiegen-Seite) bzw. 'weg' (anderer Rand)
        exited = None
        for t in free:
            if t.get('gone') or 'box' not in t:
                continue
            t['gone'] = True
            if not stair_side or not t.get('dir'):
                continue
            x0, _, x1, _ = t['box']
            left_edge, right_edge = x0 < 0.05 * w, x1 > 0.95 * w
            stairs_edge = left_edge if stair_side == 'links' else right_edge
            other_edge = right_edge if stair_side == 'links' else left_edge
            if t['dir'] == 'zur Stiege' and stairs_edge:
                exited = 'zur Stiege'
            elif t['dir'] == 'weg' and other_edge:
                exited = 'weg'
        # Tracks, die länger nicht gesehen wurden, vergessen
        self.tracks = [t for t in self.tracks if now - t.get('seen', now) <= 2.0]
        return exited

    @staticmethod
    def draw(bgr, res, fps=None):
        out = bgr.copy()
        out[res['lines'] > 0] = (0.5 * out[res['lines'] > 0] + 0.5 * np.array(YELLOW)).astype(np.uint8)
        if res['stair']:
            x0, y0, x1, y1 = map(int, res['stair'])
            cv2.rectangle(out, (x0, y0), (x1, y1), BLUE, 2)
            cv2.putText(out, 'Stiege', (x0, max(15, y0 - 5)), 0, 0.5, BLUE, 2)
        at_stairs = res['at_stairs']
        for p in res['persons']:
            x0, y0, x1, y1 = map(int, p['box'])
            col = ZONE_COLOR[p['zone']]
            cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
            cv2.line(out, res['robot'], p['foot'], col, 1)
            cv2.circle(out, p['foot'], 4, col, -1)
            label = 'BEI STIEGE' if p['zone'] == STAIRS else p['zone']
            if p.get('dir'):
                label += f', {p["dir"]}'
            if p.get('came_from'):
                label += f' (von {p["came_from"]})'
            cv2.putText(out, label, (x0, max(15, y0 - 5)), 0, 0.5, col, 2)
        if at_stairs and not any(p['zone'] == STAIRS for p in res['persons']):
            cv2.putText(out, '(Person gerade nicht sichtbar)', (6, 44), 0, 0.5, RED, 2)
        side = res['stair_side'] or '?'
        status = ('PERSON IST BEI DER STIEGE' if at_stairs
                  else 'Person ist nicht bei der Stiege')
        status += f'   Stiege: {side}'
        if fps:
            status += f'   {fps:.1f} FPS'
        cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(out, status, (6, 17), 0, 0.55, RED if at_stairs else GREEN, 2)
        return out, at_stairs


def save(img, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, time.strftime('person_stiege_%Y%m%d_%H%M%S.png'))
    cv2.imwrite(path, img)
    print('gespeichert:', path)


def run_images(chk, args):
    t = 0.0
    for path in args.image:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f'{path}: kann nicht gelesen werden')
            continue
        t += 0.25                                   # Bilder als Zeitfolge behandeln
        out, at = chk.draw(bgr, chk.check(bgr, now=t))
        print(f'{path}: {"PERSON IST BEI DER STIEGE" if at else "-"}')
        cv2.imshow('Person bei Stiege', out)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('s'):
            save(out, args.save_dir)
        if key in (ord('q'), 27):
            break


def run_ros(chk, args):
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool

    rclpy.init()
    node = rclpy.create_node('person_bei_stiege')
    pub = node.create_publisher(Bool, '/person_bei_stiege', 10)
    bridge, latest = CvBridge(), {'img': None}
    node.create_subscription(Image, args.topic,
                             lambda m: latest.__setitem__('img', bridge.imgmsg_to_cv2(m, 'bgr8')),
                             qos_profile_sensor_data)
    print(f'Warte auf Bilder von {args.topic} ...')
    t_prev = time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            bgr, latest['img'] = latest['img'], None
            if bgr is None:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            now = time.time()
            fps, t_prev = 1.0 / max(now - t_prev, 1e-6), now
            out, at = chk.draw(bgr, chk.check(bgr, now), fps)
            pub.publish(Bool(data=at))
            cv2.imshow('Person bei Stiege', out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                save(out, args.save_dir)
            if key in (ord('q'), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    args = parse_args()
    chk = PersonStairsChecker(args)
    try:
        run_images(chk, args) if args.image else run_ros(chk, args)
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
