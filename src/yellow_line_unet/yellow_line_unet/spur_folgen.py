"""Spurfolge zwischen den gelben Linien mit zufälliger Wahl an Kreuzungen.

Subscribes /yellow_lines/mask (mono8), /yellow_lines/overlay (bgr8), /odom,
/person_detector/detections (vision_msgs/Detection2DArray, nur für den Weg-Check),
publishes /cmd_vel (geometry_msgs/TwistStamped), /lane/birdseye (bgr8 debug view) and
/lane/path (nav_msgs/Path, Frame odom): der gespeicherte Weg ab dem Roboter, höchstens
`path_publish_length` m (an Kreuzungen nach der Wahl inkl. gewähltem Ausgang). Leer, solange
kein Weg gespeichert ist. person_stop sucht darauf Kreuzungen mit Laufwegen von Personen.
  ros2 run yellow_line_unet spur_folgen
  ros2 run yellow_line_unet spur_folgen --ros-args -p drive:=false     # nur anschauen
  ros2 run yellow_line_unet spur_folgen --ros-args -p seed:=42         # Wahl reproduzierbar

Ablauf pro Kamerabild:
  1. Maske in die Draufsicht (Meter) bringen, Weg suchen (skelett.find_way): Skelett der
     freien Fläche = Mittelpunkte der einbeschriebenen Kreise. Liefert den Weg vom Roboter
     bis zur ersten Kreuzung und dort die Ausgänge. Was erkannte Personen verdecken (ihre
     Box im Kamerabild, in die Draufsicht projiziert; bis `occl_hold` s nach der letzten
     Erkennung), zählt dabei als nicht gesehen, wie der Bereich außerhalb des Bildes: Dort
     fehlt sonst ein Stück Linie und der Weg führt durch die Lücke aus der Spur. Der Weg
     endet dann dort, wo sein Kreis die verdeckte Fläche berührt (dahinter ist eine Seite der
     Spur nicht gesehen und das Skelett rückt zur Lücke hin); ist er kürzer als der
     gespeicherte, bleibt der gespeicherte (siehe 2.). Auch eine Wand wird hinter einer
     Person nicht vermutet. Wird die Person nicht erkannt, füllt das Liniengedächtnis die
     Lücke: Linienstücke, die in den letzten `line_hold` s zu sehen waren und jetzt fehlen,
     werden per Odometrie ergänzt (LinienGedaechtnis).
  2. FOLGEN: Der Weg wird in Odometrie-Koordinaten gespeichert und per Pure Pursuit
     abgefahren. Ein neuer Weg ersetzt den gespeicherten nur, wenn er mindestens so weit
     reicht. So bleibt z.B. eine Kurve gespeichert, die seitlich aus dem Bild läuft.
     Zusätzlich, nur solange eine erkannte Person einen Teil der Draufsicht verdeckt (falls
     ihre Box die Lücke nicht ganz abdeckt): Weicht der neue Weg auf den ersten
     `dev_check_len` m, soweit der gespeicherte Weg dort noch verläuft, mehr als `max_dev` m
     von ihm ab, wird er verworfen. Ohne verdeckende Person ersetzt jeder neue Weg den alten
     wie oben, sonst hielte der Check auch einen falschen oder ungenau gemessenen Weg fest.
     Ist der gespeicherte Weg zu Ende (Sackgasse, nichts mehr zu sehen), hält der Roboter.
     Kommt der gespeicherte Weg einer jetzt sichtbaren Linie näher als `line_clear` m, wird
     er davor abgeschnitten (auch beim Anfahren einer Wand): Ein einmal falsch gespeicherter
     Weg würde sonst nie ersetzt, weil der richtige neue meist kürzer ist.
  3. Wird dieselbe Kreuzung (>= 2 Ausgänge) in `confirm` der letzten `confirm_window`
     Bilder gesehen, werden Mittelpunkt und Ausgänge gespeichert -> KREUZUNG. Ab jetzt
     werden neu erkannte Wege verworfen (nur dieselbe Kreuzung wird beim Anfahren genauer
     nachgeführt: Lage, Verlauf, bestätigte neue Ausgänge; Ausgänge über eine jetzt
     sichtbare Linie fallen weg, siehe refine_junction). Kurz vor dem Mittelpunkt
     (`choose_dist`) wird zufällig ein Ausgang gewählt (gleich verteilt, bei 2 also 50/50)
     und im Bogen durch den Mittelpunkt in ihn hineingefahren; nur bei sehr spitzen
     Ausgängen (> `turn_in_place` Grad) hält der Roboter am Mittelpunkt und dreht auf der Stelle. Nach `exit_drive` m
     hinter dem Mittelpunkt: FOLGEN, ab dann zählen neue Wege wieder. Dieselbe Kreuzung
     wird danach erst wieder gespeichert, wenn der Roboter seitdem `revisit_dist` m gefahren
     ist (z.B. nach einer Sackgasse zurück), dann wird dort neu gewählt.
  4. WAND (Sackgasse, find_wall): Enden die Linie links und rechts auf gleicher Höhe
     (< `wall_tol`) und ist dahinter keine Linie zu sehen, wird eine Wand vermutet. Taucht
     beim Näherkommen hinter diesen Enden auf `wall_look` m keine neue Linie auf (ganzer
     Bereich gesehen, mind. `wall_time` s), fährt der Roboter bis `wall_stop` m vor die
     Linienenden, dreht um 180° und folgt dann wieder der Spur. Steht er dabei mind.
     `wall_time` s still (kein Weg mehr, z.B. Querlinie oder Ecke), reicht der sichtbare Teil
     hinter den Enden. Solange eine Wand vermutet wird, werden keine Kreuzungen gespeichert.
  5. Wegende: Steht der Roboter mind. `end_turn_time` s am Ende des gespeicherten Wegs und
     kommt kein neuer Weg dazu (keine Wand erkannt, z.B. Ecke oder Linie endet unklar), dreht
     er wie an einer Wand um 180° und folgt dann wieder der Spur.
  6. Umdrehen auf Anfrage: person_stop meldet auf `turn_around_topic` (std_msgs/Bool),
     dass ein gemeinsames Stück mit Personen voraus nie sicher befahrbar ist. In FOLGEN dreht
     der Roboter dann wie an einer Wand um 180°.

Fahren: eigener Thread (20 Hz), unabhängig von der Bildverarbeitung. Pure Pursuit auf dem
geglätteten Weg, Krümmung tiefpassgefiltert, Beschleunigung begrenzt.
"""
import math
import threading
import traceback

import cv2
import numpy as np

try:
    from .common import PILLAR_VALUE
    from .skelett import _ahead, _length as path_length, draw_way, find_way, polyline
except ImportError:                                        # als Einzeldatei gestartet
    from common import PILLAR_VALUE
    from skelett import _ahead, _length as path_length, draw_way, find_way, polyline

FOLLOW, JUNCTION, WALL = 'FOLGEN', 'KREUZUNG', 'WAND'


class Draufsicht:
    """Kameramodell und Draufsicht. Koordinaten in Metern relativ zur Kamera auf dem
    Boden: X = nach vorne, Y = nach links. Draufsicht-Pixel (row, col): Zeile 0 = x_max."""

    def __init__(self, img_w, img_h, cam_height=0.21, cam_pitch=0.0, hfov=1.0472,
                 x_min=0.5, x_max=3.0, y_range=1.5, px_per_m=100):
        fx = img_w / 2 / math.tan(hfov / 2)               # Lochkamera, quadratische Pixel
        cx, cy = img_w / 2, img_h / 2

        def project(X, Y):
            """Bodenpunkt (X vorne, Y links, Z=0) -> Bildpixel (u, v)."""
            zc = X * math.cos(cam_pitch) + cam_height * math.sin(cam_pitch)
            yc = cam_height * math.cos(cam_pitch) - X * math.sin(cam_pitch)
            return cx + fx * (-Y) / zc, cy + fx * yc / zc

        self.s = px_per_m
        self.x_min, self.x_max = x_min, x_max
        self.bw = int(2 * y_range * px_per_m)
        self.bh = int((x_max - x_min) * px_per_m)
        src = np.float32([project(x_max, y_range), project(x_max, -y_range),
                          project(x_min, -y_range), project(x_min, y_range)])
        dst = np.float32([[0, 0], [self.bw, 0], [self.bw, self.bh], [0, self.bh]])
        self.M = cv2.getPerspectiveTransform(src, dst)
        full = np.full((img_h, img_w), 255, np.uint8)
        self.valid = cv2.warpPerspective(full, self.M, (self.bw, self.bh),
                                         flags=cv2.INTER_NEAREST) > 0   # sichtbarer Bereich
        self.row_x = x_max - (np.arange(self.bh) + 0.5) / px_per_m       # X jeder Zeile

    def col_to_y(self, col):
        return (self.bw / 2 - col) / self.s

    def y_to_col(self, y):
        return self.bw / 2 - y * self.s

    def x_to_row(self, x):
        return (self.x_max - x) * self.s

    def warp(self, img, nearest=False):
        flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpPerspective(img, self.M, (self.bw, self.bh), flags=flags)

    def px_to_base(self, pts, cam_x):
        """(N, 2) Draufsicht-Pixel (row, col) -> base_link (x vorne, y links)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        return np.stack([self.x_max - pts[:, 0] / self.s + cam_x, self.col_to_y(pts[:, 1])], 1)

    def base_to_px(self, pts, cam_x):
        pts = np.asarray(pts, float).reshape(-1, 2)
        return np.stack([self.x_to_row(pts[:, 0] - cam_x), self.y_to_col(pts[:, 1])], 1)


class LinienGedaechtnis:
    """Gelbe Linien der letzten `hold` s, per Odometrie in die aktuelle Draufsicht gelegt.

    Eine Linie verschwindet nicht von einem Bild zum nächsten. Fehlt ein Stück, das kurz
    vorher an dieser Stelle zu sehen war, steht meist eine Person darauf. Wird sie nicht
    erkannt (keine Box, z.B. halb am Bildrand), führt die Lücke sonst den Weg aus der Spur.
    Ergänzt wird nur, wo im aktuellen Bild auf `gap` m keine Linie ist: Ein leicht versetztes
    altes Bild (Bildzeit vs. Odometrie, z.B. beim Drehen) verbreitert so nicht die echte
    Linie. Alte Bilder, die um mehr als `max_turn` rad gedreht aufgenommen wurden, zählen
    nicht: Beim Anfahren und Abbremsen einer Drehung hinkt die Odometrie dem Bild hinterher,
    das erzeugt sonst Geisterlinien. Gespeichert wird höchstens alle `every` s ein Bild; jedes
    wird einmal direkt in die aktuelle Lage gebracht, nicht von Bild zu Bild weitergeschoben
    (das würde Rundungsfehler aufsummieren). Gemerkt werden nur wirklich gesehene Linien,
    keine ergänzten: Steht eine Person länger als `hold` s unerkannt auf der Linie, ist die
    Lücke wieder offen. Säulen werden nicht gemerkt: Sie sind hoch, ihre Fläche in der
    Draufsicht wandert beim Fahren mit dem Blickwinkel. Gemerkt läge sie neben der Säule quer
    über freien Boden und würde z.B. einen Ausgang der Kreuzung verdecken.
    """

    def __init__(self, view, cam_x, hold=4.0, gap=0.15, max_turn=0.2, every=0.1):
        self.v, self.cam_x, self.hold = view, cam_x, hold
        self.max_turn, self.every = max_turn, every
        k = max(3, int(2 * gap * view.s) | 1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.frames = []          # (Zeit, Pose (x, y, yaw), Linien Draufsicht uint8)

    def _affine(self, pose, old_pose):
        """2x3-Matrix: Pixel der aktuellen Draufsicht -> Pixel der alten (gleicher Boden)."""
        v = self.v
        px = np.array([[0.0, 0.0], [0.0, v.bw], [v.bh, 0.0]])
        old = v.base_to_px(odom_to_base(base_to_odom(v.px_to_base(px, self.cam_x), pose),
                                        old_pose), self.cam_x)
        # cv2 rechnet mit (x, y) = (col, row)
        return cv2.getAffineTransform(px[:, ::-1].astype(np.float32),
                                      old[:, ::-1].astype(np.float32))

    def fill(self, lines, pose, now, pillars=None):
        """lines: Draufsicht bool (True = gelb oder Säule), pillars: nur die Säulen (bool)
        oder None. Rückgabe: lines plus ergänzte Lücken (bool) und nur die ergänzten Pixel
        (für das Debug-Bild)."""
        v = self.v
        self.frames = [f for f in self.frames if now - f[0] <= self.hold]
        mem = np.zeros((v.bh, v.bw), np.uint8)
        for _, old_pose, old in self.frames:
            if abs(math.remainder(pose[2] - old_pose[2], 2 * math.pi)) > self.max_turn:
                continue
            mem |= cv2.warpAffine(old, self._affine(pose, old_pose), (v.bw, v.bh),
                                  flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        if not self.frames or now - self.frames[-1][0] >= self.every:
            keep = lines if pillars is None else lines & ~pillars
            self.frames.append((now, pose, keep.astype(np.uint8)))
        near = cv2.dilate(lines.astype(np.uint8), self.kernel) > 0
        added = (mem > 0) & ~near & v.valid
        return lines | added, added


def base_to_odom(pts, pose):
    x0, y0, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x0 + c * pts[:, 0] - s * pts[:, 1], y0 + s * pts[:, 0] + c * pts[:, 1]], 1)


def odom_to_base(pts, pose):
    x0, y0, yaw = pose
    dx, dy = pts[:, 0] - x0, pts[:, 1] - y0
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)


def heading_along(pts, dist=0.5):
    """Richtung (rad) vom ersten Punkt zum Punkt `dist` m weiter auf dem Weg."""
    q = _ahead(pts, dist)
    return math.atan2(q[1], q[0])


def dist_to_polyline(pts, line):
    """Abstand jedes Punkts (N, 2) zum Linienzug line (M, 2), M >= 2."""
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.einsum('nmk,mk->nm', pts[:, None] - a[None], ab) / \
        np.maximum(np.einsum('mk,mk->m', ab, ab), 1e-12)
    q = a[None] + np.clip(t, 0.0, 1.0)[..., None] * ab[None]
    return np.hypot(*(pts[:, None] - q).transpose(2, 0, 1)).min(1)


def smooth_path(pts, win):
    """Gleitender Mittelwert über win Punkte (das Skelett ist pixelig)."""
    pts = np.asarray(pts, float)
    if len(pts) < 3 or win < 2:
        return pts
    win = min(win, len(pts))
    p = np.pad(pts, ((win // 2, win - 1 - win // 2), (0, 0)), mode='edge')
    k = np.ones(win) / win
    return np.stack([np.convolve(p[:, i], k, mode='valid') for i in range(2)], 1)


def angle_diff_signed(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def angle_diff(a, b):
    return abs(angle_diff_signed(a, b))


def _corridor(v, width):
    """Spalten je width m links/rechts der Mitte (vor dem Roboter)."""
    c = v.bw // 2
    return max(0, c - int(width * v.s)), c, min(v.bw, c + int(width * v.s))


def find_wall(v, lines, width=1.3, gap=0.3, min_len=0.2, tol=0.3, look=2.0, min_look=0.4,
              hidden=None):
    """Sackgasse? Linie links und rechts der Fahrspur vom Roboter aus nach vorne verfolgen
    (Lücken < gap m überbrücken). Wand vermutet, wenn beide >= min_len m lang sind, auf
    gleicher Höhe enden (< tol m) und dahinter auf look m keine Linie ist, soweit sichtbar
    (mind. min_look m). Gesucht wird je width m links/rechts der Mitte. Bei Kreuzungen
    und Kurven kommt hinter den Enden wieder eine Linie.

    lines: Draufsicht bool (True = Linie). hidden: verdeckte Draufsicht (bool, z.B. hinter
    einer Person) oder None; ist dahinter etwas verdeckt, keine Wand (die Linien enden dann
    nur scheinbar). Rückgabe None oder dict mit 'x' (Abstand der Linienenden vor der Kamera,
    m) und Zeilen/Spalten für das Debug-Bild."""
    s = v.s
    c0, c, c1 = _corridor(v, width)

    def end_row(cols):
        rows = np.flatnonzero(lines[:, cols].any(1))      # Zeilen mit Linie (klein = weit)
        if len(rows) == 0:
            return None
        start = end = rows[-1]                            # nächstes Linienstück
        for r in rows[::-1][1:]:
            if end - r > gap * s:
                break                                     # Lücke zu groß: Linie zu Ende
            end = r
        return end if start - end >= min_len * s else None

    el, er = end_row(slice(c0, c)), end_row(slice(c, c1))
    if el is None or er is None or abs(el - er) > tol * s:
        return None
    top = min(el, er)                                     # weiter entferntes Ende
    r0 = max(0, top - int(look * s))                      # oben endet die Draufsicht
    if top - r0 < min_look * s or v.valid[r0:top, c0:c1].mean() < 0.8:
        return None                                       # dahinter zu wenig zu sehen
    if hidden is not None and hidden[r0:top, c0:c1].any():
        return None                                       # dahinter verdeckt eine Person
    if lines[r0:top, c0:c1].any():
        return None                                       # dahinter neue Linie
    return {'x': float(v.row_x[(el + er) // 2]), 'rows': (int(el), int(er)), 'cols': (c0, c1),
            'look': r0}


def line_beyond(v, lines, x, width=1.3, look=2.0):
    """Ist von x bis x + look m vor der Kamera (soweit sichtbar) eine Linie zu sehen?"""
    c0, _, c1 = _corridor(v, width)
    r1 = int(np.clip(v.x_to_row(x), 0, v.bh))
    r0 = int(np.clip(v.x_to_row(x + look), 0, v.bh))
    return bool(lines[r0:r1, c0:c1].any())


def main():
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PoseStamped, TwistStamped
    from nav_msgs.msg import Odometry, Path
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool
    from vision_msgs.msg import Detection2DArray

    class SpurFolgen(Node):
        def __init__(self):
            super().__init__('lane_follower')
            p = lambda n, v: self.declare_parameter(n, v).value  # noqa: E731
            # Kamera (warehouse_with_turtlebot.launch.py: 0.20 m über base_link,
            # base_link 0.01 m über dem Boden, waagrecht, 60° FOV)
            self.cam = dict(cam_height=p('cam_height', 0.21), cam_pitch=p('cam_pitch', 0.0),
                            hfov=p('hfov', 1.0472), x_min=p('x_min', 0.5),
                            x_max=p('x_max', 3.0), y_range=p('y_range', 1.5),
                            px_per_m=p('px_per_m', 100))
            self.cam_x = p('cam_x', 0.08)                 # Kamera vor base_link (m)
            self.min_radius = p('min_radius', 0.39)       # halbe Mindest-Spurbreite (m)
            # Fahren
            self.drive = p('drive', True)                 # False: nur Debug-Bild
            self.v_max = p('v_max', 0.22)                 # m/s (Burger max. 0.22)
            self.w_max = p('w_max', 1.5)                  # rad/s
            self.w_turn = p('w_turn', 0.8)                # rad/s beim Drehen auf der Stelle
            self.lookahead = p('lookahead', 0.8)          # Pure Pursuit, m ab base_link
            self.slowdown = p('slowdown', 0.5)            # je größer, desto langsamer in Kurven
            self.smoothing = p('smoothing', 0.6)          # Krümmungsfilter: 0 = aus, ->1 = stark
            self.acc = p('acc', 0.5)                      # max. Beschleunigung/Bremsung (m/s²)
            self.smooth_m = p('smooth_path', 0.15)        # Weg über so viele m glätten
            self.lost_timeout = p('lost_timeout', 0.7)    # s ohne Maske -> anhalten
            self.max_dev = p('max_dev', 0.25)             # neuer Weg weicht mehr ab (m): verwerfen
            self.dev_check_len = p('dev_check_len', 1.2)  # ... geprüft auf so vielen m
            self.occl_hold = p('occl_hold', 0.5)          # Personenbox so lange (s) behalten
            self.line_hold = p('line_hold', 4.0)          # Linien so lange (s) merken, 0 = aus
            self.line_clear = p('line_clear', 0.1)        # gespeicherter Weg näher an Linie: kürzen
            # Kreuzung
            self.confirm = p('confirm', 4)                # Kreuzung in so vielen ...
            self.window = p('confirm_window', 6)          # ... der letzten Bilder sehen
            self.exit_drive = p('exit_drive', 0.5)        # m hinter dem Mittelpunkt, dann FOLGEN
            self.choose_dist = p('choose_dist', 0.5)      # so weit vor dem Mittelpunkt wählen
            self.turn_in_place = p('turn_in_place', 100.0)  # Ausgang spitzer (Grad): halten+drehen
            self.revisit_dist = p('revisit_dist', 1.5)    # erledigte Kreuzung so viele m gesperrt
            seed = p('seed', -1)                          # < 0: zufällig
            self.rng = np.random.default_rng(None if seed < 0 else seed)
            # Wand (Sackgasse)
            self.wall_on = p('wall', True)                # False: keine Wand-Erkennung
            self.wall_args = dict(width=p('wall_width', 1.3),  # Linien je so weit l/r suchen (m)
                                  tol=p('wall_tol', 0.3),      # Enden höchstens so weit versetzt
                                  look=p('wall_look', 2.0))    # dahinter so weit keine Linie (m)
            self.wall_time = p('wall_time', 1.0)          # mind. so lange (s) vermuten, dann WAND
            self.wall_stop = p('wall_stop', 0.3)          # so weit vor den Linienenden drehen (m)
            self.end_turn_time = p('end_turn_time', 3.0)  # s am Wegende stehen, dann 180° (0: aus)
            # Weg für person_stop veröffentlichen (Kreuzungen bis 3 m voraus + Haltepunkt)
            self.path_pub_len = p('path_publish_length', 3.5)   # m ab dem Roboter

            self.bridge = CvBridge()
            self.view = None              # Draufsicht, beim ersten Bild angelegt
            self.memory = None            # LinienGedaechtnis, beim ersten Bild angelegt
            self.overlay = None
            self.pose = None              # (x, y, yaw) aus /odom
            self.odometer = 0.0           # gefahrene Strecke (m)
            self.last_mask = 0.0
            self.state = FOLLOW
            self.path = None              # gespeicherter Weg (N, 2), Odometrie
            self.path_i = 0               # Fortschritt auf self.path
            self.rejected = None          # zuletzt verworfener Weg (Odometrie), Debug-Bild
            self.trimmed = None           # zuletzt abgeschnittener Teil (Odometrie), Debug-Bild
            self.boxes = []               # Personen (cx, cy, w, h) im Kamerabild, zuletzt erkannt
            self.boxes_t = -math.inf      # ... zu dieser Zeit
            self.hist = []                # Kreuzungen der letzten Bilder (Odometrie) oder None
            self.visited = []             # erledigte Kreuzungen: (Mitte Odometrie, odometer)
            self.junc = None              # gespeicherte Kreuzung, siehe store_junction()
            self.wall = None              # gespeicherte Wand, siehe store_wall()
            self.wall_cand = None         # vermutete Wand, siehe update_wall()
            self.end_since = None         # seit wann am Ende des gespeicherten Wegs
            self.k_filt = 0.0             # geglättete Krümmung
            self.v_cmd = 0.0              # zuletzt gesendete Geschwindigkeit
            self.lock = threading.Lock()  # Bild-Thread und Fahr-Thread

            self.pub_cmd = self.create_publisher(TwistStamped, '/cmd_vel', 10)
            self.pub_dbg = self.create_publisher(Image, '/lane/birdseye', 10)
            self.pub_path = self.create_publisher(Path, p('path_topic', '/lane/path'), 10)
            # Zwei Threads: Bilder (langsam) und Fahren (20 Hz) blockieren sich nicht.
            g_img, g_drive = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
            self.create_subscription(Odometry, p('odom_topic', '/odom'), self.on_odom, 10,
                                     callback_group=g_drive)
            self.create_subscription(Image, p('overlay_topic', '/yellow_lines/overlay'),
                                     self.on_overlay, 1, callback_group=g_img)
            self.create_subscription(Image, p('mask_topic', '/yellow_lines/mask'),
                                     self.on_mask, 1, callback_group=g_img)  # neuestes Bild
            self.create_subscription(Detection2DArray,
                                     p('detections_topic', '/person_detector/detections'),
                                     self.on_detections, 10, callback_group=g_img)
            self.create_subscription(Bool, p('turn_around_topic', '/person_stop/turn_around'),
                                     self.on_turn_around, 10, callback_group=g_drive)
            self.create_timer(0.05, self.on_timer, callback_group=g_drive)
            self.get_logger().info(f'Spurfolge bereit, drive={self.drive}, seed={seed}')

        # --- Eingänge ---
        def on_odom(self, msg):
            q = msg.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
            if self.pose is not None:
                self.odometer += math.hypot(pose[0] - self.pose[0], pose[1] - self.pose[1])
            self.pose = pose

        def on_turn_around(self, msg):
            with self.lock:
                if msg.data and self.state == FOLLOW and self.pose is not None:
                    self.start_turn('person_stop: gemeinsames Stück ohne Fenster')

        def on_detections(self, msg):
            boxes = [(d.bbox.center.position.x, d.bbox.center.position.y,
                      d.bbox.size_x, d.bbox.size_y) for d in msg.detections]
            if boxes:
                self.boxes, self.boxes_t = boxes, self.now()

        def occlusion(self, shape):
            """Teil der Draufsicht (bool), den erkannte Personen verdecken: ihre Boxen im
            Kamerabild (gleiche Größe wie die Maske), in die Draufsicht projiziert. Dahinter kann
            eine Linie fehlen. None, wenn dort nichts verdeckt ist oder die letzte Erkennung
            älter als occl_hold s ist."""
            if self.now() - self.boxes_t > self.occl_hold:
                return None
            img = np.zeros(shape, np.uint8)
            for cx, cy, w, h in self.boxes:
                cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)),
                              (int(cx + w / 2), int(cy + h / 2)), 255, -1)
            occl = (self.view.warp(img, nearest=True) > 0) & self.view.valid
            return occl if occl.sum() >= 20 else None

        def on_overlay(self, msg):
            self.overlay = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def send(self, v, w):
            self.v_cmd = float(v)
            if not self.drive:
                return
            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = 'base_link'
            cmd.twist.linear.x = self.v_cmd
            cmd.twist.angular.z = float(np.clip(w, -self.w_max, self.w_max))
            self.pub_cmd.publish(cmd)

        def send_turn(self, err):
            """Auf der Stelle um err (rad) drehen, kurz vor dem Ziel langsamer."""
            self.send(0.0, math.copysign(min(self.w_turn, max(0.15, 2 * abs(err))), err))

        def set_state(self, s):
            if s != self.state:
                self.get_logger().info(f'{self.state} -> {s}')
            self.state = s
            self.wall_cand = None

        # --- Pro Kamerabild: Weg erkennen ---
        def on_mask(self, msg):
            try:
                self.process_mask(msg)
            except Exception:                                   # nie mit altem Befehl weiterfahren
                self.send(0.0, 0.0)
                self.get_logger().error('Fehler bei der Bildverarbeitung, halte an:\n' +
                                        traceback.format_exc())

        def process_mask(self, msg):
            mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
            if self.view is None:
                self.view = Draufsicht(mask.shape[1], mask.shape[0], **self.cam)
            v = self.view
            bird = v.warp(mask, nearest=True)
            lines = bird > 127                                  # Linien und Säulen
            pillars = bird == PILLAR_VALUE
            # Abstand (px) zu den in diesem Bild gesehenen Bodenlinien, ohne Säulen/Gedächtnis
            dt_seen = np.minimum(cv2.distanceTransform(
                (~(lines & ~pillars)).astype(np.uint8), cv2.DIST_L2, 5), 10 * v.s)
            # Lücken in kurz vorher gesehenen Linien füllen (Person darauf, nicht erkannt).
            pose, added = self.pose, None
            if pose is not None and self.line_hold > 0:
                if self.memory is None:
                    self.memory = LinienGedaechtnis(v, self.cam_x, self.line_hold)
                lines, added = self.memory.fill(lines, pose, self.now(), pillars)
            occl = self.occlusion(mask.shape)
            # Hinter einer Person fehlt die Linie: dort ist nichts gesehen (wie außerhalb des
            # Bildes), sonst führt der Weg durch die Lücke aus der Spur.
            way = find_way(v, lines, self.min_radius, hidden=occl)
            wall = find_wall(v, lines, hidden=occl, **self.wall_args) if self.wall_on else None
            seen = v.valid if occl is None else v.valid & ~occl
            n = int(self.smooth_m * v.s)                        # Weg und Ausgänge glätten
            way['path'] = smooth_path(way['path'], n)
            way['exits'] = [smooth_path(e, n) for e in way['exits']]
            with self.lock:
                self.last_mask = self.now()
                if self.pose is None:
                    self.get_logger().warn('keine /odom-Daten', throttle_duration_sec=2)
                elif self.state in (FOLLOW, WALL):
                    # Gespeicherter Weg über eine jetzt sichtbare Linie: davor kürzen. In FOLGEN
                    # gewinnt dann der neue Weg, an der Wand wird vor der Linie gedreht.
                    self.trim_path(way['dt'], seen)
                    if self.state == FOLLOW and not (
                            self.wall_on and self.update_wall(wall, lines)):
                        self.update_follow(way, occl is not None)
                elif self.state == JUNCTION:
                    self.refine_junction(way, dt_seen, seen)   # sonst neuen Weg verwerfen
                    self.trim_path(dt_seen, seen)   # auch hier nie über eine sichtbare Linie
                    if self.trimmed is not None and self.junc is not None and \
                            self.junc['phase'] in ('anfahren', 'mitte'):
                        self.forget_junction('Linie vor dem Mittelpunkt')   # nicht erreichbar
                dbg = self.render_debug(way, wall, occl, added)
            img = self.bridge.cv2_to_imgmsg(dbg, 'bgr8')
            img.header = msg.header
            self.pub_dbg.publish(img)

        def to_odom(self, px):
            return base_to_odom(self.view.px_to_base(px, self.cam_x), self.pose)

        def update_follow(self, way, occluded=False):
            """occluded: eine Person verdeckt einen Teil der Draufsicht (Weg-Check an)."""
            obs = None                                          # Kreuzung in diesem Bild
            if way['node'] is not None and self.wall_cand is None:   # nicht bei vermuteter Wand
                node = self.to_odom(way['node'])[0]
                if not self.recently_visited(node):
                    obs = (node, [self.to_odom(e) for e in way['exits']])
            self.hist = (self.hist + [obs])[-self.window:]
            if obs is not None:
                exits = self.confirmed(obs)
                if exits is not None:
                    self.store_junction(self.to_odom(way['path']), obs[0], exits)
                    return
            # Neuer Weg ersetzt den gespeicherten, wenn er mindestens so weit reicht.
            if len(way['path']) < 2:
                return
            new = self.to_odom(way['path'])
            self.rejected = None
            if self.path is None or path_length(new) >= self.rest_length() - 0.2:
                dev = self.deviation(new) if occluded else 0.0
                if dev > self.max_dev:
                    self.rejected = new
                    self.get_logger().warn(
                        f'Person verdeckt die Spur, neuer Weg weicht {dev:.2f} m vom '
                        f'gespeicherten ab, verworfen', throttle_duration_sec=1.0)
                    return
                self.path, self.path_i = new, 0

        def near_line(self, pts, dt, seen):
            """Indizes der Punkte (Odometrie), die im gesehenen Bereich näher als line_clear m
            an einer Linie liegen (dt: Abstand zur Linie in px)."""
            v = self.view
            px = np.round(v.base_to_px(odom_to_base(pts, self.pose), self.cam_x)).astype(int)
            inside = (px[:, 0] >= 0) & (px[:, 0] < v.bh) & (px[:, 1] >= 0) & (px[:, 1] < v.bw)
            r, c = np.clip(px[:, 0], 0, v.bh - 1), np.clip(px[:, 1], 0, v.bw - 1)
            return np.flatnonzero(inside & seen[r, c] & (dt[r, c] < self.line_clear * v.s))

        def trim_path(self, dt, seen):
            """Gespeicherten Weg vor der ersten Stelle abschneiden, an der er einer jetzt
            sichtbaren Linie näher als line_clear m kommt (dt: Abstand zur Linie in px aus
            find_way, seen: gesehene Draufsicht ohne Verdecktes). Ein Weg, der einmal falsch
            gespeichert wurde (z.B. durch die Lücke hinter einer Person), wird sonst nie
            ersetzt: Ein richtiger neuer Weg ist oft kürzer und gilt erst, wenn er mindestens
            so weit reicht. find_way hält selbst clear_min (0.2 m) Abstand."""
            self.trimmed = None
            if self.path is None or dt is None or len(self.path) - self.path_i < 2:
                return
            rest = self.path[self.path_i:]
            bad = self.near_line(rest, dt, seen)
            if not len(bad):
                return
            k = max(int(bad[0]), 1)
            self.trimmed = rest[k - 1:]
            self.path, self.path_i = rest[:k], 0
            ahead = float(np.hypot(*odom_to_base(rest[k - 1:k], self.pose)[0]))
            self.get_logger().warn(
                f'Gespeicherter Weg kommt {ahead:.2f} m voraus einer Linie zu nahe, gekürzt',
                throttle_duration_sec=1.0)

        def deviation(self, new):
            """Größte Abweichung (m) des neuen Wegs vom gespeicherten, auf den ersten
            dev_check_len m und nur so weit, wie der gespeicherte Weg noch reicht (abzüglich
            0.3 m). Dahinter darf der neue Weg neu sein. Ist der gespeicherte Weg fast zu Ende,
            wird nichts geprüft: dann übernimmt der Roboter jeden neuen Weg."""
            if self.path is None:
                return 0.0
            old = self.path[self.path_i:]
            if len(old) < 2:
                return 0.0
            # Weg vom Roboter aus messen (der neue beginnt erst am Bildrand)
            s_new = np.r_[0.0, np.cumsum(np.hypot(*np.diff(new, axis=0).T))]
            s_new += float(np.hypot(*odom_to_base(new[:1], self.pose)[0]))
            check = s_new <= min(self.dev_check_len, self.rest_length() - 0.3)
            if not check.any():
                return 0.0
            return float(dist_to_polyline(new[check], old).max())

        def recently_visited(self, node):
            """Kreuzung (< 0.8 m) erst vor weniger als revisit_dist m Fahrt erledigt? Verhindert,
            dass sie beim Ausfahren gleich nochmal gespeichert wird. Kommt der Roboter später
            zurück (z.B. nach einer Sackgasse), zählt sie wieder als Kreuzung."""
            self.visited = [(q, odo) for q, odo in self.visited
                            if self.odometer - odo < self.revisit_dist]
            return any(np.hypot(*(node - q)) < 0.8 for q, _ in self.visited)

        def confirmed(self, obs):
            """Kreuzung bestätigt, wenn sie in >= confirm der letzten Bilder an derselben Stelle
            (< 0.5 m) war. Ausgänge: nur die, die in >= 2/3 dieser Bilder in derselben Richtung
            (< 30°) zu sehen waren (Ausgänge durch Lücken in einer Linie fallen so weg).
            Rückgabe: Ausgänge oder None."""
            node, exits = obs
            same = [h for h in self.hist if h is not None and np.hypot(*(h[0] - node)) < 0.5]
            if len(same) < self.confirm:
                return None
            keep = []
            for e in exits:
                hd = heading_along(e)
                n = sum(any(angle_diff(heading_along(f), hd) < 0.5 for f in h[1]) for h in same)
                if 3 * n >= 2 * len(same):
                    keep.append(e)
            return keep if len(keep) >= 2 else None

        def refine_junction(self, way, dt_seen, seen):
            """Beim Anfahren die gespeicherte Kreuzung mit dem abgleichen, was aus der Nähe
            besser zu sehen ist. Gespeichert wird sie oft, bevor alle Linien dahinter im Bild
            sind; dann kann ein Ausgang falsch sein oder fehlen.
              - Mittelpunkt und Verlauf der Ausgänge nachführen (nächste Richtung, < 60°).
              - Neue Ausgänge kommen dazu, wenn sie wie beim Speichern bestätigt sind.
              - Ausgänge, die in 3 Bildern in Folge über eine sichtbare Linie führen, fallen
                weg (dt_seen: Abstand zu den Linien in diesem Bild in px, seen: Gesehenes)."""
            j = self.junc
            if j is None or j['phase'] != 'anfahren':
                return
            obs = None
            if way['node'] is not None:
                node = self.to_odom(way['node'])[0]
                if np.hypot(*(node - j['node'])) <= 0.6 and \
                        odom_to_base(node[None], self.pose)[0, 0] >= 0.8:
                    obs = (node, [self.to_odom(e) for e in way['exits']])
                # sonst: andere Kreuzung / schon zu nah
            self.hist = (self.hist + [obs])[-self.window:]
            if obs is not None:
                node, new = obs

                def diff(e, f):
                    return angle_diff(heading_along(e), heading_along(f))
                for k, e in enumerate(j['exits']):
                    best = min(new, key=lambda f: diff(e, f))
                    j['exits'][k] = best if diff(e, best) < math.radians(60) \
                        else e + (node - j['node'])
                for f in self.confirmed(obs) or []:
                    if all(diff(e, f) >= math.radians(60) for e in j['exits']):
                        j['exits'].append(f)
                        j['bad'].append(0)
                        self.log_exits('Neuer Ausgang an der Kreuzung', [f])
                j['node'] = node
                self.path, self.path_i = np.vstack([self.to_odom(way['path']), node[None]]), 0
            j['bad'] = [n + 1 if len(self.near_line(e, dt_seen, seen)) else 0
                        for n, e in zip(j['bad'], j['exits'])]
            if max(j['bad']) >= 3:
                self.log_exits('Ausgang führt über eine Linie, verworfen',
                               [e for n, e in zip(j['bad'], j['exits']) if n >= 3])
                keep = [k for k, n in enumerate(j['bad']) if n < 3]
                j['exits'] = [j['exits'][k] for k in keep]
                j['bad'] = [j['bad'][k] for k in keep]
                if not keep:
                    self.forget_junction('kein Ausgang übrig')

        def log_exits(self, text, exits):
            rel = ', '.join(
                f'{math.degrees(angle_diff_signed(heading_along(e), self.pose[2])):+.0f}°'
                for e in exits)
            self.get_logger().info(f'{text} ({rel}, links positiv)')

        def forget_junction(self, why):
            """Gespeicherte Kreuzung war falsch: zurück zu FOLGEN, dort wird neu gesucht."""
            self.get_logger().warn(f'Kreuzung verworfen: {why}')
            self.junc, self.hist = None, []
            self.set_state(FOLLOW)

        def store_junction(self, path, node, exits):
            # bad: so viele Bilder in Folge führt der Ausgang über eine Linie
            self.junc = {'node': node, 'exits': exits, 'choice': None, 'phase': 'anfahren',
                         'heading': None, 'start': None, 'bad': [0] * len(exits)}
            self.path, self.path_i = np.vstack([path, node[None]]), 0
            self.hist = []
            rel = ', '.join(
                f'{math.degrees(angle_diff_signed(heading_along(e), self.pose[2])):+.0f}°'
                for e in exits)
            self.get_logger().info(
                f'Kreuzung gespeichert: Mitte ({node[0]:.2f}, {node[1]:.2f}), '
                f'{len(exits)} Ausgänge ({rel}, links positiv); neue Wege werden bis nach der '
                f'Kreuzung verworfen')
            self.set_state(JUNCTION)

        def update_wall(self, wall, lines):
            """Wand bestätigen: Nach dem Erkennen (find_wall) darf hinter den gespeicherten
            Linienenden keine Linie auftauchen, bis der ganze Bereich dahinter (wall_look m)
            im Bild war und mind. wall_time s vergangen sind. Die Enden selbst müssen dann
            nicht mehr zu sehen sein (beim Näherkommen verschwinden die Seitenlinien
            seitlich aus dem Bild). Rückgabe True, wenn jetzt WAND."""
            t, c, a = self.now(), self.wall_cand, self.wall_args
            if c is not None:
                x = odom_to_base(c['pos'][None], self.pose)[0, 0] - self.cam_x   # vor Kamera
                x += a['tol'] / 2 + 0.1                         # Abstand zu den Linienenden
                if line_beyond(self.view, lines, x, a['width'], a['look']):
                    c = self.wall_cand = None                   # dahinter doch eine Linie
                elif x + a['look'] <= self.view.x_max:
                    c['full'] = True                            # alles dahinter gesehen
                elif c.get('odo') is None or self.odometer - c['odo'] > 0.05:
                    c['odo'], c['still'] = self.odometer, t  # fährt noch: näher kommt mehr ins Bild
                elif t - c['still'] >= self.wall_time:
                    # Steht still (kein Weg mehr, z.B. Querlinie oder Ecke): näher kommt er nicht,
                    # das Sichtbare hinter den Enden (find_wall: mind. min_look) muss reichen.
                    c['full'] = True
            if wall is not None:
                pos = base_to_odom(np.array([[wall['x'] + self.cam_x, 0.0]]), self.pose)[0]
                if c is None or np.hypot(*(pos - c['pos'])) > 0.5:
                    c = self.wall_cand = {'t0': t, 'full': False}
                c['pos'] = pos
            if c is None or not c['full'] or t - c['t0'] < self.wall_time:
                return False
            self.store_wall(c['pos'])
            return True

        def store_wall(self, pos):
            """Weg bis wall_stop m vor den Linienenden kürzen, dort wird gedreht."""
            stop = odom_to_base(pos[None], self.pose)[0, 0] - self.wall_stop
            if self.path is not None:
                rest = self.path[self.path_i:]
                far = np.flatnonzero(odom_to_base(rest, self.pose)[:, 0] >= stop)
                self.path, self.path_i = (rest[:far[0]] if len(far) else rest), 0
            self.wall = {'pos': pos, 'phase': 'anfahren', 'yaw': None}
            self.hist = []
            self.get_logger().info(f'Wand (Sackgasse) {stop + self.wall_stop:.2f} m voraus, '
                                   f'fahre bis {self.wall_stop:.2f} m davor und drehe um')
            self.set_state(WALL)

        # --- Timer: fahren ---
        def on_timer(self):
            with self.lock:
                if self.pose is None or self.view is None:
                    return
                if self.state == JUNCTION:
                    self.drive_junction()
                elif self.state == WALL:
                    self.drive_wall()
                elif self.now() - self.last_mask > self.lost_timeout:
                    self.send(0.0, 0.0)                         # keine Masken mehr
                else:
                    self.check_path_end(self.follow_path())
                self.publish_path()

        def check_path_end(self, rest):
            """Am Ende des gespeicherten Wegs (rest: Reststrecke aus follow_path) mind.
            end_turn_time s ohne neuen Weg: um 180° drehen wie an einer Wand (drive_wall,
            Phase drehen). Nur wenn ein Weg gespeichert war, nicht beim Start ohne Weg."""
            if self.end_turn_time <= 0.0 or self.path is None or rest > 0.1:
                self.end_since = None
                return
            t = self.now()
            if self.end_since is None:
                self.end_since = t
                return
            if t - self.end_since < self.end_turn_time:
                return
            self.end_since = None
            self.start_turn(f'Weg zu Ende, seit {self.end_turn_time:.1f} s kein neuer Weg')

        def start_turn(self, why):
            """Auf der Stelle um 180° drehen (drive_wall, Phase drehen), dann FOLGEN."""
            self.wall = {'pos': np.array(self.pose[:2], dtype=float), 'phase': 'drehen',
                         'yaw': self.pose[2] + math.pi}
            self.wall_cand, self.hist, self.end_since = None, [], None
            self.get_logger().info(f'{why}: drehe um 180°')
            self.set_state(WALL)

        def publish_path(self):
            """Gespeicherten Weg ab dem Roboter (path_i) bis path_pub_len m als nav_msgs/Path
            im Frame odom senden; leer, wenn keiner gespeichert ist oder keine Masken kommen."""
            msg = Path()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'odom'
            lost = self.state == FOLLOW and self.now() - self.last_mask > self.lost_timeout
            if self.path is not None and len(self.path) >= 2 and not lost:
                rest = self.path[self.path_i:]
                steps = np.hypot(*np.diff(rest, axis=0).T)
                keep = int(np.searchsorted(np.cumsum(steps), self.path_pub_len)) + 2
                for x, y in rest[:keep]:
                    ps = PoseStamped()
                    ps.header = msg.header
                    ps.pose.position.x, ps.pose.position.y = float(x), float(y)
                    ps.pose.orientation.w = 1.0
                    msg.poses.append(ps)
            self.pub_path.publish(msg)

        def rest_length(self):
            if self.path is None:
                return 0.0
            pb = odom_to_base(self.path[self.path_i:], self.pose)
            return path_length(pb) + float(np.hypot(*pb[0]))

        def follow_path(self):
            """Pure Pursuit auf self.path, Krümmung geglättet, Beschleunigung begrenzt.
            Rückgabe: Reststrecke (m)."""
            if self.path is None or len(self.path) < 2:
                self.send(0.0, 0.0)
                return 0.0
            pb = odom_to_base(self.path, self.pose)
            d = np.hypot(pb[:, 0], pb[:, 1])
            self.path_i += int(np.argmin(d[self.path_i:self.path_i + 50]))   # nur vorwärts
            rest = path_length(pb[self.path_i:]) + d[self.path_i]
            if rest < 0.05 or (self.path_i == len(pb) - 1 and pb[-1, 0] < 0.02):
                self.send(0.0, 0.0)                             # Wegende: anhalten
                return 0.0
            far = np.flatnonzero(d[self.path_i:] >= self.lookahead)
            tx, ty = pb[self.path_i + far[0]] if len(far) else pb[-1]
            if tx <= 0.05:                                      # Ziel neben/hinter dem Roboter
                self.k_filt = 0.0
                self.send(0.0, math.copysign(self.w_turn, ty))
                return rest
            k = 2 * ty / (tx * tx + ty * ty)
            a = self.smoothing
            self.k_filt = a * self.k_filt + (1 - a) * k         # gegen Zittern
            v = self.v_max / (1 + self.slowdown * abs(self.k_filt))
            v = min(v, max(0.05, math.sqrt(2 * self.acc * rest)))   # weich zum Wegende bremsen
            dv = self.acc * 0.05                                # Timer-Takt 0.05 s
            v = float(np.clip(v, self.v_cmd - dv, self.v_cmd + dv))
            self.send(v, v * self.k_filt)
            return rest

        def drive_junction(self):
            """Phasen: anfahren -> (Wahl) -> ausfahren, bei spitzen Ausgängen
            anfahren -> (Wahl) -> mitte -> drehen -> ausfahren."""
            j = self.junc
            nb = odom_to_base(j['node'][None], self.pose)[0]   # Mittelpunkt relativ zum Roboter
            dist = math.hypot(*nb)
            at_node = dist < 0.06 or nb[0] <= 0.03              # erreicht (oder daneben)
            if j['phase'] == 'anfahren':
                if not (at_node or dist <= self.choose_dist):
                    self.follow_path()
                    return
                k = int(self.rng.integers(len(j['exits'])))      # gleich verteilt
                ex = j['exits'][k]
                heading = heading_along(ex)
                rel = math.degrees(angle_diff_signed(heading, self.pose[2]))
                sharp = abs(rel) > self.turn_in_place
                j.update(choice=k, heading=heading, phase='mitte' if sharp else 'ausfahren')
                if not sharp:                                    # Rest bis zur Mitte + Ausgang:
                    self.path = np.vstack([self.path[self.path_i:], ex])   # Bogen
                    self.path_i = 0
                self.get_logger().info(
                    f'Wähle zufällig Ausgang {k + 1} von {len(j["exits"])} ({rel:+.0f}° zur '
                    f'Fahrtrichtung, {dist:.2f} m vor dem Mittelpunkt)' +
                    (', halte dort und drehe' if sharp else ''))
            if j['phase'] == 'mitte':
                if not at_node:
                    self.follow_path()
                    return
                self.path, self.path_i = j['exits'][j['choice']], 0
                j.update(phase='drehen', start=self.odometer)
            if j['phase'] == 'drehen':
                err = angle_diff_signed(j['heading'], self.pose[2])
                # Fertig, wenn ausgerichtet (~3°) oder schon losgefahren (Teleop, drive:=false)
                if abs(err) > 0.05 and self.odometer - j['start'] < 0.1:
                    self.send_turn(err)
                    return
                j.update(phase='ausfahren', start=self.odometer)
            # ausfahren: bis exit_drive m hinter dem Mittelpunkt, dann wieder FOLGEN
            rest = self.follow_path()
            if j['start'] is None and nb[0] <= 0.0:
                j['start'] = self.odometer                      # Mittelpunkt passiert
            if (j['start'] is not None and self.odometer - j['start'] >= self.exit_drive) \
                    or rest <= 0.0:
                self.visited.append((j['node'], self.odometer))
                self.junc, self.hist = None, []
                self.set_state(FOLLOW)

        def drive_wall(self):
            """Phasen: anfahren (gekürzten Weg zu Ende fahren) -> drehen (180° auf der Stelle)
            -> FOLGEN mit leerem Weg, der nächste erkannte Weg wird übernommen."""
            w = self.wall
            if w['phase'] == 'anfahren':
                if self.path is not None and len(self.path) >= 2 and self.follow_path() > 0.0:
                    return
                w.update(phase='drehen', yaw=self.pose[2] + math.pi)
                self.get_logger().info('Vor der Wand, drehe um 180°')
            err = angle_diff_signed(w['yaw'], self.pose[2])
            if abs(err) > 0.05:
                self.k_filt = 0.0
                self.send_turn(err)
                return
            self.send(0.0, 0.0)
            self.path, self.path_i, self.hist, self.wall = None, 0, [], None
            self.set_state(FOLLOW)

        # --- Debug-Bild ---
        def render_debug(self, way, wl, occl=None, added=None):
            """way: erkannter Weg (find_way), wl: Wand in diesem Bild (find_wall) oder None,
            occl: von Personen verdeckter Teil (occlusion) oder None, added: aus dem
            Liniengedächtnis ergänzte Linienpixel oder None."""
            v = self.view
            out = (v.warp(self.overlay) if self.overlay is not None
                   else np.zeros((v.bh, v.bw, 3), np.uint8))
            out[~v.valid] //= 3
            if occl is not None:                                # verdeckt: blau getönt
                out[occl] = out[occl] // 2 + np.array([120, 0, 0], np.uint8)
            if added is not None and added.any():               # ergänzte Linie: orange
                out[added] = (0, 128, 255)
            draw_way(out, way, s=v.s)                           # erkannt: Kreise, Weg, Kreuzung
            text = self.state
            if occl is not None:
                text += ' Person verdeckt'
            if added is not None and added.any():
                text += ' Linie ergaenzt'
            if wl is not None:                                  # Wand in diesem Bild: rot
                (c0, c1), (el, er) = wl['cols'], wl['rows']
                cm = (c0 + c1) // 2
                cv2.line(out, (c0, el), (cm, el), (0, 0, 255), 2)
                cv2.line(out, (cm, er), (c1, er), (0, 0, 255), 2)
                cv2.rectangle(out, (c0, wl['look']), (c1, min(el, er)), (0, 0, 255), 1)
            if self.wall_cand is not None:
                text += f" Wand? {self.now() - self.wall_cand['t0']:.1f}s"
            if self.wall is not None:
                text += f" {self.wall['phase']}"
            if self.pose is not None:
                def to_px(pts):
                    return v.base_to_px(odom_to_base(pts, self.pose), self.cam_x)

                if self.path is not None:                       # gespeicherter Weg: weiß
                    polyline(out, to_px(self.path), (255, 255, 255), 1)
                if self.rejected is not None:                   # verworfener Weg: rot
                    polyline(out, to_px(self.rejected), (0, 0, 255), 2)
                    text += ' Weg verworfen'
                if self.trimmed is not None and len(self.trimmed) >= 2:   # gekürzt: rot
                    polyline(out, to_px(self.trimmed), (0, 0, 255), 2)
                    text += ' Weg gekuerzt'
                for wpos in [w['pos'] for w in (self.wall_cand, self.wall) if w is not None]:
                    c = to_px(wpos[None])[0]                    # vermutete/gespeicherte Wand
                    cv2.drawMarker(out, (int(c[1]), int(c[0])), (0, 0, 255),
                                   cv2.MARKER_TILTED_CROSS, 16, 2)
                j = self.junc
                if j is not None:                               # gespeicherte Ausgänge
                    for k, ex in enumerate(j['exits']):
                        polyline(out, to_px(ex), (255, 0, 255), 4 if k == j['choice'] else 1)
                    c = to_px(j['node'][None])[0]
                    cv2.drawMarker(out, (int(c[1]), int(c[0])), (255, 0, 255),
                                   cv2.MARKER_CROSS, 16, 2)
                    text += f" {j['phase']}"
                    if j['choice'] is not None:
                        text += f" Ausgang {j['choice'] + 1}/{len(j['exits'])}"
            cv2.putText(out, text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                        cv2.LINE_AA)
            return out

    rclpy.init()
    node = SpurFolgen()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.send(0.0, 0.0)  # beim Beenden stehen bleiben
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
