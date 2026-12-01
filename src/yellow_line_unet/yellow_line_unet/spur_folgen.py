"""Spurfolge zwischen den gelben Linien mit zufälliger Wahl an Kreuzungen.

Subscribes /yellow_lines/mask (mono8), /yellow_lines/overlay (bgr8), /odom,
publishes /cmd_vel (geometry_msgs/TwistStamped) and /lane/birdseye (bgr8 debug view).
  ros2 run yellow_line_unet spur_folgen
  ros2 run yellow_line_unet spur_folgen --ros-args -p drive:=false     # nur anschauen
  ros2 run yellow_line_unet spur_folgen --ros-args -p seed:=42         # Wahl reproduzierbar

Ablauf pro Kamerabild:
  1. Maske in die Draufsicht (Meter) bringen, Weg suchen (skelett.find_way): Skelett der
     freien Fläche = Mittelpunkte der einbeschriebenen Kreise. Liefert den Weg vom Roboter
     bis zur ersten Kreuzung und dort die Ausgänge.
  2. FOLGEN: Der Weg wird in Odometrie-Koordinaten gespeichert und per Pure Pursuit
     abgefahren. Ein neuer Weg ersetzt den gespeicherten nur, wenn er mindestens so weit
     reicht. So bleibt z.B. eine Kurve gespeichert, die seitlich aus dem Bild läuft.
     Ist der gespeicherte Weg zu Ende (Sackgasse, nichts mehr zu sehen), hält der Roboter.
  3. Wird dieselbe Kreuzung (>= 2 Ausgänge) in `confirm` der letzten `confirm_window`
     Bilder gesehen, werden Mittelpunkt und Ausgänge gespeichert -> KREUZUNG. Ab jetzt
     werden neu erkannte Wege verworfen (nur Lage/Verlauf derselben Kreuzung wird beim
     Anfahren genauer nachgeführt). Kurz vor dem Mittelpunkt (`choose_dist`) wird zufällig
     ein Ausgang gewählt (gleich verteilt, bei 2 also 50/50) und im Bogen durch den
     Mittelpunkt in ihn hineingefahren; nur bei sehr spitzen Ausgängen (> `turn_in_place`
     Grad) hält der Roboter am Mittelpunkt und dreht auf der Stelle. Nach `exit_drive` m
     hinter dem Mittelpunkt: FOLGEN, ab dann zählen neue Wege wieder.
  4. WAND (Sackgasse, find_wall): Enden die Linie links und rechts auf gleicher Höhe
     (< `wall_tol`) und ist dahinter keine Linie zu sehen, wird eine Wand vermutet. Taucht
     beim Näherkommen hinter diesen Enden auf `wall_look` m keine neue Linie auf (ganzer
     Bereich gesehen, mind. `wall_time` s), fährt der Roboter bis `wall_stop` m vor die
     Linienenden, dreht um 180° und folgt dann wieder der Spur. Steht er dabei mind.
     `wall_time` s still (kein Weg mehr, z.B. Querlinie oder Ecke), reicht der sichtbare Teil
     hinter den Enden. Solange eine Wand vermutet wird, werden keine Kreuzungen gespeichert.

Fahren: eigener Thread (20 Hz), unabhängig von der Bildverarbeitung. Pure Pursuit auf dem
geglätteten Weg, Krümmung tiefpassgefiltert, Beschleunigung begrenzt.
"""
import math
import threading

import cv2
import numpy as np

try:
    from .skelett import draw_way, find_way
except ImportError:                                        # als Einzeldatei gestartet
    from skelett import draw_way, find_way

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


def base_to_odom(pts, pose):
    x0, y0, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x0 + c * pts[:, 0] - s * pts[:, 1], y0 + s * pts[:, 0] + c * pts[:, 1]], 1)


def odom_to_base(pts, pose):
    x0, y0, yaw = pose
    dx, dy = pts[:, 0] - x0, pts[:, 1] - y0
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)


def path_length(pts):
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def heading_along(pts, dist=0.5):
    """Richtung (rad) vom ersten Punkt zum Punkt `dist` m weiter auf dem Weg."""
    d = np.cumsum(np.r_[0, np.hypot(*np.diff(pts, axis=0).T)])
    q = pts[min(int(np.searchsorted(d, dist)), len(pts) - 1)] - pts[0]
    return math.atan2(q[1], q[0])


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


def find_wall(v, lines, width=1.3, gap=0.3, min_len=0.2, tol=0.3, look=2.0, min_look=0.4):
    """Sackgasse? Linie links und rechts der Fahrspur vom Roboter aus nach vorne verfolgen
    (Lücken < gap m überbrücken). Wand vermutet, wenn beide >= min_len m lang sind, auf
    gleicher Höhe enden (< tol m) und dahinter auf look m keine Linie ist, soweit sichtbar
    (mind. min_look m). Gesucht wird je width m links/rechts der Mitte. Bei Kreuzungen
    und Kurven kommt hinter den Enden wieder eine Linie.

    lines: Draufsicht bool (True = Linie). Rückgabe None oder dict mit 'x' (Abstand der
    Linienenden vor der Kamera, m) und Zeilen/Spalten für das Debug-Bild."""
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
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Image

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
            # Kreuzung
            self.confirm = p('confirm', 4)                # Kreuzung in so vielen ...
            self.window = p('confirm_window', 6)          # ... der letzten Bilder sehen
            self.exit_drive = p('exit_drive', 0.5)        # m hinter dem Mittelpunkt, dann FOLGEN
            self.choose_dist = p('choose_dist', 0.5)      # so weit vor dem Mittelpunkt wählen
            self.turn_in_place = p('turn_in_place', 100.0)  # Ausgang spitzer (Grad): anhalten+drehen
            seed = p('seed', -1)                          # < 0: zufällig
            self.rng = np.random.default_rng(None if seed < 0 else seed)
            # Wand (Sackgasse)
            self.wall_on = p('wall', True)                # False: keine Wand-Erkennung
            self.wall_args = dict(width=p('wall_width', 1.3),  # Linien je so weit l/r suchen (m)
                                  tol=p('wall_tol', 0.3),      # Enden höchstens so weit versetzt
                                  look=p('wall_look', 2.0))    # dahinter so weit keine Linie (m)
            self.wall_time = p('wall_time', 1.0)          # mind. so lange (s) vermuten, dann WAND
            self.wall_stop = p('wall_stop', 0.3)          # so weit vor den Linienenden drehen (m)

            self.bridge = CvBridge()
            self.view = None              # Draufsicht, beim ersten Bild angelegt
            self.overlay = None
            self.pose = None              # (x, y, yaw) aus /odom
            self.odometer = 0.0           # gefahrene Strecke (m)
            self.last_mask = 0.0
            self.state = FOLLOW
            self.path = None              # gespeicherter Weg (N, 2), Odometrie
            self.path_i = 0               # Fortschritt auf self.path
            self.hist = []                # Kreuzungen der letzten Bilder (Odometrie) oder None
            self.visited = []             # erledigte Kreuzungen (Odometrie)
            self.junc = None              # gespeicherte Kreuzung, siehe store_junction()
            self.wall = None              # gespeicherte Wand, siehe store_wall()
            self.wall_cand = None         # vermutete Wand {'pos', 't0', 'last'}
            self.wall_seen = None         # Wand in diesem Bild (Debug)
            self.way = None               # letzter erkannter Weg (Debug)
            self.k_filt = 0.0             # geglättete Krümmung
            self.v_cmd = 0.0              # zuletzt gesendete Geschwindigkeit
            self.lock = threading.Lock()  # Bild-Thread und Fahr-Thread

            self.pub_cmd = self.create_publisher(TwistStamped, '/cmd_vel', 10)
            self.pub_dbg = self.create_publisher(Image, '/lane/birdseye', 10)
            # Zwei Threads: Bilder (langsam) und Fahren (20 Hz) blockieren sich nicht.
            g_img, g_drive = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
            self.create_subscription(Odometry, p('odom_topic', '/odom'), self.on_odom, 10,
                                     callback_group=g_drive)
            self.create_subscription(Image, p('overlay_topic', '/yellow_lines/overlay'),
                                     self.on_overlay, 1, callback_group=g_img)
            self.create_subscription(Image, p('mask_topic', '/yellow_lines/mask'),
                                     self.on_mask, 1, callback_group=g_img)  # neuestes Bild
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
            cmd.twist.linear.x = float(v)
            cmd.twist.angular.z = float(np.clip(w, -self.w_max, self.w_max))
            self.pub_cmd.publish(cmd)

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
                import traceback
                self.send(0.0, 0.0)
                self.get_logger().error('Fehler bei der Bildverarbeitung, halte an:\n' +
                                        traceback.format_exc())

        def process_mask(self, msg):
            mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
            if self.view is None:
                self.view = Draufsicht(mask.shape[1], mask.shape[0], **self.cam)
            v = self.view
            lines = v.warp(mask, nearest=True) > 127
            way = find_way(v, lines, self.min_radius)
            wall = find_wall(v, lines, **self.wall_args) if self.wall_on else None
            n = int(self.smooth_m * v.s)                        # Weg und Ausgänge glätten
            way['path'] = smooth_path(way['path'], n)
            way['exits'] = [smooth_path(e, n) for e in way['exits']]
            with self.lock:
                self.last_mask = self.now()
                self.way, self.wall_seen = way, wall
                if self.pose is None:
                    self.get_logger().warn('keine /odom-Daten', throttle_duration_sec=2)
                elif self.state == FOLLOW:
                    if not (self.wall_on and self.update_wall(wall, lines)):
                        self.update_follow(way)
                elif self.state == JUNCTION:
                    self.refine_junction(way)       # sonst wird der neue Weg verworfen
                dbg = self.render_debug()
            img = self.bridge.cv2_to_imgmsg(dbg, 'bgr8')
            img.header = msg.header
            self.pub_dbg.publish(img)

        def to_odom(self, px):
            return base_to_odom(self.view.px_to_base(px, self.cam_x), self.pose)

        def update_follow(self, way):
            obs = None                                          # Kreuzung in diesem Bild
            if way['node'] is not None and self.wall_cand is None:   # nicht bei vermuteter Wand
                node = self.to_odom(way['node'])[0]
                if not any(np.hypot(*(node - q)) < 0.8 for q in self.visited):   # nicht erledigt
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
            if self.path is None or path_length(new) >= self.rest_length() - 0.2:
                self.path, self.path_i = new, 0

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

        def refine_junction(self, way):
            """Beim Anfahren Lage des gespeicherten Mittelpunkts und Verlauf der gespeicherten
            Ausgänge nachführen (aus der Nähe genauer). Neue Ausgänge kommen nicht dazu."""
            j = self.junc
            if j is None or j['phase'] != 'anfahren' or way['node'] is None:
                return
            node = self.to_odom(way['node'])[0]
            if np.hypot(*(node - j['node'])) > 0.6 or odom_to_base(node[None], self.pose)[0, 0] < 0.8:
                return                                          # andere Kreuzung / schon zu nah
            new = [self.to_odom(e) for e in way['exits']]
            for k, e in enumerate(j['exits']):
                m = [f for f in new if angle_diff(heading_along(f), heading_along(e)) < 0.5]
                j['exits'][k] = m[0] if m else e + (node - j['node'])
            j['node'] = node
            self.path, self.path_i = np.vstack([self.to_odom(way['path']), node[None]]), 0

        def store_junction(self, path, node, exits):
            self.junc = {'node': node, 'exits': exits, 'choice': None, 'phase': 'anfahren',
                         'heading': None, 'start': None}
            self.path, self.path_i = np.vstack([path, node[None]]), 0
            self.hist = []
            rel = ', '.join(f'{math.degrees(angle_diff_signed(heading_along(e), self.pose[2])):+.0f}°'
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
                    c['odo'], c['still'] = self.odometer, t     # fährt noch, näher kommt mehr ins Bild
                elif t - c['still'] >= self.wall_time:
                    # Steht still (kein Weg mehr, z.B. Querlinie oder Ecke): näher kommt er
                    # nicht, das Sichtbare hinter den Enden (find_wall: mind. min_look) muss reichen.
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
                    self.follow_path()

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
            at_node = math.hypot(*nb) < 0.06 or nb[0] <= 0.03   # erreicht (oder daneben)
            if j['phase'] == 'anfahren':
                if not (at_node or math.hypot(*nb) <= self.choose_dist):
                    self.follow_path()
                    return
                k = int(self.rng.integers(len(j['exits'])))      # gleich verteilt
                ex = j['exits'][k]
                rel = math.degrees(angle_diff_signed(heading_along(ex), self.pose[2]))
                sharp = abs(rel) > self.turn_in_place
                j.update(choice=k, heading=heading_along(ex), start=None,
                         phase='mitte' if sharp else 'ausfahren')
                if not sharp:                                    # Rest bis zur Mitte + Ausgang:
                    self.path = np.vstack([self.path[self.path_i:], ex])   # Bogen
                    self.path_i = 0
                self.get_logger().info(
                    f'Wähle zufällig Ausgang {k + 1} von {len(j["exits"])} ({rel:+.0f}° zur '
                    f'Fahrtrichtung, {math.hypot(*nb):.2f} m vor dem Mittelpunkt)' +
                    (', halte dort und drehe' if sharp else ''))
            if j['phase'] == 'mitte':
                if not at_node:
                    self.follow_path()
                    return
                self.path, self.path_i = j['exits'][j['choice']], 0
                j.update(phase='drehen', start=self.odometer)
            if j['phase'] == 'drehen':
                err = math.atan2(math.sin(j['heading'] - self.pose[2]),
                                 math.cos(j['heading'] - self.pose[2]))
                # Fertig, wenn ausgerichtet (~3°) oder schon losgefahren (Teleop, drive:=false)
                if abs(err) > 0.05 and self.odometer - j['start'] < 0.1:
                    self.send(0.0, math.copysign(min(self.w_turn, max(0.15, 2 * abs(err))), err))
                    return
                j.update(phase='ausfahren', start=self.odometer)
            # ausfahren: bis exit_drive m hinter dem Mittelpunkt, dann wieder FOLGEN
            rest = self.follow_path()
            if j['start'] is None and nb[0] <= 0.0:
                j['start'] = self.odometer                      # Mittelpunkt passiert
            if (j['start'] is not None and self.odometer - j['start'] >= self.exit_drive) \
                    or rest <= 0.0:
                self.visited.append(j['node'])
                self.junc = None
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
                self.send(0.0, math.copysign(min(self.w_turn, max(0.15, 2 * abs(err))), err))
                return
            self.send(0.0, 0.0)
            self.path, self.path_i, self.hist, self.wall = None, 0, [], None
            self.set_state(FOLLOW)

        # --- Debug-Bild ---
        def render_debug(self):
            v = self.view
            out = (v.warp(self.overlay) if self.overlay is not None
                   else np.zeros((v.bh, v.bw, 3), np.uint8))
            out[~v.valid] //= 3
            draw_way(out, self.way, s=v.s)                      # erkannt: Kreise, Weg, Kreuzung
            text = self.state
            wl = self.wall_seen                                 # Wand in diesem Bild: rot
            if wl is not None:
                (c0, c1), (el, er), cm = wl['cols'], wl['rows'], (wl['cols'][0] + wl['cols'][1]) // 2
                cv2.line(out, (c0, el), (cm, el), (0, 0, 255), 2)
                cv2.line(out, (cm, er), (c1, er), (0, 0, 255), 2)
                cv2.rectangle(out, (c0, wl['look']), (c1, min(el, er)), (0, 0, 255), 1)
            if self.wall_cand is not None:
                text += f" Wand? {self.now() - self.wall_cand['t0']:.1f}s"
            if self.wall is not None:
                text += f" {self.wall['phase']}"
            if self.pose is not None:
                to_px = lambda pts: v.base_to_px(odom_to_base(pts, self.pose), self.cam_x)  # noqa: E731
                if self.path is not None:                       # gespeicherter Weg: weiß
                    cv2.polylines(out, [to_px(self.path)[:, ::-1].astype(np.int32)], False,
                                  (255, 255, 255), 1, cv2.LINE_AA)
                for wpos in [w['pos'] for w in (self.wall_cand, self.wall) if w is not None]:
                    c = to_px(wpos[None])[0]                    # vermutete/gespeicherte Wand
                    cv2.drawMarker(out, (int(c[1]), int(c[0])), (0, 0, 255),
                                   cv2.MARKER_TILTED_CROSS, 16, 2)
                j = self.junc
                if j is not None:                               # gespeicherte Ausgänge
                    for k, ex in enumerate(j['exits']):
                        cv2.polylines(out, [to_px(ex)[:, ::-1].astype(np.int32)], False,
                                      (255, 0, 255), 4 if k == j['choice'] else 1, cv2.LINE_AA)
                    c = to_px(j['node'][None])[0]
                    cv2.drawMarker(out, (int(c[1]), int(c[0])), (255, 0, 255),
                                   cv2.MARKER_CROSS, 16, 2)
                    text += f" {j['phase']}" + ('' if j['choice'] is None else
                                                f" Ausgang {j['choice'] + 1}/{len(j['exits'])}")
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
