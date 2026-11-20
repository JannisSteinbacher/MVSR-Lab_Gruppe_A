"""Lane keeping between the yellow lines using a bird's-eye view of the U-Net mask,
including 90-degree corners (driven with odometry).

Subscribes /yellow_lines/mask (mono8), /yellow_lines/overlay (bgr8), /odom,
publishes /cmd_vel (geometry_msgs/TwistStamped) and /lane/birdseye (bgr8 debug view).
ros2 run yellow_line_unet spur_folgen
ros2 run yellow_line_unet spur_folgen --ros-args -p drive:=false        # nur anschauen
ros2 run yellow_line_unet spur_folgen --ros-args -p t_junction:=left    # an T-Kreuzungen links
"""
# Ablauf pro Maske:
#   1) Maske per warpPerspective in die Vogelperspektive (Draufsicht in Metern) bringen.
#   2) Zeile für Zeile von der Spurmitte aus die inneren Kanten suchen (links blau, rechts rot).
#   3) Je eine RANSAC-Gerade durch die linken und die rechten Kantenpunkte legen.
#      Die Kante gilt nur bis zur ersten Lücke (vom Roboter aus gesehen): Dort endet die Linie.
#   4) Endet eine Kante, prüfen, ob die Linie dort mit 90° nach links oder rechts weitergeht.
#   5) Daraus die Ecke bestimmen: linke Kante biegt nach links ab -> Spur geht links weiter,
#      rechte Kante biegt nach rechts ab -> rechts weiter, beide nach innen -> Sackgasse.
#   6) Zustandsautomat: FOLGEN (Pure Pursuit) -> ANFAHREN (Odometrie) -> DREHEN (+-90°) -> FOLGEN.

import math
import time

import cv2
import numpy as np


def ransac_line(xs, ys, rng, iters=60, tol=0.05):
    """Gerade Y = a*X + b robust durch Punkte legen.

    RANSAC: wiederholt 2 zufällige Punkte -> Gerade -> zählen, wie viele Punkte
    näher als tol (m) liegen. Die Gerade mit den meisten Inliern gewinnt und wird
    zum Schluss per Least-Squares auf genau diese Inlier nachgefittet.
    """
    best = np.zeros(len(xs), bool)
    for _ in range(iters):
        i, j = rng.choice(len(xs), 2, replace=False)
        if abs(xs[i] - xs[j]) < 0.1:
            continue  # Punkte zu nah beieinander -> Steigung unzuverlässig
        a = (ys[j] - ys[i]) / (xs[j] - xs[i])
        inl = np.abs(ys - (ys[i] + a * (xs - xs[i]))) < tol
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 2:
        return None, best
    return np.polyfit(xs[best], ys[best], 1), best


class LaneFinder:
    """ROS-freie Spurerkennung, damit sie auch offline an Bildern getestet werden kann.

    Koordinaten in Metern relativ zur Kamera auf dem Boden:
    X = nach vorne, Y = nach links (wie ROS base_link).
    """

    def __init__(self, img_w, img_h, cam_height=0.21, cam_pitch=0.0, hfov=1.0472,
                 x_min=0.5, x_max=3.0, y_range=1.5, px_per_m=100, lane_width=1.2,
                 min_width=0.7, max_width=2.0):
        # --- Kameramodell (Lochkamera) ---
        fx = img_w / 2 / math.tan(hfov / 2)   # Brennweite in Pixeln aus dem Öffnungswinkel
        fy = fx                               # quadratische Pixel
        cx, cy = img_w / 2, img_h / 2         # Bildmitte = optische Achse

        def project(X, Y):
            """Bodenpunkt (X vorne, Y links, Z=0) -> Bildpixel (u, v)."""
            zc = X * math.cos(cam_pitch) + cam_height * math.sin(cam_pitch)  # Tiefe
            yc = cam_height * math.cos(cam_pitch) - X * math.sin(cam_pitch)  # nach unten
            return cx + fx * (-Y) / zc, cy + fy * yc / zc

        # --- Größe der Draufsicht ---
        self.s = px_per_m
        self.x_min, self.x_max = x_min, x_max
        self.bw = int(2 * y_range * px_per_m)          # Breite: -y_range .. +y_range
        self.bh = int((x_max - x_min) * px_per_m)      # Höhe: x_min (unten) .. x_max (oben)

        # Vier Bodenpunkte ins Kamerabild projizieren -> Homographie Kamera -> Draufsicht.
        src = np.float32([project(x_max, y_range), project(x_max, -y_range),
                          project(x_min, -y_range), project(x_min, y_range)])
        dst = np.float32([[0, 0], [self.bw, 0], [self.bw, self.bh], [0, self.bh]])
        self.M = cv2.getPerspectiveTransform(src, dst)

        # Bereich der Draufsicht, den die Kamera überhaupt sieht (außerhalb: "unbekannt").
        full = np.full((img_h, img_w), 255, np.uint8)
        self.valid = cv2.warpPerspective(full, self.M, (self.bw, self.bh),
                                         flags=cv2.INTER_NEAREST) > 0

        # X-Wert (Meter nach vorne) jeder Draufsicht-Zeile; Zeile 0 = am weitesten weg.
        self.row_x = x_max - (np.arange(self.bh) + 0.5) / px_per_m
        self.lane_width = lane_width   # wird laufend nachgeführt
        # Erlaubte Spurbreite (m). Fest statt relativ zu lane_width, weil die Spuren
        # in der Halle unterschiedlich breit sind (ca. 0.9 m bis 1.7 m): eine relative
        # Grenze würde nach einem Wechsel in eine schmalere Spur alles verwerfen.
        self.min_width, self.max_width = min_width, max_width
        self.center_poly = None        # letzte Mittellinie Y(X), zum Weiterverfolgen
        self.rng = np.random.default_rng(0)

    # --- Umrechnungen ---
    def col_to_y(self, col):
        return (self.bw / 2 - col) / self.s

    def y_to_col(self, y):
        return self.bw / 2 - y * self.s

    def x_to_row(self, x):
        return int((self.x_max - x) * self.s)

    def warp(self, img, nearest=False):
        flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpPerspective(img, self.M, (self.bw, self.bh), flags=flags)

    # --- Schritt 2: Kantenpunkte ---
    def scan_edges(self, bird, row_step=3):
        """Pro Zeile von der Spurmitte aus die erste Linie links und rechts suchen."""
        max_search = int(self.max_width * self.s)
        lefts, rights = [], []
        for r in range(0, self.bh, row_step):
            if self.center_poly is not None:   # Tracking: dort starten, wo die Spur zuletzt war
                c0 = int(np.clip(self.y_to_col(np.polyval(self.center_poly, self.row_x[r])),
                                 1, self.bw - 2))
            else:
                c0 = self.bw // 2
            row, ok = bird[r], self.valid[r]
            if not ok[c0] or row[c0]:
                continue  # Start außerhalb des Sichtfelds oder auf einer (Quer-)Linie

            a = max(0, c0 - max_search)
            seg, okl = row[a:c0][::-1], ok[a:c0][::-1]
            hit = int(np.argmax(seg)) if seg.any() else -1
            # Nur gültig, wenn bis dorthin alles im Sichtfeld lag.
            left = c0 - 1 - hit if hit >= 0 and okl[:hit + 1].all() else None

            seg, okr = row[c0 + 1:c0 + 1 + max_search], ok[c0 + 1:c0 + 1 + max_search]
            hit = int(np.argmax(seg)) if seg.any() else -1
            right = c0 + 1 + hit if hit >= 0 and okr[:hit + 1].all() else None

            if left is not None and right is not None:
                width = (right - left) / self.s
                if not self.min_width < width < self.max_width:
                    continue  # unplausible Breite -> Zeile verwerfen
            if left is not None:
                lefts.append((r, left))
            if right is not None:
                rights.append((r, right))
        return lefts, rights

    # --- Schritt 3: eine Gerade pro Seite ---
    def fit_side(self, pts, min_pts=6, max_gap=0.15):
        """Gerade durch die Kantenpunkte einer Seite. Die Gerade läuft NICHT durch Lücken:
        Es zählt nur das zusammenhängende Stück vom Roboter aus bis zur ersten Lücke
        > max_gap (m). Dort endet die Linie (x_hi)."""
        if len(pts) < min_pts:
            return None
        p = np.array(pts, np.float32)
        xs, ys = self.row_x[p[:, 0].astype(int)], self.col_to_y(p[:, 1])
        _, inl = ransac_line(xs, ys, self.rng)
        if inl.sum() < min_pts:
            return None
        idx = np.flatnonzero(inl)
        idx = idx[np.argsort(xs[idx])]                 # von nah nach fern
        gaps = np.flatnonzero(np.diff(xs[idx]) > max_gap)
        if len(gaps):
            idx = idx[:gaps[0] + 1]                    # nur bis zur ersten Lücke
        if len(idx) < min_pts:
            return None
        poly = np.polyfit(xs[idx], ys[idx], 1)
        return {'poly': poly, 'pts': [pts[i] for i in idx],
                'x_lo': float(xs[idx].min()), 'x_hi': float(xs[idx].max()), 'n': len(idx)}

    def combine(self, left, right):
        """Linke/rechte Gerade -> Mittellinie. Unpassende Paare: schwächere Seite verwerfen."""
        if left and right:
            xm = (max(left['x_lo'], right['x_lo']) + min(left['x_hi'], right['x_hi'])) / 2
            width = np.polyval(left['poly'], xm) - np.polyval(right['poly'], xm)
            parallel = abs(left['poly'][0] - right['poly'][0]) < 0.35
            if parallel and self.min_width < width < self.max_width:
                self.lane_width = 0.7 * self.lane_width + 0.3 * width
                return (left['poly'] + right['poly']) / 2, left, right
            if left['n'] >= right['n']:
                right = None
            else:
                left = None
        half = np.array([0.0, self.lane_width / 2])
        if left:
            return left['poly'] - half, left, None   # Mitte = linke Kante - halbe Breite
        if right:
            return right['poly'] + half, None, right  # Mitte = rechte Kante + halbe Breite
        return None, None, None

    # --- Schritt 4: geht die Linie am Ende mit 90° weiter? ---
    def line_turn(self, bird, side):
        """Am Ende einer Kante prüfen, ob die Linie im rechten Winkel weiterläuft.
        Rückgabe 'left' / 'right' (Richtung der Querlinie aus Robotersicht) oder None
        (Linie endet nicht im Bild, Ende nicht sichtbar oder kein Knick).

        Untersucht wird ein Streifen quer zur Fahrtrichtung um das Ende der Kante
        (x_hi - 0.1 .. x_hi + 0.15 m). Links bzw. rechts der Kante, ab 0.3 m Abstand
        (die Linie selbst ist ca. 0.2 m dick) bis 0.6 m, muss in fast jeder Spalte Gelb sein."""
        x_end = side['x_hi']
        # Endet die Linie wirklich? Direkt dahinter muss der Boden sichtbar sein,
        # sonst hört sie nur am Bildrand / Sichtfeldrand auf.
        y_end = float(np.polyval(side['poly'], x_end))
        c = int(self.y_to_col(y_end))
        r0, r1 = self.x_to_row(x_end + 0.3), self.x_to_row(x_end + 0.1)
        if r0 < 0 or not 0 <= c < self.bw or not self.valid[r0:r1, max(0, c - 10):c + 10].all():
            return None

        rows = slice(max(0, self.x_to_row(x_end + 0.15)), min(self.bh, self.x_to_row(x_end - 0.1)))
        result = None
        for direction, sign in (('left', 1), ('right', -1)):   # +Y = links
            ys = y_end + sign * np.arange(0.3, 0.6, 1 / self.s)
            cols = np.round(self.y_to_col(ys)).astype(int)
            cols = cols[(cols >= 0) & (cols < self.bw)]
            if len(cols) < 0.2 * self.s:
                continue
            seen = self.valid[rows, cols].any(axis=0)
            if seen.mean() < 0.7:
                continue
            yellow = bird[rows, cols].any(axis=0)[seen]
            if yellow.mean() > 0.7:
                result = direction if result is None else None   # beides gelb -> unklar
        return result

    def find_corner(self, bird, left, right):
        """Kanten-Enden -> Ecke {'x', 'left_open', 'right_open', 'left_turn', 'right_turn'}
        oder None. 'x' = geschätzte Lage der Außenkante der neuen Spur (wie früher die
        Querlinie), daraus berechnet die Node den Drehpunkt."""
        lt = self.line_turn(bird, left) if left else None
        rt = self.line_turn(bird, right) if right else None
        if lt is None and rt is None:
            return None
        w = self.lane_width
        left_open = lt == 'left'     # linke Kante biegt nach außen ab -> links geht's weiter
        right_open = rt == 'right'
        # Außenkante der neuen Spur: Biegt eine Kante nach außen ab (Innenecke), liegt sie
        # eine Spurbreite hinter deren Ende; biegt sie nach innen ab, ist ihr Ende die Außenkante.
        xs = []
        for side, turn, outward in ((left, lt, 'left'), (right, rt, 'right')):
            if turn is not None:
                xs.append(side['x_hi'] + (w if turn == outward else 0.0))
        if not left_open and not right_open:
            # Nur Knicke nach innen: Sackgasse, wenn beide nach innen gehen. Geht nur eine
            # nach innen, ist es die Außenkante einer Ecke in die andere Richtung.
            if lt == 'right' and rt == 'left':
                return {'x': min(xs), 'left_open': False, 'right_open': False,
                        'left_turn': lt, 'right_turn': rt}
            left_open, right_open = rt == 'left', lt == 'right'
        return {'x': min(xs), 'left_open': left_open, 'right_open': right_open,
                'left_turn': lt, 'right_turn': rt}

    def find(self, mask):
        """Maske (Kamerabild-Größe) -> dict mit Mittellinie, Kanten und ggf. Ecke,
        oder None wenn keine Spur."""
        bird = self.warp(mask, nearest=True) > 127
        # Tracking-Plausibilität: Der Roboter fährt in der Spur, die Mittellinie muss also
        # nahe am Roboter liegen. Liegt die letzte Mittellinie dort mehr als eine halbe
        # Spurbreite daneben, ist das Tracking auf eine Nachbarspur gerutscht -> von der
        # Bildmitte neu suchen (sonst bestätigt es sich selbst immer weiter).
        if self.center_poly is not None and \
                abs(np.polyval(self.center_poly, self.x_min)) > 0.5 * self.lane_width:
            self.center_poly = None
        lefts, rights = self.scan_edges(bird)
        center, left, right = self.combine(self.fit_side(lefts), self.fit_side(rights))
        if center is None:
            self.center_poly = None   # Spur verloren -> nächstes Mal wieder von der Mitte suchen
            return None

        corner = self.find_corner(bird, left, right)

        sides = [s for s in (left, right) if s]
        x_lo = min(s['x_lo'] for s in sides)
        x_hi = max(s['x_hi'] for s in sides)
        if x_hi - x_lo < 0.2:
            self.center_poly = None
            return None
        self.center_poly = center
        return {'poly': center, 'left': left, 'right': right, 'x_range': (x_lo, x_hi),
                'corner': corner}


def corner_kind(corner):
    """Ecke -> 'left', 'right', 'T' (beide offen), 'dead' (keine offen) oder None."""
    if corner is None or corner['left_open'] is None or corner['right_open'] is None:
        return None
    lo, ro = corner['left_open'], corner['right_open']
    return {(True, False): 'left', (False, True): 'right',
            (True, True): 'T', (False, False): 'dead'}[(lo, ro)]


def pure_pursuit(poly, lookahead, cam_x=0.08, x_range=None):
    """Krümmung zum Vorausschaupunkt auf der Mittellinie.

    lookahead: Abstand vor der Kamera in m; cam_x: Kamera vor base_link.
    x_range: Bereich mit echten Messpunkten; der Vorausschaupunkt wird hineingeschoben.
    Kreisbogen durch base_link und Punkt (x, y): k = 2y / (x² + y²).
    """
    if x_range is not None:
        lookahead = float(np.clip(lookahead, *x_range))
    y = float(np.polyval(poly, lookahead))
    x = lookahead + cam_x
    return 2 * y / (x * x + y * y), y


def draw_debug(lf, res, bg=None, lookahead=None, text=''):
    """Draufsicht mit Kanten, Mittellinie, Querlinie und Vorausschaupunkt."""
    out = bg.copy() if bg is not None else np.zeros((lf.bh, lf.bw, 3), np.uint8)
    out[~lf.valid] //= 3  # nicht sichtbaren Bereich abdunkeln

    def line(poly, lo, hi, color, th):
        pts = np.array([[lf.y_to_col(np.polyval(poly, x)), r]
                        for r, x in enumerate(lf.row_x) if lo <= x <= hi], np.int32)
        if len(pts) > 1:
            cv2.polylines(out, [pts], False, color, th)

    if res is not None:
        for side, color in ((res['left'], (255, 0, 0)), (res['right'], (0, 0, 255))):
            if side:                                       # links blau, rechts rot
                for r, c in side['pts']:
                    cv2.circle(out, (int(c), r), 2, color, -1)
                line(side['poly'], side['x_lo'], side['x_hi'], color, 1)  # nur wo gemessen
        lo, hi = res['x_range']
        line(res['poly'], lo, hi, (0, 255, 0), 2)          # Mittellinie: grün
        if res['corner']:
            # Knick am Kantenende: kurzer Pfeil in Richtung der Querlinie
            for side, key in ((res['left'], 'left_turn'), (res['right'], 'right_turn')):
                if side and res['corner'][key]:
                    x = side['x_hi']
                    c = lf.y_to_col(np.polyval(side['poly'], x))
                    d = 0.4 * lf.s * (-1 if res['corner'][key] == 'left' else 1)
                    cv2.arrowedLine(out, (int(c), lf.x_to_row(x)), (int(c + d), lf.x_to_row(x)),
                                    (255, 0, 255), 2, tipLength=0.3)
            r = lf.x_to_row(res['corner']['x'])
            cv2.line(out, (0, r), (lf.bw, r), (255, 0, 255), 2)  # Querlinie: magenta
            kind = corner_kind(res['corner']) or '?'
            cv2.putText(out, f'Ecke {kind} {res["corner"]["x"]:.2f}m', (5, max(r - 5, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
        if lookahead is not None:
            la = float(np.clip(lookahead, lo, hi))
            c = int(lf.y_to_col(np.polyval(res['poly'], la)))
            cv2.circle(out, (c, lf.x_to_row(la)), 6, (0, 255, 255), 2)  # Vorausschaupunkt: gelb
    cv2.line(out, (lf.bw // 2, 0), (lf.bw // 2, lf.bh), (200, 200, 200), 1)  # Roboterachse
    cv2.putText(out, text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# ROS-Node
# ---------------------------------------------------------------------------
FOLLOW, APPROACH, TURN, STOP = 'FOLGEN', 'ANFAHREN', 'DREHEN', 'STOPP'


def main():
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import Image

    class SpurFolgen(Node):
        def __init__(self):
            super().__init__('lane_follower')
            p = lambda n, v: self.declare_parameter(n, v).value  # noqa: E731
            # Kamera (Werte aus warehouse_with_turtlebot.launch.py: 0.20 m über base_link,
            # base_link 0.01 m über dem Boden, waagrecht, 60° FOV).
            self.cam_height = p('cam_height', 0.21)
            self.cam_pitch = p('cam_pitch', 0.0)   # rad, positiv = nach unten geneigt
            self.hfov = p('hfov', 1.0472)
            self.cam_x = p('cam_x', 0.08)          # Kamera vor base_link (m)
            # Draufsicht-Bereich
            self.x_min, self.x_max = p('x_min', 0.5), p('x_max', 3.0)
            self.y_range = p('y_range', 1.5)
            self.px_per_m = p('px_per_m', 100)
            self.lane_width = p('lane_width', 1.2)  # Startwert, wird nachgeführt
            self.min_width = p('min_width', 0.7)    # erlaubte Spurbreite (m)
            self.max_width = p('max_width', 2.0)
            # Regler
            self.drive = p('drive', True)           # False: nur Debug-Bild, keine Fahrbefehle
            self.v_max = p('v_max', 0.15)           # m/s (Burger max. 0.22)
            self.w_max = p('w_max', 1.5)            # rad/s
            self.lookahead = p('lookahead', 1.2)    # m vor der Kamera
            self.slowdown = p('slowdown', 1.5)      # je größer, desto langsamer in Kurven
            self.smoothing = p('smoothing', 0.5)    # 0 = keine Glättung, ->1 = stark
            self.lost_timeout = p('lost_timeout', 0.7)  # s ohne Spur -> anhalten
            # Ecken
            self.t_junction = p('t_junction', 'stop')   # 'left', 'right' oder 'stop'
            self.corner_confirm = p('corner_confirm', 3)  # so viele Bilder in Folge gleich
            self.decide_dist = p('decide_dist', 2.3)    # erst ab diesem Abstand zur Querlinie entscheiden
            self.w_turn = p('w_turn', 0.8)              # rad/s beim Drehen
            self.stop_margin = p('stop_margin', 0.3)    # Sackgasse: so weit vor der Querlinie halten
            self.cooldown = p('corner_cooldown', 0.4)   # m nach dem Drehen keine neue Ecke

            self.bridge = CvBridge()
            self.lf = None            # wird beim ersten Bild mit dessen Größe angelegt
            self.last_overlay = None
            self.k_filt = 0.0         # geglättete Krümmung
            self.last_seen = 0.0      # Zeitpunkt der letzten erkannten Spur
            self.last_mask = 0.0      # Zeitpunkt der letzten Maske überhaupt
            self.pose = None          # (x, y, yaw) aus /odom
            self.state = FOLLOW
            self.votes = []           # letzte Eck-Entscheidungen zur Bestätigung
            self.action = None        # 'left' / 'right' / 'stop' für das laufende Manöver
            self.start = None         # Pose beim Start von ANFAHREN/DREHEN bzw. nach dem Drehen
            self.goal = 0.0           # ANFAHREN: Strecke (m); DREHEN: Zielwinkel (rad)

            self.pub_cmd = self.create_publisher(TwistStamped, '/cmd_vel', 10)
            self.pub_dbg = self.create_publisher(Image, '/lane/birdseye', 10)
            self.create_subscription(Odometry, p('odom_topic', '/odom'), self.on_odom, 10)
            self.create_subscription(Image, p('overlay_topic', '/yellow_lines/overlay'),
                                     self.on_overlay, 10)
            self.create_subscription(Image, p('mask_topic', '/yellow_lines/mask'),
                                     self.on_mask, 10)
            # Watchdog (kommen keine Masken mehr -> anhalten) und Drehen laufen im Timer,
            # damit sie nicht von der Bildrate abhängen.
            self.create_timer(0.05, self.on_timer)
            self.get_logger().info(f'Lane follower ready, drive={self.drive}, '
                                   f't_junction={self.t_junction}')

        # --- Hilfsfunktionen ---
        def on_odom(self, msg):
            q = msg.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

        def travelled(self):
            if self.pose is None or self.start is None:
                return 0.0
            return math.hypot(self.pose[0] - self.start[0], self.pose[1] - self.start[1])

        def on_overlay(self, msg):
            self.last_overlay = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

        def send(self, v, w):
            if not self.drive:
                return
            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = 'base_link'
            cmd.twist.linear.x = float(v)
            cmd.twist.angular.z = float(w)
            self.pub_cmd.publish(cmd)

        def set_state(self, s):
            if s != self.state:
                self.get_logger().info(f'{self.state} -> {s}' +
                                       (f' ({self.action})' if self.action else ''))
            self.state = s

        # --- Timer: Drehen + Watchdog ---
        def on_timer(self):
            if self.state == TURN:
                if self.pose is None:
                    return
                err = math.atan2(math.sin(self.goal - self.pose[2]),
                                 math.cos(self.goal - self.pose[2]))
                if abs(err) < 0.03:                      # ~2° genau -> fertig
                    self.send(0.0, 0.0)
                    self.start = self.pose               # Startpunkt für die Abklingstrecke
                    self.action, self.votes = None, []
                    self.lf.center_poly = None           # Spur neu ab Bildmitte suchen
                    self.last_seen = time.monotonic()
                    self.set_state(FOLLOW)
                else:                                    # P-Regler, kurz vor dem Ziel langsamer
                    w = math.copysign(min(self.w_turn, max(0.15, 2.0 * abs(err))), err)
                    self.send(0.0, w)
            elif self.state == STOP:
                self.send(0.0, 0.0)
            elif self.last_mask and time.monotonic() - self.last_mask > self.lost_timeout:
                self.send(0.0, 0.0)

        # --- Hauptschleife pro Maske ---
        def on_mask(self, msg):
            mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
            now = time.monotonic()
            self.last_mask = now
            if self.lf is None:
                self.lf = LaneFinder(mask.shape[1], mask.shape[0], self.cam_height,
                                     self.cam_pitch, self.hfov, self.x_min, self.x_max,
                                     self.y_range, self.px_per_m, self.lane_width,
                                     self.min_width, self.max_width)
            res = self.lf.find(mask)
            if res is not None:
                self.last_seen = now

            if self.state == FOLLOW:
                text = self.follow(res, now)
            elif self.state == APPROACH:
                text = self.approach(res)
            else:
                text = self.state

            bg = None
            if self.last_overlay is not None and self.last_overlay.shape[:2] == mask.shape[:2]:
                bg = self.lf.warp(self.last_overlay)
            dbg = draw_debug(self.lf, res, bg, self.lookahead, f'{self.state}: {text}')
            out = self.bridge.cv2_to_imgmsg(dbg, 'bgr8')
            out.header = msg.header
            self.pub_dbg.publish(out)

        def steer(self, res, v_scale=1.0):
            """Pure Pursuit auf der Mittellinie -> (v, w)."""
            k, y = pure_pursuit(res['poly'], self.lookahead, self.cam_x, res['x_range'])
            a = self.smoothing
            self.k_filt = a * self.k_filt + (1 - a) * k   # gegen Zittern
            v = v_scale * self.v_max / (1 + self.slowdown * abs(self.k_filt))
            return v, float(np.clip(v * self.k_filt, -self.w_max, self.w_max)), y

        def follow(self, res, now):
            if res is None:
                if now - self.last_seen < self.lost_timeout:
                    v = 0.5 * self.v_max                   # kurz verloren: langsam weiter
                    self.send(v, float(np.clip(v * self.k_filt, -self.w_max, self.w_max)))
                    return 'Spur kurz verloren'
                self.send(0.0, 0.0)
                return 'keine Spur - Stopp'

            v, w, y = self.steer(res)
            self.send(v, w)
            text = f'y={y:+.2f} v={v:.2f} w={w:+.2f} b={self.lf.lane_width:.2f}'

            # Ecke erkennen (nicht direkt nach einem Abbiegen, nicht ohne Odometrie).
            if self.start is not None and self.travelled() < self.cooldown:
                return text
            kind = corner_kind(res['corner'])
            if kind is not None and res['corner']['x'] > self.decide_dist:
                kind = None   # zu weit weg: Einmündung noch nicht sicher erkennbar
            self.votes = (self.votes + [kind])[-self.corner_confirm:]
            if kind is None or self.votes.count(kind) < self.corner_confirm:
                return text
            if self.pose is None:
                self.get_logger().warn('Ecke erkannt, aber keine /odom-Daten', throttle_duration_sec=2)
                return text
            action = {'left': 'left', 'right': 'right', 'dead': 'stop',
                      'T': self.t_junction}[kind]
            self.action, self.start = action, self.pose
            self.goal = self.approach_dist(res['corner']['x'])
            self.set_state(APPROACH)
            return text

        def approach_dist(self, x_cross):
            """Strecke ab base_link bis zum Drehpunkt bzw. Haltepunkt."""
            if self.action == 'stop':
                return max(0.0, x_cross + self.cam_x - self.stop_margin)
            # Drehpunkt = Mitte der neuen Spur: Querlinie ist deren äußere Kante.
            return max(0.0, x_cross + self.cam_x - self.lf.lane_width / 2)

        def approach(self, res):
            """Bis zum Drehpunkt fahren; solange die Querlinie sichtbar ist, Ziel nachführen."""
            if res is not None and res['corner'] is not None:
                self.goal = self.travelled() + self.approach_dist(res['corner']['x'])
            left = self.goal - self.travelled()
            if left <= 0.0:
                self.send(0.0, 0.0)
                if self.action == 'stop':
                    self.set_state(STOP)
                else:
                    turn = math.pi / 2 if self.action == 'left' else -math.pi / 2
                    self.goal = self.pose[2] + turn
                    self.set_state(TURN)
                return 'Drehpunkt erreicht'
            # Spur noch sichtbar -> weiter mittig halten, sonst geradeaus (blind, per Odometrie).
            if res is not None:
                v, w, _ = self.steer(res, 0.7)
            else:
                v, w = 0.7 * self.v_max, 0.0
            self.send(min(v, max(0.05, left)), w)
            return f'{self.action}: noch {left:.2f} m'

    rclpy.init()
    node = SpurFolgen()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send(0.0, 0.0)  # beim Beenden stehen bleiben
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
