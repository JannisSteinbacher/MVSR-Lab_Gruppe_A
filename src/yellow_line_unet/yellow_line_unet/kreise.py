"""Prototyp: Fahrweg aus einbeschriebenen Kreisen (Draufsicht).

Idee: In die freie Fläche zwischen den gelben Linien werden Kreise gelegt, die so groß
sind, dass sie die Linien berühren. Der Weg verbindet die Kreismittelpunkte.
(Bekannt als Mittelachsentransformation / Medial Axis, in der Robotik Voronoi-Pfad.)

Umsetzung: Distanztransformation der Draufsicht -> jeder Pixel kennt seinen Abstand zur
nächsten gelben Linie = Radius des größten Kreises um diesen Punkt. Die Mittelpunkte
der "größten" Kreise liegen auf dem Grat dieser Abstandskarte. Der Grat wird vom Roboter
aus Schritt für Schritt verfolgt: ein Stück in Fahrtrichtung gehen, dann quer dazu den
Punkt mit dem größten Abstand suchen (= Kreis, der links und rechts gleich weit hat).

Regeln:
  - An Kreuzungen wird in alle offenen Richtungen verzweigt (circle_tree).
  - Kein Kreis ragt nach hinten über den Roboter hinaus, der Weg läuft nie zurück.
  - Kein Kreis liegt auf der anderen Seite einer gelben Linie:
      * die Querschnitt-Suche endet an der ersten Linie (kein Überspringen),
      * ein Schritt zum nächsten Mittelpunkt darf keine Linie kreuzen,
      * im nicht sichtbaren Bereich (neben dem Roboter) werden die gemessenen Kanten als
        Wand verlängert, damit Kreise dort nicht unbemerkt über die Linie reichen.
"""
import cv2
import numpy as np


def build_walls(lf, bird, res=None):
    """Hindernisse für die Kreise: gelbe Pixel + Verlängerung der gemessenen Kanten
    von ganz unten bis zu ihrem Ende (x_hi). Die Verlängerung wirkt nur im nicht
    sichtbaren Bereich wirklich, im sichtbaren liegt dort ohnehin die Linie."""
    walls = bird.astype(np.uint8)
    if res is not None:
        for side in (res['left'], res['right']):
            if not side:
                continue
            rows = np.arange(lf.x_to_row(side['x_hi']), lf.bh)
            cols = lf.y_to_col(np.polyval(side['poly'], lf.row_x[rows]))
            pts = np.stack([cols, rows], 1).astype(np.int32)
            cv2.polylines(walls, [pts], False, 1, 3)     # 3 px dick -> keine Diagonal-Lecks
    return walls.astype(bool)


def crosses(walls, p, q):
    """True, wenn die Strecke p -> q (row, col) ein Hindernis-Pixel berührt."""
    n = int(np.ceil(np.abs(q - p).max())) + 1
    rr = np.clip(np.round(np.linspace(p[0], q[0], n)).astype(int), 0, walls.shape[0] - 1)
    cc = np.clip(np.round(np.linspace(p[1], q[1], n)).astype(int), 0, walls.shape[1] - 1)
    return bool(walls[rr, cc].any())


def circle_tree(lf, bird, res=None, step=0.05, search=0.3, max_steps=80, max_radius=None,
                robot_x=-0.08, max_branches=6, margin=0.15, spawn_every=2, max_tries=80,
                min_turn=60):
    """Wie ein einzelner Kreisweg, aber an Kreuzungen in ALLE Richtungen verzweigt.

    bird: bool-Draufsicht (True = gelb), res: Ergebnis von LaneFinder.find (für die
    Kantenverlängerung, optional). robot_x: Lage des Roboters (base_link) in Kamera-X (m).

    Rückgabe: Liste von Ästen {'path': [(row, col, radius_px), ...], 'parent': index|None,
    'dir': 'geradeaus'|'links'|'rechts'}. Ast 0 ist der Hauptweg ab dem Roboter.

    Verzweigung: An jedem Mittelpunkt wird ein Ring knapp außerhalb des Kreises abgetastet
    (Radius + margin). Jede zusammenhängende freie Öffnung, die breit genug für eine Spur ist,
    seitlich liegt (30°..120° zur Fahrtrichtung) und ohne Linie zu kreuzen erreichbar ist,
    wird als neuer Ast verfolgt. Bereits abgedeckte Bereiche werden nicht doppelt verfolgt.
    Ein Ast zählt nur, wenn seine Gesamtrichtung (Start -> Ende) mindestens min_turn Grad
    von der Richtung des Elternasts abweicht (echte Abzweigung; keine Stichäste in Ecken oder am Sichtrand).
    """
    s = lf.s
    if max_radius is None:
        max_radius = 0.6 * lf.max_width
    walls = build_walls(lf, bird, res)
    dt = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5)  # Abstand in px

    def inside(q):
        return 0 <= q[0] < lf.bh and 0 <= q[1] < lf.bw

    def in_front(q):
        """Liegt der ganze Kreis vor dem Roboter? (Mittelpunkt-X minus Radius >= robot_x)"""
        return lf.row_x[int(q[0])] - dt[int(q[0]), int(q[1])] / s >= robot_x

    def best_on(p, n, half):
        """Quer durch p (Richtung n) den größten Kreis suchen. Gesucht wird von p aus nach
        beiden Seiten nur bis zur ersten Linie -> Mittelpunkt bleibt auf dieser Seite."""
        p0 = np.round(p).astype(int)
        if not inside(p0) or walls[p0[0], p0[1]]:
            return None
        cand = [p0]
        for sign in (1, -1):
            for t in range(1, half + 1):
                q = np.round(p + sign * t * n).astype(int)
                if not inside(q) or walls[q[0], q[1]]:
                    break
                cand.append(q)
        cand = np.array(cand)
        cand = cand[lf.valid[cand[:, 0], cand[:, 1]]]       # nur sichtbare Mittelpunkte
        if len(cand) == 0:
            return None
        d = dt[cand[:, 0], cand[:, 1]]
        # Bei mehreren gleich großen Kreisen (gerade Spur) den mittleren nehmen.
        best = np.flatnonzero(d >= d.max() - 0.5)
        best = best[np.argsort(cand[best, 1])]
        return cand[best[len(best) // 2]].astype(float)

    angles = np.deg2rad(np.arange(0, 360, 5))

    def openings(p, d, rad):
        """Freie Öffnungen seitlich des Kreises um p -> Liste (Richtung, Ringpunkt)."""
        R = rad + margin * s
        base = np.arctan2(d[1], d[0])
        dirs = np.stack([np.cos(base + angles), np.sin(base + angles)], 1)
        # Alle Strahlen p -> Ringpunkt auf einmal abtasten (1 px Schritt).
        ts = np.arange(1, int(R) + 1)
        pts = np.round(p[None, None] + ts[None, :, None] * dirs[:, None]).astype(int)
        ok = (pts[..., 0] >= 0) & (pts[..., 0] < lf.bh) & (pts[..., 1] >= 0) & (pts[..., 1] < lf.bw)
        pr, pc = np.clip(pts[..., 0], 0, lf.bh - 1), np.clip(pts[..., 1], 0, lf.bw - 1)
        blocked = (walls[pr, pc] & ok).any(1)              # Strahl kreuzt eine Linie
        end_ok = ok[:, -1] & lf.valid[pr[:, -1], pc[:, -1]]  # Ringpunkt sichtbar
        free = end_ok & ~blocked
        if free.all() or not free.any():
            return []
        k0 = int(np.flatnonzero(~free)[0])                  # bei einem belegten Winkel anfangen
        out, run = [], []
        for k in list(range(k0 + 1, len(angles))) + list(range(0, k0 + 1)):
            if free[k]:
                run.append(k)
                continue
            if run:
                width = R * np.deg2rad(5) * len(run)        # Bogenlänge der Öffnung
                rel = np.rad2deg(np.angle(np.exp(1j * angles[run]).mean()))  # Mitte, -180..180
                if width >= 0.5 * lf.min_width * s and 30 <= abs(rel) <= 120:
                    v = np.array([np.cos(base + np.deg2rad(rel)), np.sin(base + np.deg2rad(rel))])
                    out.append((v, p + R * v))
                run = []
        return out

    def trace(p, d, first):
        """Grat ab p in Richtung d verfolgen -> (Pfad, Abzweig-Kandidaten)."""
        path = [(p[0], p[1], float(dt[int(p[0]), int(p[1])]))]
        spawns = []
        for i in range(max_steps):
            ahead = p + step * s * d
            if crosses(walls, p, ahead):
                break                                           # Linie direkt voraus
            n = np.array([-d[1], d[0]])                         # quer zur Fahrtrichtung
            q = best_on(ahead, n, int(search * s))
            if q is None or crosses(walls, p, q):
                break
            rad = float(dt[int(q[0]), int(q[1])])
            if rad > max_radius * s:
                break                                           # eine Seite offen
            new_d = q - p
            if np.linalg.norm(new_d) < 1e-6:
                break
            new_d /= np.linalg.norm(new_d)
            if new_d @ d < 0.3:
                break                                           # Knick > ~70° -> unplausibel
            d = 0.5 * d + 0.5 * new_d                           # Richtung glätten
            d /= np.linalg.norm(d)
            if first and d[0] > 0.1:
                break                                           # zeigt zurück zum Roboter
            p = q
            if in_front(p):
                path.append((p[0], p[1], rad))
                if i % spawn_every == 0:
                    spawns += [(p.copy(), v, ring, d.copy()) for v, ring in openings(p, d, rad)]
        return path, spawns, d

    def label(d):
        # Draufsicht: Zeile kleiner = vorwärts, Spalte kleiner = links (+Y)
        if d[1] < -0.5:
            return 'links'
        if d[1] > 0.5:
            return 'rechts'
        return 'geradeaus'

    # Start: unterste Zeile, in der quer zum Roboter ein Kreis passt, der beide Seiten
    # berührt und ganz vor dem Roboter liegt. Gesucht wird ab der Roboterachse.
    p = None
    for r in range(lf.bh - 1, -1, -3):
        q = best_on(np.array([r, lf.bw / 2]), np.array([0.0, 1.0]), int(lf.max_width / 2 * s))
        if q is not None and dt[int(q[0]), int(q[1])] < max_radius * s and in_front(q):
            p = q
            break
    if p is None:
        return []

    visited = np.zeros((lf.bh, lf.bw), np.uint8)            # schon abgedeckte Fläche
    branches = []
    # (Start, Richtung, Ringpunkt, Richtung des Elternasts, Eltern-Index)
    queue = [(p, np.array([-1.0, 0.0]), None, None, None)]
    cos_turn = np.cos(np.deg2rad(min_turn))
    tries = 0
    while queue and len(branches) < max_branches and tries < max_tries:
        p0, d0, ring, d_parent, parent = queue.pop(0)
        tries += 1
        if ring is not None:
            rq = np.round(ring).astype(int)
            if not inside(rq) or visited[rq[0], rq[1]]:
                continue                                    # Öffnung schon verfolgt
        path, spawns, d_end = trace(p0, d0, parent is None)
        # Gesamtrichtung des Asts: vom Startpunkt bis zum Ende (robuster als die Endrichtung).
        overall = np.array(path[-1][:2]) - np.array(path[0][:2])
        if np.linalg.norm(overall) > 1e-6:
            overall /= np.linalg.norm(overall)
        else:
            overall = d_end
        if parent is not None and (len(path) < 5 or overall @ d_parent > cos_turn):
            continue                    # zu kurz oder biegt nicht ab -> keine echte Abzweigung
        idx = len(branches)
        branches.append({'path': path, 'parent': parent, 'dir': label(overall)})
        for r_, c_, rad in path:
            cv2.circle(visited, (int(c_), int(r_)), max(3, int(0.5 * rad)), 1, -1)
        queue += [(sp, v, rg, dp, idx) for sp, v, rg, dp in spawns]
    return branches


def circle_path(lf, bird, res=None, **kw):
    """Nur der Hauptweg (Ast 0) von circle_tree."""
    tree = circle_tree(lf, bird, res, **kw)
    return tree[0]['path'] if tree else []


BRANCH_COLORS = [(0, 140, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 0, 255),
                 (255, 255, 255)]


def draw_circles(out, branches, every=4):
    """Kreise (dünn, cyan) und Mittelpunkt-Wege einzeichnen (Hauptweg orange, Äste bunt).
    branches: Ergebnis von circle_tree oder ein einzelner Pfad."""
    if branches and not isinstance(branches[0], dict):
        branches = [{'path': branches}]
    for k, br in enumerate(branches):
        path = br['path']
        for i, (r, c, rad) in enumerate(path):
            if i % every == 0:
                cv2.circle(out, (int(c), int(r)), int(rad), (255, 255, 0), 1, cv2.LINE_AA)
        if len(path) > 1:
            pts = np.array([[c, r] for r, c, _ in path], np.int32)
            cv2.polylines(out, [pts], False, BRANCH_COLORS[k % len(BRANCH_COLORS)], 2,
                          cv2.LINE_AA)
    return out
