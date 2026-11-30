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
      * kurze Unterbrechungen einer geraden Linie (z.B. von einem Pfeiler verdeckt) werden
        überbrückt (bridge_gaps).
  - Der Grat wird fein (step) verfolgt, ausgegeben wird aber nur alle circle_spacing
    (0.5 m Weglänge) ein Kreis. Kreise kleiner als min_radius (Spurbreite im engen Gang nach
    der ersten Linkskurve, ca. 0.4 m) werden nicht gelegt.
  - Endet ein Weg, weil direkt voraus eine quer liegende gelbe Linie ist (z.B. T-Kreuzung,
    Spurende), wird davor der größtmögliche Kreis gelegt, der keine gelbe Linie schneidet
    und ganz im sichtbaren Bereich liegt.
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
    return bridge_gaps(walls.astype(bool), lf.s)


def bridge_gaps(walls, s, max_gap=1.0, max_angle=30, min_len=0.2, max_ratio=0.25):
    """Unterbrechungen in geraden Linien schließen (z.B. Linie hinter einem Pfeiler).

    Jedes zusammenhängende Linienstück, das gerade ist (Breite/Länge <= max_ratio, Länge
    >= min_len m), bekommt eine Achse und zwei Enden. Zwei solche Stücke werden verbunden,
    wenn sie in einer Flucht liegen: Achsen und Verbindung der nächstgelegenen Enden
    weichen höchstens max_angle Grad voneinander ab, Lücke <= max_gap m.
    An echten Abzweigungen knickt die Linie ab (L-Form) -> das Stück ist nicht gerade
    bzw. die Enden zeigen nicht aufeinander, dort wird nichts geschlossen."""
    n, lab = cv2.connectedComponents(walls.astype(np.uint8), connectivity=8)
    pieces = []                                             # (Achse, [Ende1, Ende2], Breite)
    for i in range(1, n):
        pts = np.argwhere(lab == i).astype(float)
        if len(pts) < 10:
            continue
        mean = pts.mean(0)
        ev, evec = np.linalg.eigh(np.cov((pts - mean).T))
        major, minor = np.sqrt(max(ev[1], 1e-9)), np.sqrt(max(ev[0], 0))
        length = major * np.sqrt(12)                        # Länge eines gleichmäßigen Streifens
        if length < min_len * s or minor / major > max_ratio:
            continue                                        # zu kurz oder nicht gerade
        axis = evec[:, 1]
        proj = (pts - mean) @ axis
        ends = [pts[proj <= proj.min() + 3].mean(0), pts[proj >= proj.max() - 3].mean(0)]
        pieces.append((axis, ends, minor * np.sqrt(12)))
    if len(pieces) < 2:
        return walls
    out = walls.astype(np.uint8)
    cos_max = np.cos(np.deg2rad(max_angle))
    for a in range(len(pieces)):
        for b in range(a + 1, len(pieces)):
            ax_a, ends_a, w_a = pieces[a]
            ax_b, ends_b, w_b = pieces[b]
            if abs(ax_a @ ax_b) < cos_max:
                continue                                    # nicht parallel
            pa, pb = min(((p, q) for p in ends_a for q in ends_b),
                         key=lambda pq: np.linalg.norm(pq[0] - pq[1]))
            gap = np.linalg.norm(pb - pa)
            if gap < 1 or gap > max_gap * s:
                continue
            g = (pb - pa) / gap
            if abs(g @ ax_a) < cos_max or abs(g @ ax_b) < cos_max:
                continue                                    # Enden zeigen nicht aufeinander
            th = int(np.clip(min(w_a, w_b), 3, 15))
            cv2.line(out, (int(pa[1]), int(pa[0])), (int(pb[1]), int(pb[0])), 1, th)
    return out.astype(bool)


def crosses(walls, p, q):
    """True, wenn die Strecke p -> q (row, col) ein Hindernis-Pixel berührt."""
    n = int(np.ceil(np.abs(q - p).max())) + 1
    rr = np.clip(np.round(np.linspace(p[0], q[0], n)).astype(int), 0, walls.shape[0] - 1)
    cc = np.clip(np.round(np.linspace(p[1], q[1], n)).astype(int), 0, walls.shape[1] - 1)
    return bool(walls[rr, cc].any())


def line_features(walls, valid, eps=2.0, max_corner_angle=150, border=3, min_run=6):
    """Kanten und Ecken der gelben Flächen (Pixelkoordinaten row, col).

    Die Umrisse der gelben Flächen werden zu Polygonen vereinfacht (approxPolyDP, eps px):
    jede Polygonseite ist eine Kante, jeder Eckpunkt mit Innenwinkel <= max_corner_angle,
    der mit der Spitze in die freie Fläche zeigt, eine Ecke. Am Rand des Sichtbereichs
    (künstlich abgeschnitten) gibt es keine Ecken; von Kanten zählt nur der sichtbare Teil.
    Rückgabe: (A, B) Kanten-Endpunkte (M, 2) und V Ecken (K, 2)."""
    w = walls.astype(np.uint8)
    contours, _ = cv2.findContours(w, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    blind = np.pad(~valid.astype(bool), border, constant_values=True)   # Sichtrand
    blind = cv2.dilate(blind.astype(np.uint8), np.ones((2 * border + 1,) * 2, np.uint8))
    blind = blind[border:-border, border:-border].astype(bool)
    h, wd = walls.shape

    def at_border(pt):
        r, c = int(round(pt[0])), int(round(pt[1]))
        return not (0 <= r < h and 0 <= c < wd) or blind[r, c]

    A, B, V = [], [], []
    cos_max = np.cos(np.deg2rad(max_corner_angle))
    for cnt in contours:
        if len(cnt) < 3:
            continue
        poly = cv2.approxPolyDP(cnt, eps, True)[:, 0, ::-1].astype(float)   # (row, col)
        n = len(poly)
        if n < 2:
            continue
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            L = np.linalg.norm(b - a)
            if L >= 2:
                # Nur die sichtbaren Stücke der Kante behalten (mind. min_run px lang).
                ts = np.linspace(0, 1, int(L) + 1)
                ok = np.array([not at_border(a + t * (b - a)) for t in ts] + [False])
                start = None
                for k, o in enumerate(ok):
                    if o and start is None:
                        start = k
                    elif not o and start is not None:
                        if k - start >= min_run:
                            A.append(a + ts[start] * (b - a))
                            B.append(a + ts[k - 1] * (b - a))
                        start = None
            if n < 3 or at_border(a):
                continue
            u1, u2 = poly[i - 1] - a, b - a
            l1, l2 = np.linalg.norm(u1), np.linalg.norm(u2)
            if l1 < 1e-6 or l2 < 1e-6:
                continue
            u1, u2 = u1 / l1, u2 / l2
            if u1 @ u2 < cos_max:
                continue                                    # fast gerade -> keine Ecke
            bis = u1 + u2
            bis /= np.linalg.norm(bis)
            q = np.round(a + 3 * bis).astype(int)            # Punkt im spitzen Winkel
            if 0 <= q[0] < h and 0 <= q[1] < wd and walls[q[0], q[1]]:
                V.append(a)                                 # spitze Seite ist gelb -> Ecke
    A, B, V = (np.array(x, float).reshape(-1, 2) for x in (A, B, V))
    return A, B, V


def touches(C, R, A, B, V, tol=2.0, merge=8.0):
    """Für Kreise (Mittelpunkte C (N, 2), Radien R (N,)) die berührten Kanten und Ecken
    zählen -> (n_kanten, n_ecken, Berührpunkte je Kreis).

    Kante berührt: Lotfußpunkt liegt im Inneren der Kante und Abstand <= R + tol.
    Ecke berührt: Abstand zum Eckpunkt <= R + tol, aber nicht, wenn der Kreis schon eine
    Kante berührt, die an dieser Ecke endet (dann liegt die Ecke nur wegen der Toleranz
    knapp dran). Berührpunkte, die näher als merge px beieinander liegen, zählen als einer."""
    n = len(C)
    pts = [[] for _ in range(n)]
    if len(A):
        AB = B - A
        L = np.linalg.norm(AB, axis=1)
        t = ((C[:, None] - A[None]) * AB[None]).sum(2) / (L ** 2)[None]
        foot = A[None] + t[..., None] * AB[None]
        d = np.linalg.norm(C[:, None] - foot, axis=2)
        tl = t * L[None]
        hit = (tl > 1) & (tl < L[None] - 1) & (d <= R[:, None] + tol)
        for i, j in zip(*np.nonzero(hit)):
            pts[i].append((foot[i, j], 'kante'))
    else:
        hit = np.zeros((n, 0), bool)
    if len(V):
        dv = np.linalg.norm(C[:, None] - V[None], axis=2)
        if len(A):
            # Ecke j ist Endpunkt von Kante e?  (V, M)
            end_of = ((np.linalg.norm(V[:, None] - A[None], axis=2) < 3)
                      | (np.linalg.norm(V[:, None] - B[None], axis=2) < 3))
            covered = (hit.astype(np.uint8) @ end_of.T.astype(np.uint8)) > 0   # (N, K)
        else:
            covered = np.zeros((n, len(V)), bool)
        for i, j in zip(*np.nonzero((dv <= R[:, None] + tol) & ~covered)):
            pts[i].append((V[j], 'ecke'))
    out = []
    for i in range(n):
        groups = []                                         # [punkt, art]
        for p, kind in sorted(pts[i], key=lambda x: x[1] != 'ecke'):   # Ecken zuerst
            for g in groups:
                if np.linalg.norm(g[0] - p) < merge:
                    break
            else:
                groups.append([p, kind])
        ne = sum(g[1] == 'kante' for g in groups)
        nc = sum(g[1] == 'ecke' for g in groups)
        out.append((ne, nc, groups))
    return out


def circle_tree(lf, bird, res=None, step=0.05, search=0.3, max_steps=80, max_radius=None,
                robot_x=-0.08, max_branches=6, margin=0.15, spawn_every=2, max_tries=80,
                min_turn=60, circle_spacing=0.5, end_search=1.5, end_angle=60,
                min_radius=0.39, touch_tol=2.0, max_branch_turn=70, lane_len=0.25,
                lane_drad=2.0, lane_rmin=0.9):
    """Wie ein einzelner Kreisweg, aber an Kreuzungen in ALLE Richtungen verzweigt.

    bird: bool-Draufsicht (True = gelb), res: Ergebnis von LaneFinder.find (für die
    Kantenverlängerung, optional). robot_x: Lage des Roboters (base_link) in Kamera-X (m).

    Rückgabe: Liste von Ästen {'path': [(row, col, radius_px), ...], 'trace': [...],
    'parent': index|None, 'dir': 'geradeaus'|'links'|'rechts', 'end_circle': bool,
    'blocked': bool}. blocked = der Ast endet, weil direkt voraus eine Linie liegt
    (Sackgasse); sonst endet er am Sichtrand o.ä. und geht vermutlich weiter.
    Ast 0 ist der Hauptweg ab dem Roboter. 'path' enthält nur die Kreise im Abstand
    circle_spacing (m Weglänge) plus ggf. den Endkreis, 'trace' den fein verfolgten Grat.
    Kreise mit Radius < min_radius (m) werden ausgelassen; ist die Stelle nach 0.5 m zu eng,
    wird der Kreis am nächsten Punkt gelegt, an dem er wieder groß genug ist.

    Endkreis: Liegt von einem Wegpunkt aus geradeaus (Startrichtung des Asts, beim Hauptweg
    = Fahrtrichtung des Roboters) innerhalb von end_search m eine quer liegende gelbe Linie
    (Winkel zur Fahrtrichtung >= end_angle Grad), wird einmal je Ast im freien Bereich um
    diesen Punkt (bis end_search m, ohne Linie zu überqueren) der größte Kreis gesucht, der keine gelbe Linie schneidet (Mittelpunkt sichtbar), die
    blockierende Linie berührt und dabei 3 Kanten, 2 Kanten + 1 Ecke oder 1 Kante + 2 Ecken
    der gelben Linien berührt (siehe line_features / touches; Toleranz touch_tol px).
    br['end_touch'] enthält dann die Berührpunkte [(row, col), 'kante'|'ecke'].

    Verzweigung: An jedem Mittelpunkt wird ein Ring knapp außerhalb des Kreises abgetastet
    (Radius + margin). Jede zusammenhängende freie Öffnung, die breit genug für eine Spur ist,
    seitlich liegt (30°..120° zur Fahrtrichtung) und ohne Linie zu kreuzen erreichbar ist,
    wird als neuer Ast verfolgt. Bereits abgedeckte Bereiche werden nicht doppelt verfolgt.
    Ein Ast zählt nur, wenn seine Gesamtrichtung (Start -> Ende) mindestens min_turn Grad
    von der Richtung des Elternasts abweicht (echte Abzweigung; keine Stichäste in Ecken oder am Sichtrand).
    Ein Ast endet, sobald er sich mehr als max_branch_turn Grad von seiner Startrichtung
    wegdreht (verhindert, dass er durch die Kreuzung zurück zum Roboter läuft).
    Ein Abzweig zählt nur mit echtem Spurstück (has_lane: mind. lane_len m mit Kreis
    >= lane_rmin * min_radius und fast gleichem Radius); Äste, die nur in eine Ecke laufen
    (Radius schrumpft jeden Schritt), fallen weg.
    """
    s = lf.s
    if max_radius is None:
        max_radius = 0.6 * lf.max_width
    walls = build_walls(lf, bird, res)
    dt = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5)  # Abstand in px
    # Endkreis: genauer Abstand zu den gelben Linien (inkl. verlängerter Seitenkanten).
    # Der Kreis darf in den nicht sichtbaren Bereich ragen, nur der Mittelpunkt muss
    # sichtbar sein. Er ist durch die 3 Berührungen ohnehin begrenzt.
    dt_known = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)
    feat = None                                             # Kanten/Ecken, erst bei Bedarf
    rows_all, cols_all = np.mgrid[0:lf.bh, 0:lf.bw]
    cos_end = np.cos(np.deg2rad(end_angle))
    cos_branch = np.cos(np.deg2rad(max_branch_turn))
    _, wlab = cv2.connectedComponents(walls.astype(np.uint8), connectivity=8)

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

    r_min = min_radius * s

    def line_ahead(p, d):
        """Erstes Linienpixel geradeaus von p (Richtung d, bis end_search m), falls die Linie
        dort quer liegt (Winkel zu d >= end_angle). Sonst None."""
        hit = None
        for t in range(1, int(end_search * s) + 1):
            q = np.round(p + t * d).astype(int)
            if not inside(q):
                return None
            if walls[q[0], q[1]]:
                hit = q
                break
        if hit is None:
            return None
        # Lage der Linie an der Trefferstelle: Hauptachse der Linienpixel im Umkreis.
        rad = int(0.25 * s)
        r0, r1 = max(0, hit[0] - rad), min(lf.bh, hit[0] + rad + 1)
        c0, c1 = max(0, hit[1] - rad), min(lf.bw, hit[1] + rad + 1)
        sub = wlab[r0:r1, c0:c1] == wlab[hit[0], hit[1]]
        rr, cc = np.nonzero(sub)
        near = (rr + r0 - hit[0]) ** 2 + (cc + c0 - hit[1]) ** 2 <= rad ** 2
        pts = np.stack([rr[near] + r0, cc[near] + c0], 1).astype(float)
        if len(pts) < 5:
            return None
        ev, evec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
        axis = evec[:, 1]                                       # Richtung der Linie
        if abs(axis @ d) > cos_end:
            return None                                         # Linie läuft eher längs
        return hit

    def end_circle(p, d):
        """Größter Kreis vor der quer liegenden Linie, auf die der Weg bei p (Richtung d)
        stößt: er berührt diese Linie, schneidet keine gelbe Linie und liegt ganz im
        sichtbaren Bereich. Mittelpunkt: von p aus ohne Linienquerung erreichbar,
        höchstens end_search m von p entfernt."""
        nonlocal feat
        p0 = np.round(p).astype(int)
        hit = line_ahead(p, d)                       # quer liegende Linie geradeaus
        if hit is None:
            return None
        line = (wlab != wlab[hit[0], hit[1]]).astype(np.uint8)
        dt_line = cv2.distanceTransform(line, cv2.DIST_L2, 5)   # Abstand zur blockierenden Linie
        win = (((rows_all - p[0]) ** 2 + (cols_all - p[1]) ** 2 <= (end_search * s) ** 2)
               & (dt_known > 0) & lf.valid.astype(bool))
        if not win[p0[0], p0[1]]:
            return None
        _, lab = cv2.connectedComponents(win.astype(np.uint8), connectivity=4)
        region = lab == lab[p0[0], p0[1]]
        region &= dt_line <= dt_known + 1.5                       # Kreis berührt die Linie
        region &= lf.row_x[rows_all] - dt_known / s >= robot_x   # ganz vor dem Roboter
        region &= dt_known >= r_min                              # Mindestgröße
        if not region.any():
            return None
        if feat is None:
            feat = line_features(walls, lf.valid)
        cand = np.argwhere(region)
        R = dt_known[cand[:, 0], cand[:, 1]]
        order = np.argsort(-R)                                   # größte zuerst
        cand, R = cand[order].astype(float), R[order]
        for k in range(0, len(cand), 2000):                      # blockweise (Speicher)
            res_t = touches(cand[k:k + 2000], R[k:k + 2000], *feat, tol=touch_tol)
            for i, (ne, nc, groups) in enumerate(res_t):
                if (ne, nc) not in ((3, 0), (2, 1), (1, 2)):
                    continue
                r, c = cand[k + i]
                # Ein Berührpunkt muss vorne liegen (Linie quer voraus, max. 45° daneben).
                if any(((g[0] - (r, c)) / R[k + i]) @ d >= 0.7 for g in groups):
                    return (float(r), float(c), float(R[k + i])), \
                        [((float(g[0][0]), float(g[0][1])), g[1]) for g in groups]
        return None

    def trace(p, d, first):
        """Grat ab p in Richtung d verfolgen -> (Pfad, Abzweig-Kandidaten, Richtung, Endkreis)."""
        path = [(p[0], p[1], float(dt[int(p[0]), int(p[1])]))]
        spawns = []
        end, tried, blocked = None, False, False
        d_fwd = d.copy()                                        # "geradeaus" für diesen Ast
        for i in range(max_steps):
            if not tried and line_ahead(p, d_fwd) is not None:
                tried = True                                    # einmal je Ast suchen
                end = end_circle(p, d_fwd)            # (Kreis, Berührpunkte) oder None
            ahead = p + step * s * d
            if crosses(walls, p, ahead):
                blocked = True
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
            if not first and d @ d_fwd < cos_branch:
                break                                           # Ast dreht weg (z.B. zurück)
            p = q
            if in_front(p):
                path.append((p[0], p[1], rad))
                if i % spawn_every == 0:
                    spawns += [(p.copy(), v, ring, d.copy()) for v, ring in openings(p, d, rad)]
        return path, spawns, d, end, blocked

    def has_lane(path):
        """Hat der Ast ein echtes Spurstück? Mind. lane_len m am Stück, in denen der Kreis
        >= lane_rmin * min_radius ist und sich der Radius kaum ändert (<= lane_drad px je
        Schritt).
        Läuft ein Ast in eine Ecke, schrumpft der Radius dagegen bei jedem Schritt."""
        need = max(1, int(round(lane_len / step)))
        run = 0
        for a, b in zip(path, path[1:]):
            if b[2] >= lane_rmin * r_min and abs(b[2] - a[2]) <= lane_drad:
                run += 1
                if run >= need:
                    return True
            else:
                run = 0
        return False

    def thin(path, end):
        """Aus dem feinen Grat nur alle circle_spacing m Weglänge einen Kreis behalten,
        und nur Kreise mit Radius >= min_radius."""
        out, acc = [], circle_spacing                       # Startpunkt sofort prüfen
        for i, b in enumerate(path):
            if i > 0:
                a = path[i - 1]
                acc += np.hypot(b[0] - a[0], b[1] - a[1]) / s
            if acc >= circle_spacing - 1e-6 and b[2] >= r_min:
                out.append(b)
                acc = 0.0
        if end is not None and end[2] >= r_min:
            out.append(end)
        return out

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
    ends = []                                               # schon gelegte Endkreise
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
        path, spawns, d_end, end, blocked = trace(p0, d0, parent is None)
        end, end_touch = end if end is not None else (None, [])
        if end is not None and any(np.hypot(end[0] - e[0], end[1] - e[1]) < 3 for e in ends):
            end = None                                      # gleicher Endkreis wie anderer Ast
        # Gesamtrichtung des Asts: vom Startpunkt bis zum Ende (robuster als die Endrichtung).
        # Nur Punkte mit Kreis >= min_radius zählen (nicht das Auslaufen am Sichtrand).
        good = [t for t in path if t[2] >= r_min] or path
        overall = np.array(good[-1][:2]) - np.array(path[0][:2])
        if np.linalg.norm(overall) > 1e-6:
            overall /= np.linalg.norm(overall)
        else:
            overall = d_end
        # Sackgasse nur, wenn die Linie quer vor dem Ast liegt: driftet der Grat am Ende
        # seitlich in eine Ecke (Endrichtung > 45° neben der Gesamtrichtung), zählt es nicht.
        blocked = blocked and float(d_end @ overall) >= np.cos(np.deg2rad(45))
        if parent is not None and (len(path) < 5 or overall @ d_parent > cos_turn
                                   or not has_lane(path)):
            continue                    # zu kurz, biegt nicht ab oder nur Ecke -> kein Abzweig
        if end is not None:
            ends.append(end)
        idx = len(branches)
        if end is not None and end[2] < r_min:
            end = None                                      # Endkreis zu klein
        branches.append({'path': thin(path, end), 'trace': path, 'parent': parent,
                         'dir': label(overall), 'end_circle': end is not None,
                         'end_touch': end_touch if end is not None else [],
                         'blocked': blocked})
        for r_, c_, rad in path + ([end] if end else []):
            cv2.circle(visited, (int(c_), int(r_)), max(3, int(0.5 * rad)), 1, -1)
        # Vergleichsrichtung für Abzweige = Gesamtrichtung dieses Asts (die lokale Richtung
        # an der Kreuzung ist durch das Glätten oft schon zur Öffnung hin verzogen).
        queue += [(sp, v, rg, overall, idx) for sp, v, rg, _ in spawns]
    return branches


def circle_path(lf, bird, res=None, **kw):
    """Nur der Hauptweg (Ast 0) von circle_tree."""
    tree = circle_tree(lf, bird, res, **kw)
    return tree[0]['path'] if tree else []


BRANCH_COLORS = [(0, 140, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 0, 255),
                 (255, 255, 255)]


def draw_circles(out, branches, every=1):
    """Kreise (dünn, cyan; Endkreis rot) und Mittelpunkt-Wege einzeichnen (Hauptweg orange,
    Äste bunt). branches: Ergebnis von circle_tree oder ein einzelner Pfad."""
    if branches and not isinstance(branches[0], dict):
        branches = [{'path': branches}]
    for k, br in enumerate(branches):
        circles = br['path']
        n_end = len(circles) - 1 if br.get('end_circle') else -1
        for i, (r, c, rad) in enumerate(circles):
            if i % every == 0 or i == n_end:
                color = (0, 0, 255) if i == n_end else (255, 255, 0)
                cv2.circle(out, (int(c), int(r)), int(rad), color, 1, cv2.LINE_AA)
        for (r, c), kind in br.get('end_touch', []):
            cv2.circle(out, (int(c), int(r)), 3, (0, 0, 255) if kind == 'ecke' else (0, 255, 255),
                       -1, cv2.LINE_AA)                     # Ecke rot, Kante gelb
        path = br.get('trace', circles)
        if len(path) > 1:
            pts = np.array([[c, r] for r, c, _ in path], np.int32)
            cv2.polylines(out, [pts], False, BRANCH_COLORS[k % len(BRANCH_COLORS)], 2,
                          cv2.LINE_AA)
    return out
