"""Fahrweg über das Skelett (Mittelachse) der freien Fläche zwischen den gelben Linien.

Die Mittelpunkte aller Kreise, die in die freie Fläche passen und die Linien berühren,
bilden die Mittelachse. Die liefert eine Skelettierung direkt, inklusive aller
Abzweigungen. Ablauf (find_way):
  1. Draufsicht: gelb = Wand, kleine Lücken schließen (closing). Frei = sichtbar und nicht
     gelb, nur die zusammenhängende Fläche, in der der Roboter steht.
  2. Skelett der freien Fläche (Zhang-Suen-Verfahren) -> Graph aus Knoten (Kreuzungen)
     und Kanten (Wegstücke). Die Fläche wird dafür über den Sichtrand hinaus verlängert
     (skeleton_in_view), sonst gabelt sich das Skelett dort, wo eine Spur aus dem Bild läuft.
  3. Stummel entfernen: Kanten mit freiem Ende, die weder aus dem Bild hinausführen noch
     ein echtes Spurstück haben (has_lane: Kreisradius bleibt auf >= 0.25 m etwa gleich;
     läuft ein Ast in eine Ecke, schrumpft der Radius stetig).
  4. Vom Roboter aus dem Skelett folgen. Hat ein Knoten nur einen Ausgang nach vorne,
     geht es weiter. Bei >= 2 Ausgängen ist das die Kreuzung: dort enden Weg und Suche.
     Als Kreuzung zählt sie nur, wenn ihr Kreis ganz im Sichtbereich liegt; sonst ist es
     eine Gabel am Sichtrand und der Weg folgt dem geradesten Ast.
  5. Ungültig sind Wege, die aus einer gelben Linie hinausführen (durch eine Lücke), ihr zu
     nahe kommen (< clear_min) oder auf eine Linie zeigen (gelb im Streifen vor dem
     Ausgang). Ungültige Ausgänge fallen weg, der Weg wird an so einer Stelle abgeschnitten.

Koordinaten: Draufsicht-Pixel (row, col) wie in spur_folgen.Draufsicht
(Zeile 0 = am weitesten vorne).
"""
import cv2
import numpy as np


def _thin_lut():
    """Zhang-Suen-Löschregel als Tabelle: [Teilschritt, Code der 8 Nachbarn] -> löschen?
    Code = p2*1 + p3*2 + p4*4 + ... + p9*128 (Ring im Uhrzeigersinn ab oben)."""
    lut = np.zeros((2, 256), bool)
    for code in range(256):
        p = [(code >> i) & 1 for i in range(8)]            # p2, p3, ..., p9
        p2, p3, p4, p5, p6, p7, p8, p9 = p
        n = sum(p)                                         # Nachbarn
        a = sum(p[i] == 0 and p[(i + 1) % 8] == 1 for i in range(8))   # Übergänge 0->1
        ok = 2 <= n <= 6 and a == 1
        lut[0, code] = ok and p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0
        lut[1, code] = ok and p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0
    return lut


_THIN_LUT = _thin_lut()
# Gewichte der Nachbarn: p9 p2 p3 / p8 . p4 / p7 p6 p5
_THIN_W = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)


def thin(img):
    """Skelett eines Binärbilds (Zhang-Suen), 1 px breit, 8-zusammenhängend.
    Pro Teilschritt: Nachbar-Code jedes Pixels per filter2D, Löschregel aus der Tabelle."""
    img = img.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            code = cv2.filter2D(img, -1, _THIN_W, borderType=cv2.BORDER_CONSTANT)
            m = _THIN_LUT[step][code] & (img == 1)
            if m.any():
                img[m] = 0
                changed = True
        if not changed:
            return img.astype(bool)


def skeleton_in_view(free, valid, ext, step=2):
    """Skelett der freien Fläche, auf den Sichtbereich zugeschnitten.

    Läuft eine Spur aus dem Bild, wäre der Sichtrand eine Wand und das Skelett würde sich
    dort in die Ecken gabeln (Schein-Kreuzung). Deshalb wird die Fläche vorher um ext px
    in den nicht sichtbaren Bereich verlängert und das Skelett danach abgeschnitten.
    Gerechnet wird auf 1/step Auflösung (schneller), dann zurück auf volle Größe."""
    e = max(1, ext // step)
    f = np.pad(free[::step, ::step], e)
    v = np.pad(valid[::step, ::step], e)
    d = cv2.distanceTransform((~f).astype(np.uint8), cv2.DIST_L2, 3)
    sk = thin(f | (~v & (d <= e)))[e:-e, e:-e].astype(np.uint8)
    h, w = free.shape
    sk = cv2.resize(sk, (sk.shape[1] * step, sk.shape[0] * step),
                    interpolation=cv2.INTER_NEAREST)[:h, :w]
    sk = np.pad(sk, ((0, h - sk.shape[0]), (0, w - sk.shape[1])))
    return thin(sk.astype(bool) & valid)


_RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def graph(skel, merge_px=0):
    """Skelett -> (Knoten {id: (row, col)}, Kanten [{'pts': (N, 2) geordnet, 'a', 'b'}]).

    Kreuzungspixel: >= 3 Übergänge im 8er-Ring. a/b = Knoten an den Enden (None = freies
    Ende). Knoten, die durch eine Kante < merge_px verbunden sind, werden zusammengelegt."""
    P = np.pad(skel.astype(np.uint8), 1)
    h, w = skel.shape
    ring = [P[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] for dr, dc in _RING]
    cross = sum((ring[i] == 0) & (ring[(i + 1) % 8] == 1) for i in range(8))
    junc = skel & (cross >= 3)
    junc = cv2.dilate(junc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & skel
    n_j, jlab = cv2.connectedComponents(junc.astype(np.uint8), connectivity=8)
    nodes = {i: np.argwhere(jlab == i).mean(0) for i in range(1, n_j)}
    jnear = cv2.dilate(jlab.astype(np.uint16), np.ones((3, 3), np.uint8))   # Knoten-ID daneben

    seg = skel & ~junc
    n_s, slab = cv2.connectedComponents(seg.astype(np.uint8), connectivity=8)
    edges = []
    for i in range(1, n_s):
        pix = {tuple(p) for p in np.argwhere(slab == i)}
        nb = {p: [(p[0] + dr, p[1] + dc) for dr, dc in _RING if (p[0] + dr, p[1] + dc) in pix]
              for p in pix}
        ends = [p for p in pix if len(nb[p]) <= 1]
        if not ends:
            continue                                        # geschlossener Ring
        # Breitensuche ab einem Ende; der Weg zum entferntesten Pixel ist das Wegstück
        # (einzelne Treppenstufen-Pixel des Skeletts fallen dabei weg).
        prev, queue = {ends[0]: None}, [ends[0]]
        for cur in queue:
            for q in nb[cur]:
                if q not in prev:
                    prev[q] = cur
                    queue.append(q)
        cur, pts = queue[-1], []
        while cur is not None:
            pts.append(cur)
            cur = prev[cur]
        pts = np.array(pts)
        a, b = int(jnear[tuple(pts[0])]), int(jnear[tuple(pts[-1])])
        edges.append({'pts': pts, 'a': a or None, 'b': b or None})

    # Knoten, die über ein sehr kurzes Stück verbunden sind, zusammenlegen (z.B. Kreuzung).
    if merge_px:
        parent = {i: i for i in nodes}

        def root(i):
            while parent[i] != i:
                i = parent[i]
            return i
        keep = []
        for e in edges:
            if e['a'] and e['b'] and len(e['pts']) < merge_px:
                parent[root(e['a'])] = root(e['b'])
            else:
                keep.append(e)
        groups = {}
        for i in nodes:
            groups.setdefault(root(i), []).append(nodes[i])
        nodes = {i: np.mean(g, 0) for i, g in groups.items()}
        for e in keep:
            e['a'] = root(e['a']) if e['a'] else None
            e['b'] = root(e['b']) if e['b'] else None
        edges = keep
    return nodes, edges


def _length(pts):
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def _ahead(pts, dist):
    """Vektor vom ersten Punkt zum Punkt dist weiter auf dem Weg (bzw. zum letzten)."""
    d = np.cumsum(np.r_[0, np.hypot(*np.diff(pts, axis=0).T)])
    return pts[min(int(np.searchsorted(d, dist)), len(pts) - 1)] - pts[0]


def _dir(pts, n_px):
    """Einheitsvektor vom ersten Punkt zum Punkt n_px weiter (bzw. zum letzten)."""
    q = _ahead(pts, n_px)
    return q / (np.linalg.norm(q) + 1e-9)


def has_lane(pts, dt, r_min, need, rmin_frac=0.9, max_slope=0.3):
    """Hat das Wegstück ein echtes Spurstück? Mind. need px am Stück, auf denen der
    Kreisradius >= rmin_frac * r_min ist und sich kaum ändert (<= max_slope px je px Weg).
    Ein Stummel in eine Ecke hat das nicht: dort schrumpft der Radius stetig (~0.7 px/px)."""
    d = dt[pts[:, 0], pts[:, 1]].astype(float)
    k = 5                                                   # über 5 px glätten
    if len(d) < max(k, need):
        return False
    dd = np.convolve(d, np.ones(k) / k, mode='same')
    step = np.hypot(*np.diff(pts, axis=0).T)
    slope = np.abs(np.diff(dd)) / np.maximum(step, 1e-6)
    good = (slope <= max_slope) & (dd[1:] >= rmin_frac * r_min)
    run = best = 0.0
    for g, st in zip(good, step):
        run = run + st if g else 0.0
        best = max(best, run)
    return best >= need


def clear_until(pts, dt, clear_px):
    """Anzahl Punkte vom Anfang, die mindestens clear_px von jeder Linie entfernt sind
    (len(pts) = ganzer Weg frei)."""
    p = np.round(pts).astype(int)
    bad = np.flatnonzero(dt[p[:, 0], p[:, 1]] < clear_px)
    return int(bad[0]) if len(bad) else len(pts)


def aims_at_line(pts, walls, valid, length_px, half_px, start_px=0):
    """Zeigt der Weg auf eine Linie? Streifen (Breite 2*half_px) vom Startpunkt aus in
    Wegrichtung, Länge length_px: liegt darin ein gelbes Pixel -> True."""
    d = _dir(pts, length_px)
    n = np.array([-d[1], d[0]])
    h, w = walls.shape
    for a in np.arange(start_px, length_px + 1, 2.0):
        for b in np.arange(-half_px, half_px + 1, 2.0):
            r, c = np.round(pts[0] + a * d + b * n).astype(int)
            if 0 <= r < h and 0 <= c < w and valid[r, c] and walls[r, c]:
                return True
    return False


def find_way(lf, bird, min_radius=0.39, close=0.5, lane_len=0.25, exit_len=0.4,
             merge=0.3, max_back=135, edge_px=5, extend=0.8, clear_min=0.2, aim_len=0.6,
             aim_half=0.15, hidden=None):
    """Draufsicht (bool, True = gelb) -> Weg vom Roboter bis zur ersten Kreuzung.

    hidden: Draufsicht (bool), die verdeckt ist (z.B. hinter einer Person) oder None. Sie
    zählt wie der Bereich außerhalb des Sichtfelds: nicht frei, aber auch keine Wand. Sonst
    fehlt dort eine Linie, die freie Fläche läuft durch die Lücke aus der Spur und der Weg
    mit ihr; als Wand dagegen teilt eine Person mitten auf der Spur diese in zwei Äste
    (Schein-Kreuzung).

    Rückgabe dict:
      'path'  (N, 2) Weg (row, col) vom Roboter nach vorne; endet an der Kreuzung,
              einem Sackgassen-Ende oder am Rand des Sichtbereichs.
      'node'  (row, col) der Kreuzung (Mittelpunkt, an dem sich die Wege teilen) oder None
      'exits' Liste der Ausgänge an der Kreuzung, je (M, 2) vom Knoten weg
      'skel', 'dt' (Abstand zur nächsten Linie in px = Kreisradius), 'free' für das Debug-Bild
      'rejected' verworfene Ausgänge (zu nah an / zeigt auf eine Linie), für das Debug-Bild
    Längen in m. Ein Ausgang zählt, wenn er >= exit_len lang ist, nicht nach hinten zeigt
    (> max_back Grad zur Ankunftsrichtung), überall >= clear_min von den Linien entfernt
    bleibt und nicht auf eine Linie zeigt (Streifen aim_len lang, 2*aim_half breit)."""
    s = lf.s
    out = {'path': np.zeros((0, 2)), 'node': None, 'exits': [], 'skel': None, 'dt': None,
           'free': None, 'rejected': []}
    valid = lf.valid if hidden is None else lf.valid & ~hidden    # gesehen
    k = max(3, int(close * s) | 1)
    walls = cv2.morphologyEx(bird.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    dt = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5)
    dt = np.minimum(dt, 10 * s)              # ohne gelbe Pixel liefert OpenCV ~1e38
    out['dt'] = dt
    free = valid & ~walls
    # Nur die Fläche, in der der Roboter steht (unterste Zeile, möglichst mittig).
    _, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    bottom = np.flatnonzero(free[-1])
    if len(bottom) == 0:
        return out
    c0 = bottom[np.argmin(np.abs(bottom - lf.bw / 2))]
    free = lab == lab[-1, c0]
    out['free'] = free

    skel = skeleton_in_view(free, valid, int(extend * s))
    # Abstand zum nicht sichtbaren Bereich (inkl. Bildrand und verdeckter Fläche)
    seen = np.pad(valid.astype(np.uint8), 1)
    d_unseen = cv2.distanceTransform(seen, cv2.DIST_L2, 3)[1:-1, 1:-1]
    # Stummel entfernen: Kanten mit freiem Ende, die weder ein echtes Spurstück haben
    # (has_lane) noch aus dem Sichtbereich hinausführen (Ende am Sichtrand).
    for _ in range(3):
        _, edges = graph(skel)
        cut = False
        for e in edges:
            if (e['a'] is None) == (e['b'] is None):
                continue                                    # beide Enden frei/Knoten
            end = e['pts'][0] if e['a'] is None else e['pts'][-1]
            if d_unseen[end[0], end[1]] <= edge_px:
                continue                                    # führt aus dem Bild hinaus
            if not has_lane(e['pts'], dt, min_radius * s, lane_len * s):
                skel[e['pts'][:, 0], e['pts'][:, 1]] = False
                cut = True
        if not cut:
            break
    out['skel'] = skel
    nodes, edges = graph(skel, merge_px=int(merge * s))
    if not edges:
        return out

    # Start: Skelettpunkt, der dem Roboter (unten Mitte) am nächsten liegt.
    robot = np.array([lf.bh, lf.bw / 2])
    i, j = min(((i, j) for i, e in enumerate(edges) for j in range(len(e['pts']))),
               key=lambda ij: np.hypot(*(edges[ij[0]]['pts'][ij[1]] - robot)))
    e = edges[i]
    # Richtung: zu dem Ende, das weiter vorne liegt
    if e['pts'][0][0] < e['pts'][-1][0]:
        path, node = list(e['pts'][:j + 1][::-1]), e['a']
    else:
        path, node = list(e['pts'][j:]), e['b']
    used = {i}
    while node is not None:
        arrive = path[-1] - path[max(0, len(path) - int(0.5 * s))]
        arrive = arrive / (np.linalg.norm(arrive) + 1e-9)
        exits = []
        for i, f in enumerate(edges):
            if i in used or node not in (f['a'], f['b']):
                continue
            pts = f['pts'] if f['a'] == node else f['pts'][::-1]
            pts = np.vstack([nodes[node][None], pts])
            if _length(pts) < exit_len * s and (f['a'] is None or f['b'] is None):
                continue                                    # zu kurz
            if np.degrees(np.arccos(np.clip(_dir(pts, 0.5 * s) @ arrive, -1, 1))) > max_back:
                continue                                    # zeigt nach hinten
            if clear_until(pts, dt, clear_min * s) < len(pts) or \
                    aims_at_line(pts, walls, valid, aim_len * s, aim_half * s):
                out['rejected'].append(pts)                 # zu nah an / zeigt auf Linie
                continue
            exits.append((i, pts, f['b'] if f['a'] == node else f['a']))
        path.append(nodes[node])
        if not exits:
            break
        if len(exits) >= 2:
            # Kreuzung nur, wenn ihr Kreis ganz im Sichtbereich liegt (er berührt Linien).
            # Sonst ist es eine Gabel am Sichtrand bzw. im toten Winkel neben dem Roboter:
            # dann dem Ast folgen, der am geradesten weiterführt.
            r, c = np.round(nodes[node]).astype(int)
            if dt[r, c] <= d_unseen[r, c] + 3:
                out['node'] = nodes[node]
                out['exits'] = [p for _, p, _ in exits]
                break
            exits.sort(key=lambda x: -(_dir(x[1], 0.5 * s) @ arrive))
        i, pts, node = exits[0]                             # weiter auf diesem Ast
        used.add(i)
        path += list(pts[1:])
    path = np.array(path, float)
    n = clear_until(path, dt, clear_min * s)                # zu nah: abschneiden
    if hidden is not None and hidden.any():
        # Berührt der Kreis um einen Wegpunkt die verdeckte Fläche, ist dort eine Seite der
        # Spur nicht gesehen: Das Skelett rückt zur Lücke hin (hinter einer Person auf der
        # Linie fehlt die Linie). Der Weg endet davor, der gespeicherte bleibt. Es zählt nur
        # Verdecktes, das direkt an die freie Fläche grenzt und dort keine erkannte Linie ist:
        # Liegt eine Linie dazwischen oder wird sie trotz Box gesehen (Person auf oder hinter
        # der Linie), ist der Spurrand gesehen. Der Kreis zählt bis 2 * min_radius, auf offener
        # Fläche wäre er sonst riesig.
        touch = hidden & ~walls & cv2.dilate(free.astype(np.uint8),
                                             np.ones((5, 5), np.uint8)).astype(bool)
        # Kleine Berührstellen (Box streift den Rand einer gesehenen Linie) zählen nicht: Eine
        # echte Lücke in einer Linie ergibt einen Streifen von mind. ~0.1 m.
        n_t, lab_t, stats, _ = cv2.connectedComponentsWithStats(touch.astype(np.uint8), 8)
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 0.3 * s)
        touch &= ~np.isin(lab_t, small[small > 0])
        if touch.any():
            d_hidden = cv2.distanceTransform((~touch).astype(np.uint8), cv2.DIST_L2, 3)
            p = np.clip(np.round(path).astype(int), 0, [lf.bh - 1, lf.bw - 1])
            radius = np.minimum(dt[p[:, 0], p[:, 1]], 2 * min_radius * s)
            near = np.flatnonzero(d_hidden[p[:, 0], p[:, 1]] < radius + 2)
            if len(near):
                n = min(n, int(near[0]))
    out['path'] = path[:max(1, n)]
    if len(out['path']) < len(path):
        out['node'], out['exits'] = None, []
    return out


BRANCH_COLORS = [(255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 0, 255)]


def polyline(img, pts, color, thickness):
    """Linienzug durch (N, 2) Punkte (row, col) zeichnen."""
    cv2.polylines(img, [pts[:, ::-1].astype(np.int32)], False, color, thickness, cv2.LINE_AA)


def draw_way(out, way, every=0.5, s=100, chosen=None):
    """Skelett (grau), Weg (orange) mit Kreisen alle `every` m (cyan), Kreuzung mit
    Kreis (rot) und Ausgängen (bunt; gewählter dick), verworfene Ausgänge (dünn rot)."""
    if way['skel'] is not None:
        out[way['skel']] = (120, 120, 120)
    dt, path = way['dt'], way['path']
    if len(path) > 1:
        acc = every * s                                     # erster Kreis am Roboter
        for i, p in enumerate(path):
            if i:
                acc += np.hypot(*(p - path[i - 1]))
            if acc >= every * s:
                r, c = int(p[0]), int(p[1])
                if 0 <= r < dt.shape[0] and 0 <= c < dt.shape[1]:
                    cv2.circle(out, (c, r), int(dt[r, c]), (255, 255, 0), 1, cv2.LINE_AA)
                acc = 0.0
        polyline(out, path, (0, 140, 255), 2)
    for ex in way.get('rejected', []):
        polyline(out, ex, (0, 0, 200), 1)
    for k, ex in enumerate(way['exits']):
        polyline(out, ex, BRANCH_COLORS[k % len(BRANCH_COLORS)], 4 if chosen == k else 2)
    if way['node'] is not None:
        r, c = int(way['node'][0]), int(way['node'][1])
        cv2.circle(out, (c, r), int(dt[r, c]), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(out, (c, r), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    return out
