#!/usr/bin/env python3
"""Erstellt aus einer Bildschirmaufnahme der Gazebo-GUI (stiege.mp4) ein YOLO-Dataset
für die Klasse "stair".

Ablauf:
  1. Frames extrahieren (jeder --step-te), nur die 3D-Ansicht (--crop), fast gleiche
     Frames überspringen.
  2. Vorlabeln mit YOLOE prompt-free (kennt "stair"/"stairs"/"stairwell").
  3. Ergebnis: <out>/all/images, <out>/all/labels (YOLO-Format) + review/-Raster
     zum Durchsehen. Mit --drop/--split wird danach das Train/Val-Dataset gebaut.

  conda activate mvsr
  python tools/stiegen_dataset.py extract --video tools/stiege.mp4
  python tools/stiegen_dataset.py relabel --ref 42          # Bild-Prompt aus Frame 42
  # Roboterkamera-Aufnahme (ros2 bag record --topics /camera/image_raw):
  python tools/stiegen_dataset.py extract --bag rosbag2_... --step 5 \\
      --label-model dl_autonomous_driving/models/yolo11s_stiegen.pt --out datasets/stiegen_robot
  python tools/stiegen_dataset.py split --drop 12 57 ...   # schlechte Frames entfernen
  # nur die untersten 2 Stufen (unterer Teil der Stiegen-Maske):
  python tools/stiegen_dataset.py relabel-part --ref 42 --frac 0.19
  # nur den untersten Geländerpfosten:
  python tools/stiegen_dataset.py relabel-post
  # oder: nur geprüfte Frames (--keep) + Negativbeispiele (--clear), Rest verwerfen
  python tools/stiegen_dataset.py split --keep 0 3 6 ... --clear 687 690 ...
"""
import argparse
import glob
import os
import random
import shutil

import cv2
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(WS, 'datasets', 'stiegen')
YOLOE_PF = os.path.join(WS, 'dl_autonomous_driving', 'models', 'yoloe-11s-seg-pf.pt')
STAIR_NAMES = {'stair', 'stairs', 'stairwell'}


def frames_from_video(args):
    """Frames aus einer Bildschirmaufnahme: nur die 3D-Ansicht (--crop), auf --width skaliert."""
    x0, y0, x1, y1 = args.crop
    cap = cv2.VideoCapture(args.video)
    i = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i % args.step == 0:
            crop = im[y0:y1, x0:x1]
            w = args.width
            yield i, cv2.resize(crop, (w, int(w * crop.shape[0] / crop.shape[1])),
                                interpolation=cv2.INTER_AREA)
        i += 1


def frames_from_bag(args):
    """Frames aus einem ros2-bag (sensor_msgs/Image), Originalauflösung der Roboterkamera."""
    import rosbag2_py
    from cv_bridge import CvBridge
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=args.bag),
                rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[args.topic]))
    bridge, i = CvBridge(), 0
    while reader.has_next():
        _, data, _ = reader.read_next()
        if i % args.step == 0:
            yield i, bridge.imgmsg_to_cv2(deserialize_message(data, Image), 'bgr8')
        i += 1


def extract(args):
    """Frames extrahieren (Video oder Bag), Duplikate überspringen, vorlabeln."""
    img_dir = os.path.join(args.out, 'all', 'images')
    lbl_dir = os.path.join(args.out, 'all', 'labels')
    rev_dir = os.path.join(args.out, 'review')
    for d in (img_dir, lbl_dir, rev_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)

    source = frames_from_bag(args) if args.bag else frames_from_video(args)
    prev, frames, n = None, [], 0
    for i, im in source:
        n += 1
        small = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36)).astype(float)
        if prev is None or np.abs(small - prev).mean() > args.min_diff:
            frames.append((i, im))
            prev = small
    print(f'{n} Frames gelesen (jeder {args.step}.), {len(frames)} ohne Duplikate')

    # Vorlabeln: Standard YOLOE prompt-free (nur Stiegen-Klassen); ein eigenes
    # 1-Klassen-Modell (z. B. yolo11s_stiegen.pt) wird mit allen Klassen genutzt.
    from ultralytics import YOLO
    model = YOLO(args.label_model)
    ids = [k for k, v in model.names.items() if v.lower() in STAIR_NAMES]
    if len(model.names) == 1:
        ids = None
    n_pos = 0
    for fi, im in frames:
        name = f'stiege_{fi:05d}'
        cv2.imwrite(os.path.join(img_dir, name + '.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        r = model.predict(im, conf=args.conf, classes=ids, verbose=False)[0]
        h, w = im.shape[:2]
        lines = [f'0 {(bx0 + bx1) / 2 / w:.6f} {(by0 + by1) / 2 / h:.6f} '
                 f'{(bx1 - bx0) / w:.6f} {(by1 - by0) / h:.6f}'
                 for bx0, by0, bx1, by1 in r.boxes.xyxy.tolist()]
        n_pos += bool(lines)
        with open(os.path.join(lbl_dir, name + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
    print(f'{n_pos}/{len(frames)} Frames mit Stiegen-Box (conf >= {args.conf})')
    make_review(img_dir, lbl_dir, rev_dir)


def draw_labels(im, lbl_path, color=(0, 255, 0)):
    h, w = im.shape[:2]
    if os.path.isfile(lbl_path):
        for line in open(lbl_path).read().split('\n'):
            if line.strip():
                _, cx, cy, bw, bh = map(float, line.split())
                p0 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
                p1 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
                cv2.rectangle(im, p0, p1, color, max(2, w // 200))
    return im


def make_review(img_dir, lbl_dir, rev_dir, cols=5, rows=4, tile_w=320):
    """Raster mit je cols*rows Frames (grüne Box = Label, Nummer = Frame-Index)."""
    os.makedirs(rev_dir, exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    per = cols * rows
    for s in range(0, len(imgs), per):
        tiles = []
        for p in imgs[s:s + per]:
            im = cv2.imread(p)
            stem = os.path.splitext(os.path.basename(p))[0]
            im = draw_labels(im, os.path.join(lbl_dir, stem + '.txt'))
            im = cv2.resize(im, (tile_w, int(tile_w * im.shape[0] / im.shape[1])))
            cv2.rectangle(im, (0, 0), (60, 22), (0, 0, 0), -1)
            cv2.putText(im, stem.split('_')[1].lstrip('0') or '0', (3, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            tiles.append(im)
        th, tw = tiles[0].shape[:2]
        while len(tiles) < per:
            tiles.append(np.zeros((th, tw, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(os.path.join(rev_dir, f'review_{s // per:02d}.jpg'), grid)
    print(f'Review-Raster: {rev_dir}')


def relabel(args):
    """Alle Frames neu labeln mit YOLOE + Bild-Prompt: die Box eines guten Frames (--ref)
    dient als Beispiel, YOLOE sucht dasselbe Objekt in allen anderen Frames. Findet die
    Stiege deutlich zuverlässiger als das prompt-free-Modell."""
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    img_dir = os.path.join(args.out, 'all', 'images')
    lbl_dir = os.path.join(args.out, 'all', 'labels')
    ref = os.path.join(img_dir, f'stiege_{args.ref:05d}.jpg')
    h, w = cv2.imread(ref).shape[:2]
    rows = [list(map(float, ln.split())) for ln in
            open(ref.replace('images', 'labels').replace('.jpg', '.txt')) if ln.strip()]
    if not rows:
        raise SystemExit(f'Referenz-Frame {args.ref} hat kein Label.')
    boxes = np.array([[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                      for _, cx, cy, bw, bh in rows])
    model = YOLOE(os.path.join(os.path.dirname(YOLOE_PF), 'yoloe-11s-seg.pt'))
    vp = dict(bboxes=boxes, cls=np.zeros(len(boxes), int))
    imgs = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    n_pos = 0
    for s in range(0, len(imgs), 16):
        batch = imgs[s:s + 16]
        res = model.predict(batch, refer_image=ref, visual_prompts=vp,
                            predictor=YOLOEVPSegPredictor, conf=args.conf, verbose=False)
        for p, r in zip(batch, res):
            ih, iw = r.orig_shape
            lines = [f'0 {(x0 + x1) / 2 / iw:.6f} {(y0 + y1) / 2 / ih:.6f} '
                     f'{(x1 - x0) / iw:.6f} {(y1 - y0) / ih:.6f}'
                     for x0, y0, x1, y1 in r.boxes.xyxy.tolist()[:args.max_boxes]]
            n_pos += bool(lines)
            stem = os.path.splitext(os.path.basename(p))[0]
            with open(os.path.join(lbl_dir, stem + '.txt'), 'w') as f:
                f.write('\n'.join(lines) + ('\n' if lines else ''))
    print(f'{n_pos}/{len(imgs)} Frames mit Stiegen-Box (Bild-Prompt Frame {args.ref}, '
          f'conf >= {args.conf})')
    make_review(img_dir, lbl_dir, os.path.join(args.out, 'review'))


def relabel_part(args):
    """Nur die untersten Stufen labeln. YOLOE-seg (Bild-Prompt wie bei relabel) liefert eine
    Pixelmaske der ganzen Stiege; die Box umschließt die Maskenpixel im unteren
    --frac-Anteil der Maskenhöhe (2 Stufen ~ 0.19, gemessen in Frame 42: 90 von 473 px).
    Nur Frames mit vorhandener Stiegen-Box in all/labels. Ergebnis in all/<--name>/."""
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    img_dir = os.path.join(args.out, 'all', 'images')
    lbl_dir = os.path.join(args.out, 'all', 'labels')
    out_dir = os.path.join(args.out, 'all', args.name)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    ref = os.path.join(img_dir, f'stiege_{args.ref:05d}.jpg')
    h, w = cv2.imread(ref).shape[:2]
    _, cx, cy, bw, bh = map(float, open(os.path.join(lbl_dir, f'stiege_{args.ref:05d}.txt')).read().split()[:5])
    vp = dict(bboxes=np.array([[(cx - bw / 2) * w, (cy - bh / 2) * h,
                                (cx + bw / 2) * w, (cy + bh / 2) * h]]), cls=np.array([0]))
    model = YOLOE(os.path.join(os.path.dirname(YOLOE_PF), 'yoloe-11s-seg.pt'))
    imgs = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    n_pos = 0
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        stairs = [list(map(float, ln.split()))[1:] for ln in
                  open(os.path.join(lbl_dir, stem + '.txt')) if ln.strip()]
        line = ''
        if stairs:
            r = model.predict(p, refer_image=ref, visual_prompts=vp,
                              predictor=YOLOEVPSegPredictor, conf=0.1, verbose=False,
                              retina_masks=True)[0]
            if r.masks is not None and len(r.masks):
                ih, iw = r.orig_shape
                scx, scy, sbw, sbh = stairs[0]
                lab = np.array([(scx - sbw / 2) * iw, (scy - sbh / 2) * ih,
                                (scx + sbw / 2) * iw, (scy + sbh / 2) * ih])
                ious = [iou(b, lab) for b in r.boxes.xyxy.cpu().numpy()]
                k = int(np.argmax(ious))
                mask = r.masks.data[k].cpu().numpy() > 0.5
                ys, xs = np.nonzero(mask)
                if ious[k] > 0.3 and len(ys) > 50:
                    top, bot = ys.min(), ys.max()
                    band = ys >= bot - args.frac * (bot - top)
                    x0, x1, y0, y1 = xs[band].min(), xs[band].max(), ys[band].min(), bot
                    line = (f'0 {(x0 + x1) / 2 / iw:.6f} {(y0 + y1) / 2 / ih:.6f} '
                            f'{(x1 - x0) / iw:.6f} {(y1 - y0) / ih:.6f}\n')
                    n_pos += 1
        with open(os.path.join(out_dir, stem + '.txt'), 'w') as f:
            f.write(line)
    print(f'{n_pos}/{len(imgs)} Frames mit Box ({args.name}, unterer Anteil {args.frac})')
    make_review(img_dir, out_dir, os.path.join(args.out, 'review_' + args.name))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def find_post(im, box):
    """Box des untersten senkrechten Geländerpfostens innerhalb der Stiegen-Box oder None.
    1. Steigrichtung aus den langen schrägen Linien (Handlauf/Träger).
    2. Senkrechte Linien gruppieren, Kanten am Box-Rand (Hauswand) ignorieren.
    3. Pfosten am unteren Ende der Stiege wählen (links bei Anstieg nach rechts)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = im.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    bw, bh = x1 - x0, y1 - y0
    if bw < 20 or bh < 20:
        return None
    roi = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(roi, (3, 3), 0), 30, 90)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(10, bh // 10),
                            minLineLength=max(8, bh // 8), maxLineGap=max(3, bh // 40))
    if lines is None:
        return None
    up_right = 0.0
    segs = []
    for xa, ya, xb, yb in lines[:, 0]:
        dx, dy = xb - xa, yb - ya
        L = np.hypot(dx, dy)
        ang = np.degrees(np.arctan2(abs(dy), abs(dx)))
        if 20 < ang < 70 and L > bh / 4:
            up_right += L * (1 if dx * dy < 0 else -1)        # Bild-y nach unten
        if abs(dx) <= 0.15 * abs(dy):
            segs.append((min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)))
    if up_right == 0 or not segs:
        return None
    margin = 0.04 * bw
    segs = [s for s in segs if s[0] > margin and s[1] < bw - margin]
    if not segs:
        return None
    segs.sort()
    tol = max(3, bw // 40)
    groups, cur = [], [segs[0]]
    for s in segs[1:]:
        if s[0] - max(c[1] for c in cur) <= tol:
            cur.append(s)
        else:
            groups.append(cur); cur = [s]
    groups.append(cur)
    # Pfosten muss in die untere Hälfte der Stiege reichen
    groups = [g for g in groups if max(s[3] for s in g) > 0.5 * bh]
    if not groups:
        return None
    pick = min if up_right > 0 else max
    g = pick(groups, key=lambda g: min(s[0] for s in g))
    gx0, gx1 = min(s[0] for s in g), max(s[1] for s in g)
    gy0, gy1 = min(s[2] for s in g), max(s[3] for s in g)
    pad = max(3, (gx1 - gx0) // 2 + 2)
    px0, px1 = x0 + gx0 - pad, x0 + gx1 + pad
    if (gy1 - gy0) < 2.5 * (px1 - px0):    # Pfosten ist schmal und hoch
        return None
    return (px0, y0 + gy0, px1, y0 + gy1)

def relabel_post(args):
    """Nur den untersten Geländerpfosten labeln (Bildverarbeitung innerhalb der Stiegen-Box,
    siehe find_post). Ergebnis in all/<--name>/."""
    img_dir = os.path.join(args.out, 'all', 'images')
    lbl_dir = os.path.join(args.out, 'all', 'labels')
    out_dir = os.path.join(args.out, 'all', args.name)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    n_pos = n_stairs = 0
    for p in sorted(glob.glob(os.path.join(img_dir, '*.jpg'))):
        stem = os.path.splitext(os.path.basename(p))[0]
        rows = [list(map(float, ln.split())) for ln in
                open(os.path.join(lbl_dir, stem + '.txt')) if ln.strip()]
        line = ''
        if rows:
            n_stairs += 1
            im = cv2.imread(p)
            h, w = im.shape[:2]
            _, cx, cy, bw, bh = rows[0]
            b = find_post(im, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                               (cx + bw / 2) * w, (cy + bh / 2) * h))
            if b:
                x0, y0, x1, y1 = b
                line = (f'0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} '
                        f'{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n')
                n_pos += 1
        with open(os.path.join(out_dir, stem + '.txt'), 'w') as f:
            f.write(line)
    print(f'{n_pos}/{n_stairs} Stiegen-Frames mit Pfosten-Box ({args.name})')


def split(args):
    src_img = os.path.join(args.out, 'all', 'images')
    src_lbl = os.path.join(args.out, 'all', args.labels)
    stem = 'stiege_{:05d}'.format
    drop = {stem(d) for d in args.drop}
    clear = {stem(d) for d in args.clear}
    stems = [os.path.splitext(os.path.basename(p))[0]
             for p in sorted(glob.glob(os.path.join(src_img, '*.jpg')))]
    if args.keep is not None:   # Positivliste: nur diese (+ --clear) verwenden
        allowed = {stem(d) for d in args.keep} | clear
        drop |= {s for s in stems if s not in allowed}
    stems = [s for s in stems if s not in drop]
    # Zusammenhängende Blöcke für val, damit fast gleiche Nachbarframes nicht in train+val landen
    block = 10
    blocks = [stems[i:i + block] for i in range(0, len(stems), block)]
    random.Random(0).shuffle(blocks)
    n_val = max(1, round(len(blocks) * args.val))
    parts = {'val': sum(blocks[:n_val], []), 'train': sum(blocks[n_val:], [])}
    dest = args.dest or args.out
    for part, items in parts.items():
        for sub in ('images', 'labels'):
            d = os.path.join(dest, sub, part)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
        for s in items:
            shutil.copy(os.path.join(src_img, s + '.jpg'), os.path.join(dest, 'images', part))
            dst = os.path.join(dest, 'labels', part, s + '.txt')
            if s in clear:      # Negativbeispiel: Bild ohne Stiege, Label leeren
                open(dst, 'w').close()
            else:
                shutil.copy(os.path.join(src_lbl, s + '.txt'), dst)
    with open(os.path.join(dest, 'data.yaml'), 'w') as f:
        f.write(f'path: {os.path.abspath(dest)}\ntrain: images/train\nval: images/val\n'
                'names:\n  0: stair\n')
    print(f"train: {len(parts['train'])}, val: {len(parts['val'])}, "
          f"davon Negativbeispiele: {len(clear)}, entfernt: {len(drop)}")
    print('data.yaml:', os.path.join(dest, 'data.yaml'))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--video', default=os.path.join(WS, 'tools', 'stiege.mp4'))
    e.add_argument('--bag', help='ros2-bag statt Video (Roboterkamera)')
    e.add_argument('--topic', default='/camera/image_raw', help='Bildtopic im Bag')
    e.add_argument('--label-model', default=YOLOE_PF,
                   help='Modell fürs Vorlabeln (default: YOLOE prompt-free)')
    e.add_argument('--crop', type=int, nargs=4, default=[70, 205, 2138, 1350],
                   metavar=('X0', 'Y0', 'X1', 'Y1'), help='3D-Ansicht im Video (Pixel)')
    e.add_argument('--step', type=int, default=3, help='jeden n-ten Frame nehmen')
    e.add_argument('--width', type=int, default=1280, help='Breite der gespeicherten Frames')
    e.add_argument('--min-diff', type=float, default=1.5,
                   help='mittlere Grauwert-Änderung, unter der ein Frame als Duplikat gilt')
    e.add_argument('--conf', type=float, default=0.2, help='Konfidenz fürs Vorlabeln')
    e.add_argument('--out', default=DEFAULT_OUT)
    r = sub.add_parser('relabel')
    r.add_argument('--ref', type=int, required=True,
                   help='Frame-Nummer mit gutem Label, dient als Bild-Prompt')
    r.add_argument('--conf', type=float, default=0.3)
    r.add_argument('--max-boxes', type=int, default=1, help='max. Boxen pro Frame')
    r.add_argument('--out', default=DEFAULT_OUT)
    rp = sub.add_parser('relabel-part')
    rp.add_argument('--ref', type=int, required=True, help='Referenz-Frame')
    rp.add_argument('--frac', type=float, default=0.19,
                    help='unterer Anteil der Stiegenhöhe (2 Stufen ~ 0.19)')
    rp.add_argument('--name', default='labels_unten', help='Ordnername für die Labels')
    rp.add_argument('--out', default=DEFAULT_OUT)
    rpo = sub.add_parser('relabel-post', help='nur den untersten Geländerpfosten labeln')
    rpo.add_argument('--name', default='labels_pfosten')
    rpo.add_argument('--out', default=DEFAULT_OUT)
    s = sub.add_parser('split')
    s.add_argument('--labels', default='labels',
                   help='Label-Ordner unter all/ (z. B. labels_unten)')
    s.add_argument('--drop', type=int, nargs='*', default=[],
                   help='Frame-Nummern (aus dem Review-Raster), die verworfen werden')
    s.add_argument('--keep', type=int, nargs='*', default=None,
                   help='Positivliste: nur diese Frames verwenden (Labels geprüft)')
    s.add_argument('--clear', type=int, nargs='*', default=[],
                   help='Frames ohne Stiege: Label wird geleert (Negativbeispiele)')
    s.add_argument('--dest', help='Zielordner für images/labels/data.yaml (default: --out)')
    s.add_argument('--val', type=float, default=0.2, help='Anteil Validierung')
    s.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()
    {'extract': extract, 'relabel': relabel, 'relabel-part': relabel_part,
     'relabel-post': relabel_post,
     'split': split}[args.cmd](args)


if __name__ == '__main__':
    main()
