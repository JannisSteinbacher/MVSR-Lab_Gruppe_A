#!/usr/bin/env python3
"""Offline-Test der Wegsuche (skelett.find_way, wie in spur_folgen.py) an Bildern.

Kein ROS nötig. Für jedes Bild wird eine Maske besorgt, der Weg gesucht und das Ergebnis
angezeigt: links Kamerabild mit Maske + zurückprojiziertem Weg, rechts die Draufsicht
(Skelett grau, Weg orange mit Kreisen, Kreuzung rot, Ausgänge bunt).

Beispiele:
  python3 test_trajektorie.py                                  # alle Bilder aus data/test/images, Masken aus data/test/masks
  python3 test_trajektorie.py data/images/1794420028122.png    # ein Bild
  python3 test_trajektorie.py data/images --source hsv         # Maske per HSV-Schwelle
  python3 test_trajektorie.py data/images --source unet        # Maske vom trainierten U-Net
  python3 test_trajektorie.py data/images --out /tmp/ergebnis  # ohne Fenster, Bilder speichern

Tasten im Fenster: Leertaste/n/→ = weiter, b/← = zurück, s = speichern, q/Esc = beenden
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'yellow_line_unet'))
from spur_folgen import Draufsicht  # noqa: E402
from skelett import draw_way, find_way  # noqa: E402
from common import hsv_yellow_mask, merge_pillars, pillar_mask  # noqa: E402


def list_images(path):
    if os.path.isdir(path):
        files = []
        for ext in ('png', 'jpg', 'jpeg', 'bmp'):
            files += glob.glob(os.path.join(path, f'*.{ext}'))
        return sorted(files)
    return [path]


class MaskSource:
    """Liefert zu einem Kamerabild (Linienmaske, Säulenmaske), jeweils 0/255."""

    def __init__(self, kind, mask_dir, model_path, threshold):
        self.kind, self.mask_dir, self.threshold = kind, mask_dir, threshold
        if kind == 'unet':
            import torch
            from common import build_model, model_classes, to_tensor
            self.torch, self.to_tensor = torch, to_tensor
            self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            state = torch.load(model_path, map_location=self.dev)
            self.model = build_model(encoder_weights=None, classes=model_classes(state))
            self.model.load_state_dict(state)
            self.model.to(self.dev).eval()

    def __call__(self, img_path, bgr):
        if self.kind == 'mask':
            # Ist die Eingabe selbst schon eine Maske (z. B. data/masks/x.png)?
            if bgr.ndim == 3 and np.array_equal(bgr[..., 0], bgr[..., 2]) and \
                    set(np.unique(bgr[..., 0])) <= {0, 255}:
                return bgr[..., 0].copy(), np.zeros(bgr.shape[:2], np.uint8)
            name = os.path.basename(img_path)
            m = cv2.imread(os.path.join(self.mask_dir, name), 0)
            if m is None:
                raise FileNotFoundError(f'keine Maske zu {img_path} in {self.mask_dir} '
                                        f'(--source hsv oder unet verwenden)')
            # Säulen-Label aus dem Nachbarordner "pillars", sonst per Farbschwelle.
            p = cv2.imread(os.path.join(os.path.dirname(self.mask_dir), 'pillars', name), 0)
            return m, (p if p is not None else pillar_mask(bgr))
        if self.kind == 'hsv':
            return hsv_yellow_mask(bgr), pillar_mask(bgr)
        with self.torch.no_grad():
            x = self.torch.from_numpy(self.to_tensor(bgr))[None].to(self.dev)
            prob = self.torch.sigmoid(self.model(x))[0].cpu().numpy()   # (C, H, W)
        size = (bgr.shape[1], bgr.shape[0])
        out = [(cv2.resize(c, size) > self.threshold).astype(np.uint8) * 255 for c in prob]
        return out[0], (out[1] if len(out) > 1 else np.zeros_like(out[0]))


def overlay_mask(bgr, mask):
    out = bgr.copy()
    m = mask > 127
    out[m] = (0.4 * out[m] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    return out


def draw_in_camera(img, view, way):
    """Weg und Ausgänge aus der Draufsicht ins Kamerabild zurückprojizieren."""
    Minv = np.linalg.inv(view.M)

    def line(pts, color, th):
        if len(pts) > 1:
            p = np.float32(pts[:, ::-1]).reshape(-1, 1, 2)          # (col, row)
            cv2.polylines(img, [cv2.perspectiveTransform(p, Minv).astype(np.int32)], False,
                          color, th, cv2.LINE_AA)
    line(way['path'], (0, 140, 255), 3)
    for ex in way['exits']:
        line(ex, (255, 0, 255), 2)
    return img


def describe(way, view, cam_x):
    if len(way['path']) < 2:
        return 'kein Weg'
    end = view.px_to_base(way['path'][-1], cam_x)[0]
    s = f'Weg {len(way["path"])} Punkte, Ende bei x={end[0]:.2f} y={end[1]:+.2f} m'
    if way['node'] is not None:
        c = view.px_to_base(way['node'], cam_x)[0]
        s += f', Kreuzung bei x={c[0]:.2f} y={c[1]:+.2f} m mit {len(way["exits"])} Ausgängen'
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', nargs='?', default=os.path.join(HERE, 'data', 'test', 'images'),
                    help='Bild oder Ordner (Standard: data/test/images)')
    ap.add_argument('--source', choices=('mask', 'hsv', 'unet'), default='mask',
                    help='Woher die Maske kommt (Standard: gelabelte Maske aus --mask-dir)')
    ap.add_argument('--mask-dir', help='Ordner mit den Masken (Standard: "masks" neben dem '
                    'Bildordner, also data/images -> data/masks, data/test/images -> data/test/masks)')
    ap.add_argument('--model', default=os.path.join(HERE, 'models', 'yellow_lines_unet.pt'))
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--out', help='Ordner: Ergebnisbilder speichern statt Fenster anzeigen')
    ap.add_argument('--keine-pfeiler', action='store_true',
                    help='Säulen nicht als Linie zählen (detect macht es standardmäßig)')
    # Gleiche Standardwerte wie die ROS-Parameter in spur_folgen.py
    ap.add_argument('--cam-height', type=float, default=0.21)
    ap.add_argument('--cam-pitch', type=float, default=0.0)
    ap.add_argument('--hfov', type=float, default=1.0472)
    ap.add_argument('--cam-x', type=float, default=0.08)
    ap.add_argument('--x-min', type=float, default=0.5)
    ap.add_argument('--x-max', type=float, default=3.0)
    ap.add_argument('--y-range', type=float, default=1.5)
    ap.add_argument('--px-per-m', type=int, default=100)
    ap.add_argument('--min-radius', type=float, default=0.39)
    args = ap.parse_args()

    if args.mask_dir is None:
        img_dir = args.input if os.path.isdir(args.input) else os.path.dirname(args.input)
        args.mask_dir = os.path.join(os.path.dirname(os.path.abspath(img_dir)), 'masks')
    files = list_images(args.input)
    if not files:
        sys.exit(f'keine Bilder in {args.input}')
    source = MaskSource(args.source, args.mask_dir, args.model, args.threshold)
    if args.out:
        os.makedirs(args.out, exist_ok=True)

    view = None
    i, found = 0, 0
    while 0 <= i < len(files):
        path = files[i]
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f'{path}: nicht lesbar')
            i += 1
            continue
        mask, pillars = source(path, bgr)
        if not args.keine_pfeiler:
            mask = merge_pillars(mask, pillars)[0]   # wie detect: Säule an Linie = Linie
        h, w = mask.shape[:2]
        if view is None or view.img_size != (w, h):
            view = Draufsicht(w, h, args.cam_height, args.cam_pitch, args.hfov, args.x_min,
                              args.x_max, args.y_range, args.px_per_m)
            view.img_size = (w, h)
        way = find_way(view, view.warp(mask, nearest=True) > 127, args.min_radius)
        found += way['node'] is not None

        info = describe(way, view, args.cam_x)
        print(f'[{i + 1}/{len(files)}] {os.path.basename(path)}: {info}')

        # Bild zusammensetzen: Kamera | Draufsicht (auf gleiche Höhe skaliert)
        cam = draw_in_camera(overlay_mask(bgr, mask), view, way)
        bird = view.warp(overlay_mask(bgr, mask))
        bird[~view.valid] //= 3
        draw_way(bird, way, s=view.s)
        scale = h / bird.shape[0]
        bird = cv2.resize(bird, (int(bird.shape[1] * scale), h), interpolation=cv2.INTER_NEAREST)
        frame = np.hstack([cam, bird])
        cv2.putText(frame, f'{i + 1}/{len(files)} {os.path.basename(path)}', (5, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        if args.out:
            cv2.imwrite(os.path.join(args.out, os.path.basename(path)), frame)
            i += 1
            continue

        cv2.imshow('Trajektorie', frame)
        key = cv2.waitKeyEx(0)
        if key in (ord('q'), 27) or cv2.getWindowProperty('Trajektorie', cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord('b'), 65361, 2424832):        # b / Pfeil links
            i = max(0, i - 1)
        elif key == ord('s'):
            name = os.path.splitext(os.path.basename(path))[0] + '_trajektorie.png'
            cv2.imwrite(name, frame)
            print(f'    gespeichert: {os.path.abspath(name)}')
        else:
            i += 1

    cv2.destroyAllWindows()
    print(f'Kreuzung erkannt in {found} Bildern')


if __name__ == '__main__':
    main()
