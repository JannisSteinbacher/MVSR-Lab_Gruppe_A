#!/usr/bin/env python3
"""Offline-Test der Trajektoriensuche (LaneFinder.find aus spur_folgen.py) an Bildern.

Kein ROS nötig. Für jedes Bild wird eine Maske besorgt, LaneFinder.find() aufgerufen
und das Ergebnis angezeigt: links Kamerabild mit Maske + zurückprojizierter Mittellinie,
rechts die Vogelperspektive (draw_debug wie in der Node).

Beispiele:
  python3 test_trajektorie.py                                  # alle Bilder aus data/images, Masken aus data/masks
  python3 test_trajektorie.py data/images/1794420028122.png    # ein Bild
  python3 test_trajektorie.py data/test/images --track         # Aufnahme von: collect -p test:=true
  python3 test_trajektorie.py data/images --source hsv         # Maske per HSV-Schwelle
  python3 test_trajektorie.py data/images --source unet        # Maske vom trainierten U-Net
  python3 test_trajektorie.py data/images --track              # Tracking zwischen Bildern (wie live)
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
from spur_folgen import LaneFinder, corner_kind, draw_debug, pure_pursuit  # noqa: E402
from common import hsv_yellow_mask  # noqa: E402
from kreise import circle_tree, draw_circles  # noqa: E402


def list_images(path):
    if os.path.isdir(path):
        files = []
        for ext in ('png', 'jpg', 'jpeg', 'bmp'):
            files += glob.glob(os.path.join(path, f'*.{ext}'))
        return sorted(files)
    return [path]


class MaskSource:
    """Liefert zu einem Kamerabild die Binärmaske (0/255)."""

    def __init__(self, kind, mask_dir, model_path, threshold):
        self.kind, self.mask_dir, self.threshold = kind, mask_dir, threshold
        if kind == 'unet':
            import torch
            from common import build_model, to_tensor
            self.torch, self.to_tensor = torch, to_tensor
            self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model = build_model(encoder_weights=None)
            self.model.load_state_dict(torch.load(model_path, map_location=self.dev))
            self.model.to(self.dev).eval()

    def __call__(self, img_path, bgr):
        if self.kind == 'mask':
            # Ist die Eingabe selbst schon eine Maske (z. B. data/masks/x.png)?
            if bgr.ndim == 3 and np.array_equal(bgr[..., 0], bgr[..., 2]) and \
                    set(np.unique(bgr[..., 0])) <= {0, 255}:
                return bgr[..., 0].copy()
            m = cv2.imread(os.path.join(self.mask_dir, os.path.basename(img_path)), 0)
            if m is None:
                raise FileNotFoundError(f'keine Maske zu {img_path} in {self.mask_dir} '
                                        f'(--source hsv oder unet verwenden)')
            return m
        if self.kind == 'hsv':
            return hsv_yellow_mask(bgr)
        with self.torch.no_grad():
            x = self.torch.from_numpy(self.to_tensor(bgr))[None].to(self.dev)
            prob = self.torch.sigmoid(self.model(x))[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (bgr.shape[1], bgr.shape[0]))
        return (prob > self.threshold).astype(np.uint8) * 255


def overlay_mask(bgr, mask):
    out = bgr.copy()
    m = mask > 127
    out[m] = (0.4 * out[m] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    return out


def draw_in_camera(img, lf, res, lookahead):
    """Mittellinie und Kanten aus der Draufsicht ins Kamerabild zurückprojizieren."""
    if res is None:
        return img
    Minv = np.linalg.inv(lf.M)

    def poly_line(poly, lo, hi, color, th):
        xs = np.linspace(lo, hi, 50)
        pts = np.float32([[lf.y_to_col(np.polyval(poly, x)), (lf.x_max - x) * lf.s]
                          for x in xs]).reshape(-1, 1, 2)
        pts = cv2.perspectiveTransform(pts, Minv).astype(np.int32)
        cv2.polylines(img, [pts], False, color, th, cv2.LINE_AA)

    lo, hi = res['x_range']
    for side, color in ((res['left'], (255, 0, 0)), (res['right'], (0, 0, 255))):
        if side:
            poly_line(side['poly'], lo, hi, color, 2)
    poly_line(res['poly'], lo, hi, (0, 255, 0), 3)
    la = float(np.clip(lookahead, lo, hi))
    p = np.float32([[[lf.y_to_col(np.polyval(res['poly'], la)), (lf.x_max - la) * lf.s]]])
    u, v = cv2.perspectiveTransform(p, Minv)[0, 0]
    cv2.circle(img, (int(u), int(v)), 8, (0, 255, 255), 2)
    return img


def describe(res, lookahead, cam_x):
    if res is None:
        return 'keine Spur gefunden'
    a, b = res['poly']
    k, y = pure_pursuit(res['poly'], lookahead, cam_x, res['x_range'])
    s = (f'Mitte: Y = {a:+.3f}*X {b:+.3f}  (Winkel {np.degrees(np.arctan(a)):+.1f}°, '
         f'Versatz {b:+.2f} m)  X {res["x_range"][0]:.2f}..{res["x_range"][1]:.2f} m  '
         f'L={"ja" if res["left"] else "-"} R={"ja" if res["right"] else "-"}  '
         f'k={k:+.3f} y_la={y:+.2f}')
    c = res['corner']
    if c:
        s += (f'\n    Ecke bei {c["x"]:.2f} m: linke Kante biegt ab nach {c["left_turn"]}, '
              f'rechte Kante nach {c["right_turn"]} -> {corner_kind(c)}')
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', nargs='?', default=os.path.join(HERE, 'data', 'images'),
                    help='Bild oder Ordner (Standard: data/images)')
    ap.add_argument('--source', choices=('mask', 'hsv', 'unet'), default='mask',
                    help='Woher die Maske kommt (Standard: gelabelte Maske aus --mask-dir)')
    ap.add_argument('--mask-dir', help='Ordner mit den Masken (Standard: "masks" neben dem '
                    'Bildordner, also data/images -> data/masks, data/test/images -> data/test/masks)')
    ap.add_argument('--model', default=os.path.join(HERE, 'models', 'yellow_lines_unet.pt'))
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--track', action='store_true',
                    help='LaneFinder zwischen Bildern behalten (center_poly/Spurbreite wie live)')
    ap.add_argument('--kreise', action='store_true',
                    help='Prototyp: Weg aus einbeschriebenen Kreisen zusätzlich einzeichnen')
    ap.add_argument('--out', help='Ordner: Ergebnisbilder speichern statt Fenster anzeigen')
    # Gleiche Standardwerte wie die ROS-Parameter in spur_folgen.py
    ap.add_argument('--cam-height', type=float, default=0.21)
    ap.add_argument('--cam-pitch', type=float, default=0.0)
    ap.add_argument('--hfov', type=float, default=1.0472)
    ap.add_argument('--cam-x', type=float, default=0.08)
    ap.add_argument('--x-min', type=float, default=0.5)
    ap.add_argument('--x-max', type=float, default=3.0)
    ap.add_argument('--y-range', type=float, default=1.5)
    ap.add_argument('--px-per-m', type=int, default=100)
    ap.add_argument('--lane-width', type=float, default=1.2)
    ap.add_argument('--min-width', type=float, default=0.7)
    ap.add_argument('--max-width', type=float, default=2.0)
    ap.add_argument('--lookahead', type=float, default=1.2)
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

    lf = None
    i, found = 0, 0
    while 0 <= i < len(files):
        path = files[i]
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f'{path}: nicht lesbar')
            i += 1
            continue
        mask = source(path, bgr)
        h, w = mask.shape[:2]

        if lf is None or not args.track or lf._img_size != (w, h):
            lf = LaneFinder(w, h, args.cam_height, args.cam_pitch, args.hfov, args.x_min,
                            args.x_max, args.y_range, args.px_per_m, args.lane_width,
                            args.min_width, args.max_width)
            lf._img_size = (w, h)
        res = lf.find(mask)
        found += res is not None

        info = describe(res, args.lookahead, args.cam_x)
        print(f'[{i + 1}/{len(files)}] {os.path.basename(path)}: {info}')

        # Bild zusammensetzen: Kamera | Vogelperspektive (auf gleiche Höhe skaliert)
        cam = draw_in_camera(overlay_mask(bgr, mask), lf, res, args.lookahead)
        bird = draw_debug(lf, res, lf.warp(overlay_mask(bgr, mask)), args.lookahead,
                          info.split('\n')[0][:45] if res else 'keine Spur')
        if args.kreise:
            tree = circle_tree(lf, lf.warp(mask, nearest=True) > 127, res, robot_x=-args.cam_x)
            draw_circles(bird, tree)
            if tree:
                parts = []
                for k, br in enumerate(tree):
                    von = '' if br['parent'] is None else f' (von Ast {br["parent"]})'
                    parts.append(f'Ast {k}{von}: {br["dir"]}, {len(br["path"])} Kreise')
                print('    Kreise: ' + ', '.join(parts))
            else:
                print('    Kreise: kein Weg')
        scale = h / bird.shape[0]
        bird = cv2.resize(bird, (int(bird.shape[1] * scale), h), interpolation=cv2.INTER_NEAREST)
        view = np.hstack([cam, bird])
        cv2.putText(view, f'{i + 1}/{len(files)} {os.path.basename(path)}', (5, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        if args.out:
            cv2.imwrite(os.path.join(args.out, os.path.basename(path)), view)
            i += 1
            continue

        cv2.imshow('Trajektorie', view)
        key = cv2.waitKeyEx(0)
        if key in (ord('q'), 27) or cv2.getWindowProperty('Trajektorie', cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord('b'), 65361, 2424832):        # b / Pfeil links
            i = max(0, i - 1)
        elif key == ord('s'):
            name = os.path.splitext(os.path.basename(path))[0] + '_trajektorie.png'
            cv2.imwrite(name, view)
            print(f'    gespeichert: {os.path.abspath(name)}')
        else:
            i += 1

    cv2.destroyAllWindows()
    print(f'Spur gefunden in {found} Auswertungen')


if __name__ == '__main__':
    main()
