"""Regenerate the automatic labels from the images with the current HSV ranges.

ros2 run yellow_line_unet relabel                          # data/masks + data/pillars neu
ros2 run yellow_line_unet relabel --nur-saeulen            # nur Säulen-Labels (data/pillars)
ros2 run yellow_line_unet relabel --nur-saeulen --with-test  # zusätzlich data/test
"""
# Benutzen, nachdem HSV_LOW/HSV_HIGH bzw. PILLAR_LOW/PILLAR_HIGH in common.py geändert wurden:
# Alle vorhandenen Bilder bekommen neue Labels, ohne die Daten neu aufnehmen zu müssen.
# Braucht weder ROS noch die Simulation.

import argparse  # Kommandozeilenargumente
import os        # Ordner auflisten, Pfade bauen

import cv2  # Bilder lesen und schreiben

from yellow_line_unet.common import DATA_DIR, hsv_yellow_mask, pillar_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nur-saeulen', action='store_true',
                    help='Linienmasken nicht anfassen, nur Säulen-Labels erzeugen')
    ap.add_argument('--with-test', action='store_true', help='auch data/test bearbeiten')
    args, _ = ap.parse_known_args()
    roots = [DATA_DIR] + ([os.path.join(DATA_DIR, 'test')] if args.with_test else [])
    for root in roots:
        img_dir = os.path.join(root, 'images')
        if not os.path.isdir(img_dir):
            continue
        mask_dir, pil_dir = os.path.join(root, 'masks'), os.path.join(root, 'pillars')
        os.makedirs(mask_dir, exist_ok=True)
        os.makedirs(pil_dir, exist_ok=True)
        # Alle PNG-Bilder im Bildordner, sortiert (nur für eine stabile Reihenfolge).
        names = sorted(n for n in os.listdir(img_dir) if n.endswith('.png'))
        for n in names:
            # Bild laden -> Labels mit den aktuellen HSV-Bereichen berechnen ->
            # unter gleichem Namen speichern (überschreibt die alten Labels).
            bgr = cv2.imread(os.path.join(img_dir, n))
            if not args.nur_saeulen:
                cv2.imwrite(os.path.join(mask_dir, n), hsv_yellow_mask(bgr))
            cv2.imwrite(os.path.join(pil_dir, n), pillar_mask(bgr))
        what = 'Säulen-Labels' if args.nur_saeulen else 'Linien- und Säulen-Labels'
        print(f'{what} für {len(names)} Bilder in {root} neu erzeugt')


if __name__ == '__main__':
    main()
