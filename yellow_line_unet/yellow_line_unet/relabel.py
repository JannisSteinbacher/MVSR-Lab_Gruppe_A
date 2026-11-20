"""Regenerate all masks in data/masks from data/images with the current HSV range.

ros2 run yellow_line_unet relabel
"""
# Benutzen, nachdem HSV_LOW/HSV_HIGH in common.py geändert wurden:
# Alle vorhandenen Bilder bekommen neue Masken, ohne die Daten neu aufnehmen zu müssen.
# Braucht weder ROS noch die Simulation.

import os  # Ordner auflisten, Pfade bauen

import cv2  # Bilder lesen und schreiben

from yellow_line_unet.common import IMAGE_DIR, MASK_DIR, hsv_yellow_mask


def main():
    # Maskenordner anlegen, falls er fehlt.
    os.makedirs(MASK_DIR, exist_ok=True)
    # Alle PNG-Bilder im Bildordner, sortiert (nur für eine stabile Reihenfolge).
    names = sorted(n for n in os.listdir(IMAGE_DIR) if n.endswith('.png'))
    for n in names:
        # Bild laden -> neue Maske mit dem aktuellen HSV-Bereich berechnen ->
        # unter gleichem Namen in masks/ speichern (überschreibt die alte Maske).
        cv2.imwrite(os.path.join(MASK_DIR, n),
                    hsv_yellow_mask(cv2.imread(os.path.join(IMAGE_DIR, n))))
    print(f'Relabeled {len(names)} masks in {MASK_DIR}')


if __name__ == '__main__':
    main()
