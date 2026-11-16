"""Regenerate all masks in data/masks from data/images with the current HSV range.

ros2 run yellow_line_unet relabel
"""
import os

import cv2

from yellow_line_unet.common import IMAGE_DIR, MASK_DIR, hsv_yellow_mask


def main():
    os.makedirs(MASK_DIR, exist_ok=True)
    names = sorted(n for n in os.listdir(IMAGE_DIR) if n.endswith('.png'))
    for n in names:
        cv2.imwrite(os.path.join(MASK_DIR, n),
                    hsv_yellow_mask(cv2.imread(os.path.join(IMAGE_DIR, n))))
    print(f'Relabeled {len(names)} masks in {MASK_DIR}')


if __name__ == '__main__':
    main()
