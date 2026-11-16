"""Shared paths, model definition and pre-processing."""
import os

import cv2
import numpy as np

# Source folder of this package: collect/train read and write data/ and models/ here.
# Set YELLOW_LINE_UNET_DIR if your checkout lives somewhere else.
PKG_DIR = os.environ.get('YELLOW_LINE_UNET_DIR',
                         os.path.expanduser('~/Documents/Auto/ros2_ws/src/yellow_line_unet'))
DATA_DIR = os.path.join(PKG_DIR, 'data')
IMAGE_DIR = os.path.join(DATA_DIR, 'images')
MASK_DIR = os.path.join(DATA_DIR, 'masks')
MODEL_PATH = os.path.join(PKG_DIR, 'models', 'yellow_lines_unet.pt')

# Network input size (width, height); must be divisible by 32.
NET_W, NET_H = 320, 256

# HSV range of the yellow floor lines (OpenCV: H 0-179, S/V 0-255), measured in the
# warehouse sim: lit lines H=25/V~215, shadowed lines H=24/V~100-130, both S=255.
# Other yellowish objects are excluded by hue/saturation: pillars H 17-21,
# machine base H 22-23, cardboard boxes H~19/S~150.
HSV_LOW = (24, 180, 60)
HSV_HIGH = (27, 255, 255)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def hsv_yellow_mask(bgr, low=HSV_LOW, high=HSV_HIGH):
    """Automatic label: binary mask (0/255) of yellow pixels, lightly cleaned."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(low), np.array(high))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def build_model(encoder_weights='imagenet'):
    import segmentation_models_pytorch as smp
    return smp.Unet('resnet18', encoder_weights=encoder_weights, in_channels=3, classes=1)


def to_tensor(bgr):
    """BGR uint8 image -> normalized float CHW array at network size."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (NET_W, NET_H)), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)
