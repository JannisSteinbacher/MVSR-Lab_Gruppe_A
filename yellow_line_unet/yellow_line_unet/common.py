"""Shared paths, model definition and pre-processing."""
# Dieses Modul wird von collect, relabel, train und detect importiert.
# Es enthält nur Definitionen (Pfade, Konstanten, Funktionen) und läuft nicht selbst.

import os  # Pfade zusammenbauen, Umgebungsvariablen lesen

import cv2  # OpenCV: Farbraum-Umrechnung, Schwellwerte, Morphologie, Resize
import numpy as np  # Arrays für Bilder und Zahlenwerte

# ---------------------------------------------------------------------------
# Pfade
# ---------------------------------------------------------------------------
# Source folder of this package: collect/train read and write data/ and models/ here.
# Set YELLOW_LINE_UNET_DIR if your checkout lives somewhere else.
# Bewusst der *Quellordner* (src/...), nicht der install-Ordner: so überleben
# gesammelte Daten und trainierte Modelle ein "colcon build".
PKG_DIR = os.environ.get('YELLOW_LINE_UNET_DIR',
                         os.path.expanduser('~/Documents/Auto/ros2_ws/src/yellow_line_unet'))
DATA_DIR = os.path.join(PKG_DIR, 'data')          # Wurzel der Trainingsdaten
IMAGE_DIR = os.path.join(DATA_DIR, 'images')      # Kamerabilder (BGR-PNG)
MASK_DIR = os.path.join(DATA_DIR, 'masks')        # Labels: gleiche Dateinamen, 0 = Hintergrund, 255 = Linie
MODEL_PATH = os.path.join(PKG_DIR, 'models', 'yellow_lines_unet.pt')  # Gewichte des trainierten Netzes

# ---------------------------------------------------------------------------
# Netzgröße
# ---------------------------------------------------------------------------
# Network input size (width, height); must be divisible by 32.
# Das U-Net halbiert die Auflösung 5x (2^5 = 32); sonst passen die Skip-Connections
# beim Hochskalieren nicht mehr zusammen.
NET_W, NET_H = 320, 256

# ---------------------------------------------------------------------------
# HSV-Farbbereich für die automatischen Labels
# ---------------------------------------------------------------------------
# HSV range of the yellow floor lines (OpenCV: H 0-179, S/V 0-255), measured in the
# warehouse sim: lit lines H=25/V~215, shadowed lines H=24/V~100-130, both S=255.
# Other yellowish objects are excluded by hue/saturation: pillars H 17-21,
# machine base H 22-23, cardboard boxes H~19/S~150.
# H (Farbton) 24-27: sehr enges Gelb -> Säulen/Maschinen/Kartons fallen raus
# S (Sättigung) >= 180: nur kräftige Farben -> Kartons (S~150) fallen raus
# V (Helligkeit) >= 60: auch Linien im Schatten werden noch erkannt
HSV_LOW = (24, 180, 60)
HSV_HIGH = (27, 255, 255)

# ---------------------------------------------------------------------------
# Normalisierung
# ---------------------------------------------------------------------------
# Mittelwert / Standardabweichung pro RGB-Kanal aus ImageNet. Der ResNet18-Encoder
# wurde mit genau so normalisierten Bildern vortrainiert, daher müssen wir
# unsere Bilder genauso normalisieren.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def hsv_yellow_mask(bgr, low=HSV_LOW, high=HSV_HIGH):
    """Automatic label: binary mask (0/255) of yellow pixels, lightly cleaned."""
    # BGR -> HSV: Im HSV-Raum ist "Farbe" (H) von "Helligkeit" (V) getrennt,
    # dadurch lässt sich Gelb unabhängig von Licht/Schatten auswählen.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Jeder Pixel, dessen H, S und V alle im Bereich [low, high] liegen -> 255, sonst 0.
    mask = cv2.inRange(hsv, np.array(low), np.array(high))
    # 3x3-Strukturelement für die Morphologie.
    kernel = np.ones((3, 3), np.uint8)
    # Opening (erst Erosion, dann Dilatation): entfernt einzelne Störpixel/kleine Punkte.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Closing (erst Dilatation, dann Erosion): schließt kleine Löcher/Lücken in den Linien.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask  # uint8, gleiche Größe wie das Eingangsbild


def build_model(encoder_weights='imagenet'):
    # Import erst hier, damit collect/relabel auch ohne PyTorch-Pakete laufen.
    import segmentation_models_pytorch as smp
    # U-Net mit ResNet18-Encoder:
    #   encoder_weights='imagenet' -> vortrainierte Gewichte (fürs Training)
    #   encoder_weights=None       -> leeres Netz (für detect; Gewichte werden danach geladen)
    #   in_channels=3 -> RGB-Eingang, classes=1 -> ein Logit pro Pixel ("Linie ja/nein")
    return smp.Unet('resnet18', encoder_weights=encoder_weights, in_channels=3, classes=1)


def to_tensor(bgr):
    """BGR uint8 image -> normalized float CHW array at network size."""
    # 1) auf Netzgröße skalieren  2) BGR (OpenCV) -> RGB (wie bei ImageNet)
    rgb = cv2.cvtColor(cv2.resize(bgr, (NET_W, NET_H)), cv2.COLOR_BGR2RGB)
    # 3) 0..255 -> 0..1  4) mit ImageNet-Mittelwert/Std normalisieren
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    # 5) HWC (Höhe, Breite, Kanal) -> CHW, das Format, das PyTorch erwartet
    return x.transpose(2, 0, 1)
