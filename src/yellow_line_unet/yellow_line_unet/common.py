"""Model path, model definition, pre-processing and pillar handling for detect."""
# Enthält nur Definitionen (Pfade, Konstanten, Funktionen) und läuft nicht selbst.

import os  # Pfade zusammenbauen, Umgebungsvariablen lesen

import cv2  # OpenCV: Farbraum-Umrechnung, Schwellwerte, Morphologie, Resize
import numpy as np  # Arrays für Bilder und Zahlenwerte

# ---------------------------------------------------------------------------
# Pfade
# ---------------------------------------------------------------------------
# Source folder of this package; detect prefers the model there and falls back to the
# installed copy. Set YELLOW_LINE_UNET_DIR if your checkout lives somewhere else.
PKG_DIR = os.environ.get('YELLOW_LINE_UNET_DIR',
                         os.path.expanduser('~/Documents/Auto/ros2_ws/src/yellow_line_unet'))
MODEL_PATH = os.path.join(PKG_DIR, 'models', 'yellow_lines_unet.pt')  # Gewichte des trainierten Netzes

# ---------------------------------------------------------------------------
# Netzgröße
# ---------------------------------------------------------------------------
# Network input size (width, height); must be divisible by 32.
# Das U-Net halbiert die Auflösung 5x (2^5 = 32); sonst passen die Skip-Connections
# beim Hochskalieren nicht mehr zusammen.
NET_W, NET_H = 320, 256
# Ausgangskanäle des U-Net: 0 = Linie, 1 = Säule.
CLASSES = 2

# ---------------------------------------------------------------------------
# Säulen
# ---------------------------------------------------------------------------
# Die gelb-braunen Säulen verdecken Bodenlinien. Das U-Net gibt sie als eigene Klasse
# aus, nicht als Linie; hinter einer Säule entsteht dann eine Lücke in der Linie, durch
# die die Wegsuche einen Schein-Ausgang findet. Deshalb zählen Säulen immer als
# Linie/Wand (merge_pillars). Früher nur, wenn sie im
# Kamerabild eine Linie berührten; das hing aber vom Blickwinkel ab: Beim Vorbeifahren
# wurde eine Säule plötzlich ignoriert, ihre Fläche galt als freier Boden und der Weg sprang.
PILLAR_MIN_AREA = 1500   # px im 640x480-Bild; kleinere Flecken sind keine Säule

# ---------------------------------------------------------------------------
# Normalisierung
# ---------------------------------------------------------------------------
# Mittelwert / Standardabweichung pro RGB-Kanal aus ImageNet. Der ResNet18-Encoder
# wurde mit genau so normalisierten Bildern vortrainiert, daher müssen wir
# unsere Bilder genauso normalisieren.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_classes(state_dict):
    """Anzahl Ausgangskanäle eines gespeicherten Modells (ältere Modelle: 1 = nur Linie)."""
    return int(state_dict['segmentation_head.0.weight'].shape[0])


def build_model(encoder_weights='imagenet', classes=CLASSES):
    import segmentation_models_pytorch as smp
    # U-Net mit ResNet18-Encoder:
    #   encoder_weights='imagenet' -> vortrainierte Gewichte (so wurde trainiert)
    #   encoder_weights=None       -> leeres Netz (für detect; Gewichte werden danach geladen)
    #   in_channels=3 -> RGB-Eingang, classes=2 -> zwei Logits pro Pixel (Linie, Säule)
    return smp.Unet('resnet18', encoder_weights=encoder_weights, in_channels=3, classes=classes)


def to_tensor(bgr):
    """BGR uint8 image -> normalized float CHW array at network size."""
    # 1) auf Netzgröße skalieren  2) BGR (OpenCV) -> RGB (wie bei ImageNet)
    rgb = cv2.cvtColor(cv2.resize(bgr, (NET_W, NET_H)), cv2.COLOR_BGR2RGB)
    # 3) 0..255 -> 0..1  4) mit ImageNet-Mittelwert/Std normalisieren
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    # 5) HWC (Höhe, Breite, Kanal) -> CHW, das Format, das PyTorch erwartet
    return x.transpose(2, 0, 1)


def remove_small(mask, min_area=PILLAR_MIN_AREA):
    """Zusammenhängende Flecken unter min_area Pixeln entfernen (Maske 0/255)."""
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area)
    return np.isin(lab, keep[keep > 0]).astype(np.uint8) * 255   # 0 = Hintergrund


def merge_pillars(line_mask, pillar):
    """Alle Säulen (ab PILLAR_MIN_AREA) zählen als Linie, der Roboter kann nicht hindurch.
    pillar: Säulenmaske 0/255 (U-Net oder Label).

    Rückgabe: (Linien + Säulen, verwendete Säulen), jeweils 0/255."""
    if pillar.shape != line_mask.shape:
        pillar = cv2.resize(pillar, (line_mask.shape[1], line_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    pillar = remove_small(pillar)
    return np.maximum(line_mask, pillar), pillar
