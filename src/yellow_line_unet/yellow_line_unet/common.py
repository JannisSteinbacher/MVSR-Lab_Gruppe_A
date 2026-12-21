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
PILLAR_DIR = os.path.join(DATA_DIR, 'pillars')    # Säulen-Labels: gleiche Dateinamen, 255 = Säule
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
# Säulen
# ---------------------------------------------------------------------------
# Die gelb-braunen Säulen (H 17-21, S fast immer 255) verdecken Bodenlinien. Das U-Net
# erkennt sie bewusst nicht als Linie; hinter einer Säule entsteht dann eine Lücke in der
# Linie, durch die die Wegsuche einen Schein-Ausgang findet. Deshalb werden Säulen per
# Farbe erkannt und zählen immer als Linie/Wand (merge_pillars). Früher nur, wenn sie im
# Kamerabild eine Linie berührten; das hing aber vom Blickwinkel ab: Beim Vorbeifahren
# wurde eine Säule plötzlich ignoriert, ihre Fläche galt als freier Boden und der Weg sprang.
# S >= 200: Kartons (H~19, S~85-165) fallen raus.
PILLAR_LOW = (17, 200, 40)
PILLAR_HIGH = (21, 255, 255)
PILLAR_MIN_AREA = 1500   # px im 640x480-Bild; kleinere Flecken sind keine Säule
# Wert der Säulen in /yellow_lines/mask (Linie = 255). Beide zählen als Wand (> 127), aber
# nur Linien liegen auf dem Boden: Säulen darf sich die Spurfolge nicht merken.
PILLAR_VALUE = 200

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


def model_classes(state_dict):
    """Anzahl Ausgangskanäle eines gespeicherten Modells (ältere Modelle: 1 = nur Linie)."""
    return int(state_dict['segmentation_head.0.weight'].shape[0])


def build_model(encoder_weights='imagenet', classes=CLASSES):
    # Import erst hier, damit collect/relabel auch ohne PyTorch-Pakete laufen.
    import segmentation_models_pytorch as smp
    # U-Net mit ResNet18-Encoder:
    #   encoder_weights='imagenet' -> vortrainierte Gewichte (fürs Training)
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


def pillar_mask(bgr, low=PILLAR_LOW, high=PILLAR_HIGH):
    """Automatisches Säulen-Label: Maske 0/255 per Farbschwelle, kleine Flecken entfernt."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(low), np.array(high))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # Flecken füllen
    return remove_small(mask)


def merge_pillars(line_mask, pillar):
    """Alle Säulen (ab PILLAR_MIN_AREA) zählen als Linie, der Roboter kann nicht hindurch.
    pillar: Säulenmaske 0/255 (U-Net oder Label).

    Rückgabe: (Linien + Säulen, verwendete Säulen), jeweils 0/255."""
    if pillar.shape != line_mask.shape:
        pillar = cv2.resize(pillar, (line_mask.shape[1], line_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    pillar = remove_small(pillar)
    return np.maximum(line_mask, pillar), pillar
