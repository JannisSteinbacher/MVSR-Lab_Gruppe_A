"""Train the U-Net on data/images + data/masks and save models/yellow_lines_unet.pt.

ros2 run yellow_line_unet train --epochs 30
ros2 run yellow_line_unet train --with-test   # zusätzlich data/test/images + data/test/masks
"""
# Ablauf: Bild/Masken-Paare laden -> in Training/Validierung aufteilen ->
# U-Net mehrere Epochen trainieren -> bestes Modell (niedrigster Val-Loss) speichern.

import argparse  # Kommandozeilenargumente (--epochs, --batch, ...)
import os        # Dateien auflisten, Pfade bauen
import random    # Daten reproduzierbar mischen

import albumentations as A  # Bild-Augmentation (transformiert Bild und Maske gemeinsam)
import cv2                  # Bilder laden, skalieren
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset  # Daten in Batches laden

from yellow_line_unet.common import (DATA_DIR, IMAGE_DIR, MASK_DIR, MODEL_PATH, NET_H, NET_W,
                                     build_model, to_tensor)


class LineDataset(Dataset):
    """Liefert (Bild-Tensor, Masken-Tensor)-Paare für PyTorch."""

    def __init__(self, names, augment):
        self.names = names  # Liste von (Bildpfad, Maskenpfad)-Paaren
        # Zufällige Veränderungen nur beim Training (augment=True), nicht bei der Validierung.
        # Jede Transformation wird mit Wahrscheinlichkeit p angewendet.
        self.aug = A.Compose([
            A.HorizontalFlip(p=0.5),          # links/rechts spiegeln
            A.RandomBrightnessContrast(p=0.5),  # andere Lichtverhältnisse simulieren
            # Farbe leicht verschieben; Hue nur ±5, damit Gelb gelb bleibt.
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=20, val_shift_limit=20, p=0.5),
            # ±10 % zoomen, ±10° drehen, ±5 % verschieben (andere Kameraperspektiven).
            A.Affine(scale=(0.9, 1.1), rotate=(-10, 10), translate_percent=0.05, p=0.5),
            A.GaussNoise(p=0.2),              # Sensorrauschen
        ]) if augment else None

    def __len__(self):
        # Anzahl der Beispiele; der DataLoader braucht das.
        return len(self.names)

    def __getitem__(self, i):
        # Bild (BGR, 3 Kanäle) und Maske (1 Kanal, 0/255) zum i-ten Namen laden.
        img_path, mask_path = self.names[i]
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if self.aug:
            # Bild und Maske *gemeinsam* transformieren, damit sie deckungsgleich bleiben.
            # (Farbänderungen wirken nur aufs Bild, geometrische auf beide.)
            out = self.aug(image=img, mask=mask)
            img, mask = out['image'], out['mask']
        x = to_tensor(img)  # skalieren + normalisieren + CHW (wie später in detect)
        # Maske auf Netzgröße bringen; INTER_NEAREST, damit keine Zwischenwerte entstehen.
        y = cv2.resize(mask, (NET_W, NET_H), interpolation=cv2.INTER_NEAREST)
        # 0/255 -> 0.0/1.0 und Kanal-Dimension ergänzen: (H, W) -> (1, H, W).
        y = (y > 127).astype(np.float32)[None]
        return torch.from_numpy(x), torch.from_numpy(y)


def dice_loss(logits, target, eps=1.0):
    # Logits -> Wahrscheinlichkeiten 0..1.
    p = torch.sigmoid(logits)
    # Überlappung von Vorhersage und Label, pro Bild summiert (über Kanal, H, W).
    inter = (p * target).sum((1, 2, 3))
    # Dice = 2*Überlappung / (Summe Vorhersage + Summe Label); 1 = perfekt.
    # eps verhindert Division durch 0 bei Bildern ganz ohne Linie.
    # Loss = 1 - Dice, gemittelt über den Batch.
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def main():
    # --- Kommandozeilenargumente ---
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)          # Durchläufe über alle Daten
    ap.add_argument('--batch', type=int, default=16)           # Bilder pro Gradientenschritt
    ap.add_argument('--lr', type=float, default=1e-3)          # Start-Lernrate
    ap.add_argument('--val-split', type=float, default=0.15)   # Anteil Validierungsdaten
    # Zusätzlich die mit "collect -p test:=true" aufgenommenen Bilder verwenden.
    ap.add_argument('--with-test', action='store_true')
    # parse_known_args: ignoriert unbekannte Argumente (z. B. von ros2 run angehängte --ros-args).
    args, _ = ap.parse_known_args()

    # --- Daten finden und aufteilen ---
    # Nur Bilder, zu denen auch eine Maske existiert.
    dirs = [(IMAGE_DIR, MASK_DIR)]
    if args.with_test:
        dirs.append((os.path.join(DATA_DIR, 'test', 'images'),
                     os.path.join(DATA_DIR, 'test', 'masks')))
    names = []
    for img_dir, mask_dir in dirs:
        if not os.path.isdir(img_dir):
            continue
        names += [(os.path.join(img_dir, n), os.path.join(mask_dir, n))
                  for n in sorted(os.listdir(img_dir))
                  if n.endswith('.png') and os.path.exists(os.path.join(mask_dir, n))]
    if len(names) < 10:
        raise SystemExit(f'Only {len(names)} image/mask pairs in {IMAGE_DIR} - collect more first.')
    # Mit festem Seed 0 mischen -> bei jedem Lauf dieselbe Aufteilung (vergleichbare Ergebnisse).
    random.Random(0).shuffle(names)
    n_val = max(1, int(len(names) * args.val_split))  # mindestens 1 Validierungsbild
    val_names, train_names = names[:n_val], names[n_val:]
    print(f'{len(train_names)} train / {len(val_names)} val images')

    # --- Gerät und DataLoader ---
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'  # GPU, falls vorhanden
    # Training: mit Augmentation, gemischt, 4 Hintergrundprozesse zum Laden.
    train_dl = DataLoader(LineDataset(train_names, True), args.batch, shuffle=True, num_workers=4)
    # Validierung: ohne Augmentation, nicht gemischt.
    val_dl = DataLoader(LineDataset(val_names, False), args.batch, num_workers=2)

    # --- Modell, Optimierer, Loss ---
    model = build_model('imagenet').to(dev)  # Encoder mit ImageNet-Gewichten vortrainiert
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)  # Adam mit Weight Decay
    # Lernrate folgt einer Kosinuskurve von lr bis ~0 über alle Epochen.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    # BCE pro Pixel; "WithLogits" wendet die Sigmoid intern (numerisch stabil) an.
    bce = torch.nn.BCEWithLogitsLoss()
    best = float('inf')  # bester bisheriger Val-Loss
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # --- Trainingsphase ---
        model.train()  # Trainingsmodus (BatchNorm aktualisiert seine Statistiken)
        tl = 0.0       # aufsummierter Trainings-Loss
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)  # Vorhersage: (B, 1, H, W) Logits
            # BCE (pixelweise) + Dice (Überlappung; wichtig, weil Linien nur wenige Pixel sind).
            loss = bce(logits, y) + dice_loss(logits, y)
            opt.zero_grad()   # alte Gradienten löschen
            loss.backward()   # Gradienten berechnen
            opt.step()        # Gewichte aktualisieren
            tl += loss.item() * len(x)  # mit Batchgröße gewichten -> später Mittelwert pro Bild
        sched.step()  # Lernrate für die nächste Epoche anpassen

        # --- Validierungsphase ---
        model.eval()  # Auswertemodus (BatchNorm fixiert)
        vl, inter, union = 0.0, 0.0, 0.0
        with torch.no_grad():  # keine Gradienten nötig -> schneller, weniger Speicher
            for x, y in val_dl:
                x, y = x.to(dev), y.to(dev)
                logits = model(x)
                vl += (bce(logits, y) + dice_loss(logits, y)).item() * len(x)
                # logit > 0 entspricht Wahrscheinlichkeit > 0.5 -> binäre Vorhersage.
                pred = (logits > 0).float()
                inter += (pred * y).sum().item()             # Pixel: Vorhersage UND Label
                union += ((pred + y) > 0).float().sum().item()  # Pixel: Vorhersage ODER Label
        tl /= len(train_names)  # mittlerer Loss pro Bild
        vl /= len(val_names)
        # IoU (Intersection over Union) über alle Val-Bilder; 1.0 = perfekt.
        # Keine Linie in Vorhersage und Label -> per Definition 1.0.
        iou = inter / union if union else 1.0
        tag = ''
        # Nur speichern, wenn das Modell auf den Val-Daten besser ist als bisher
        # -> am Ende liegt das beste, nicht das letzte Modell auf der Platte.
        if vl < best:
            best = vl
            torch.save(model.state_dict(), MODEL_PATH)  # nur die Gewichte, nicht die Klasse
            tag = '  -> saved'
        print(f'epoch {epoch:3d}  train {tl:.4f}  val {vl:.4f}  IoU {iou:.3f}{tag}')

    print(f'Best model: {MODEL_PATH}')


if __name__ == '__main__':
    main()
