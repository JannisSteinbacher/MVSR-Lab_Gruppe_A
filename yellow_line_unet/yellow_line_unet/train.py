"""Train the U-Net on data/images + data/masks and save models/yellow_lines_unet.pt.

ros2 run yellow_line_unet train --epochs 30
"""
import argparse
import os
import random

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from yellow_line_unet.common import (IMAGE_DIR, MASK_DIR, MODEL_PATH, NET_H, NET_W,
                                     build_model, to_tensor)


class LineDataset(Dataset):
    def __init__(self, names, augment):
        self.names = names
        self.aug = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=20, val_shift_limit=20, p=0.5),
            A.Affine(scale=(0.9, 1.1), rotate=(-10, 10), translate_percent=0.05, p=0.5),
            A.GaussNoise(p=0.2),
        ]) if augment else None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img = cv2.imread(os.path.join(IMAGE_DIR, self.names[i]))
        mask = cv2.imread(os.path.join(MASK_DIR, self.names[i]), cv2.IMREAD_GRAYSCALE)
        if self.aug:
            out = self.aug(image=img, mask=mask)
            img, mask = out['image'], out['mask']
        x = to_tensor(img)
        y = cv2.resize(mask, (NET_W, NET_H), interpolation=cv2.INTER_NEAREST)
        y = (y > 127).astype(np.float32)[None]
        return torch.from_numpy(x), torch.from_numpy(y)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--val-split', type=float, default=0.15)
    args, _ = ap.parse_known_args()

    names = sorted(n for n in os.listdir(IMAGE_DIR)
                   if n.endswith('.png') and os.path.exists(os.path.join(MASK_DIR, n)))
    if len(names) < 10:
        raise SystemExit(f'Only {len(names)} image/mask pairs in {IMAGE_DIR} - collect more first.')
    random.Random(0).shuffle(names)
    n_val = max(1, int(len(names) * args.val_split))
    val_names, train_names = names[:n_val], names[n_val:]
    print(f'{len(train_names)} train / {len(val_names)} val images')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_dl = DataLoader(LineDataset(train_names, True), args.batch, shuffle=True, num_workers=4)
    val_dl = DataLoader(LineDataset(val_names, False), args.batch, num_workers=2)

    model = build_model('imagenet').to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    bce = torch.nn.BCEWithLogitsLoss()
    best = float('inf')
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tl = 0.0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            loss = bce(logits, y) + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(x)
        sched.step()

        model.eval()
        vl, inter, union = 0.0, 0.0, 0.0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(dev), y.to(dev)
                logits = model(x)
                vl += (bce(logits, y) + dice_loss(logits, y)).item() * len(x)
                pred = (logits > 0).float()
                inter += (pred * y).sum().item()
                union += ((pred + y) > 0).float().sum().item()
        tl /= len(train_names)
        vl /= len(val_names)
        iou = inter / union if union else 1.0
        tag = ''
        if vl < best:
            best = vl
            torch.save(model.state_dict(), MODEL_PATH)
            tag = '  -> saved'
        print(f'epoch {epoch:3d}  train {tl:.4f}  val {vl:.4f}  IoU {iou:.3f}{tag}')

    print(f'Best model: {MODEL_PATH}')


if __name__ == '__main__':
    main()
