#!/usr/bin/env python
"""
train_seg_model.py — Train TRUS prostate segmentation model.

Uses ONLY training data (65 cases) with GT fixed_mask as supervision.
Validates on val set (8 cases).
The trained model can then predict masks for test set cleanly.

Usage:
    conda run -n mic python scripts/train_seg_model.py --epochs 100 --gpu 0
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
sys.path.insert(0, str(PROJECT_ROOT))

from models.seg_model import TRUSSegModel


class TRUSSegDataset(Dataset):
    """Load TRUS images and prostate masks from crop_img."""

    def __init__(self, split="train", augment=True):
        self.crop_dir = PROJECT_ROOT / "data" / "crop_img" / "uRegPro" / split
        self.cases = sorted([d.name for d in self.crop_dir.iterdir()
                           if d.is_dir() and d.name.startswith("case")])
        self.augment = augment and (split == "train")
        print(f"[SegDataset] {split}: {len(self.cases)} cases, augment={self.augment}")

    def __len__(self):
        return len(self.cases)

    def _zscore(self, img):
        s = img.std()
        return (img - img.mean()) / s if s > 1e-6 else img - img.mean()

    def __getitem__(self, idx):
        case_dir = self.crop_dir / self.cases[idx]
        fixed = nib.load(str(case_dir / "fixed.nii.gz")).get_fdata(dtype=np.float32)
        mask = nib.load(str(case_dir / "fixed_mask.nii.gz")).get_fdata(dtype=np.float32)

        fixed = self._zscore(fixed)
        mask = (mask > 0.5).astype(np.float32)

        if self.augment:
            if np.random.rand() < 0.5:
                fixed = np.flip(fixed, axis=0).copy()
                mask = np.flip(mask, axis=0).copy()
            if np.random.rand() < 0.5:
                fixed = np.flip(fixed, axis=1).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() < 0.3:
                gamma = np.random.uniform(0.8, 1.2)
                fixed = np.sign(fixed) * np.abs(fixed) ** gamma

        fixed_t = torch.from_numpy(fixed).unsqueeze(0)   # (1, H, W, D)
        mask_t = torch.from_numpy(mask).unsqueeze(0)      # (1, H, W, D)
        return fixed_t, mask_t


def dice_loss(pred, target, smooth=1.0):
    pred_s = torch.sigmoid(pred)
    inter = (pred_s * target).sum()
    union = pred_s.sum() + target.sum()
    return 1.0 - (2.0 * inter + smooth) / (union + smooth)


def compute_dsc(pred, target):
    p = (pred > 0.5).float()
    t = (target > 0.5).float()
    inter = (p * t).sum()
    total = p.sum() + t.sum()
    return (2.0 * inter / total).item() if total > 0 else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save_dir", default="checkpoints/seg_model")
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    save_dir = PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = TRUSSegDataset("train", augment=True)
    val_ds = TRUSSegDataset("val", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)

    model = TRUSSegModel().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    bce = nn.BCEWithLogitsLoss()

    best_dsc = 0.0
    log_file = save_dir / "train_log.csv"
    with open(log_file, "w") as f:
        f.write("epoch,train_loss,val_dsc,lr\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for fixed, mask in train_loader:
            fixed, mask = fixed.to(device), mask.to(device)
            logits = model(fixed)
            loss = bce(logits, mask) + dice_loss(logits, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)

        model.eval()
        val_dscs = []
        with torch.no_grad():
            for fixed, mask in val_loader:
                fixed, mask = fixed.to(device), mask.to(device)
                logits = model(fixed)
                pred = torch.sigmoid(logits)
                val_dscs.append(compute_dsc(pred, mask))
        val_dsc = np.mean(val_dscs)

        lr = scheduler.get_last_lr()[0]
        scheduler.step()

        with open(log_file, "a") as f:
            f.write(f"{epoch},{avg_loss:.4f},{val_dsc:.4f},{lr:.6f}\n")

        if val_dsc > best_dsc:
            best_dsc = val_dsc
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_dsc": val_dsc,
            }, str(save_dir / "best.pth"))
            tag = " ★ NEW BEST"
        else:
            tag = ""

        if epoch % 10 == 0 or epoch <= 5 or tag:
            print(f"Ep {epoch:3d}/{args.epochs} | loss={avg_loss:.4f} | "
                  f"val_DSC={val_dsc:.4f} | lr={lr:.1e}{tag}")

    torch.save({
        "model": model.state_dict(),
        "epoch": args.epochs,
        "val_dsc": val_dsc,
    }, str(save_dir / "last.pth"))

    print(f"\nTraining complete. Best val DSC = {best_dsc:.4f}")
    print(f"Saved to {save_dir}")


if __name__ == "__main__":
    main()
