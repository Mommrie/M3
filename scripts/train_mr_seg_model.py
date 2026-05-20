#!/usr/bin/env python
"""
train_mr_seg_model.py — Train MR prostate segmentation model.

Uses ONLY training data (65 cases) with GT moving_mask (MR prostate mask) as supervision.
Validates on val set (8 cases).
The trained model predicts MR prostate masks for test set — used as IO Dice source
(since MR labels are not an official test-time input per μ-RegPro task spec).

Usage:
    conda run -n mic python scripts/train_mr_seg_model.py --epochs 200 --gpu 0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
sys.path.insert(0, str(PROJECT_ROOT))

from models.seg_model import TRUSSegModel


class MRSegDataset(Dataset):
    """Load MR images and prostate masks from crop_img."""

    def __init__(self, split="train", augment=True):
        self.crop_dir = PROJECT_ROOT / "data" / "crop_img" / "uRegPro" / split
        self.cases = sorted([d.name for d in self.crop_dir.iterdir()
                           if d.is_dir() and d.name.startswith("case")])
        self.augment = augment and (split == "train")
        print(f"[MRSegDataset] {split}: {len(self.cases)} cases, augment={self.augment}")

    def __len__(self):
        return len(self.cases)

    def _zscore(self, img):
        s = img.std()
        return (img - img.mean()) / s if s > 1e-6 else img - img.mean()

    def __getitem__(self, idx):
        case_dir = self.crop_dir / self.cases[idx]
        moving = nib.load(str(case_dir / "moving.nii.gz")).get_fdata(dtype=np.float32)
        mask = nib.load(str(case_dir / "moving_mask.nii.gz")).get_fdata(dtype=np.float32)

        moving = self._zscore(moving)
        mask = (mask > 0.5).astype(np.float32)

        if self.augment:
            if np.random.rand() < 0.5:
                moving = np.flip(moving, axis=0).copy()
                mask = np.flip(mask, axis=0).copy()
            if np.random.rand() < 0.5:
                moving = np.flip(moving, axis=1).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() < 0.5:
                moving = np.flip(moving, axis=2).copy()
                mask = np.flip(mask, axis=2).copy()
            if np.random.rand() < 0.3:
                gamma = np.random.uniform(0.7, 1.4)
                moving = np.sign(moving) * np.abs(moving) ** gamma
            if np.random.rand() < 0.3:
                noise = np.random.normal(0, 0.05, moving.shape).astype(np.float32)
                moving = moving + noise
            if np.random.rand() < 0.3:
                scale = np.random.uniform(0.9, 1.1)
                moving = moving * scale
            if np.random.rand() < 0.2:
                moving, mask = self._random_affine(moving, mask)

        moving_t = torch.from_numpy(moving.copy()).unsqueeze(0)
        mask_t = torch.from_numpy(mask.copy()).unsqueeze(0)
        return moving_t, mask_t

    def _random_affine(self, img, mask):
        from scipy.ndimage import affine_transform
        angle_deg = np.random.uniform(-10, 10)
        angle_rad = np.deg2rad(angle_deg)
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        center = np.array(img.shape[:2]) / 2.0
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        offset = center - rot[:2, :2] @ center
        full_offset = np.array([offset[0], offset[1], 0], dtype=np.float32)
        img_out = affine_transform(img, rot, offset=full_offset, order=1, mode='constant', cval=0)
        mask_out = affine_transform(mask, rot, offset=full_offset, order=0, mode='constant', cval=0)
        return img_out.astype(np.float32), mask_out.astype(np.float32)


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
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save_dir", default="checkpoints/mr_seg_model")
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    save_dir = PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = MRSegDataset("train", augment=True)
    val_ds = MRSegDataset("val", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)

    model = TRUSSegModel().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=20, min_lr=1e-6)
    bce = nn.BCEWithLogitsLoss()

    best_dsc = 0.0
    log_file = save_dir / "train_log.csv"
    with open(log_file, "w") as f:
        f.write("epoch,train_loss,val_dsc,lr\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            logits = model(img)
            loss = bce(logits, mask) + dice_loss(logits, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)

        model.eval()
        val_dscs = []
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                logits = model(img)
                pred = torch.sigmoid(logits)
                val_dscs.append(compute_dsc(pred, mask))
        val_dsc = np.mean(val_dscs)

        lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_dsc)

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

    print(f"\nTraining complete. Best val DSC = {best_dsc:.4f}")
    print(f"Saved to {save_dir}")


if __name__ == "__main__":
    main()
