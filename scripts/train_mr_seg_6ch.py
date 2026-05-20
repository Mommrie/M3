#!/usr/bin/env python
"""
train_mr_seg_6ch.py — Train 6-channel MR segmentation model.

Predicts 6 anatomical structures from MR images. Used as IO source labels
for centroid alignment and label Dice losses (compliant: model-predicted, not GT).

Channels: 0=prostate, 1=lesion, 2=zonal, 3=urethra, 4=ch4, 5=ch5
Channels 4-5 are very sparse (17/65 and 2/65 cases) — handled via channel masking.

Usage:
    conda run -n mic python scripts/train_mr_seg_6ch.py --epochs 300 --gpu 0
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

N_CHANNELS = 6
CHANNEL_WEIGHTS = [1.0, 2.0, 2.0, 2.0, 1.0, 0.5]


class MRSeg6chDataset(Dataset):
    def __init__(self, split="train", augment=True):
        self.crop_dir = PROJECT_ROOT / "data" / "crop_img" / "uRegPro" / split
        self.cases = sorted([d.name for d in self.crop_dir.iterdir()
                           if d.is_dir() and d.name.startswith("case")])
        self.augment = augment and (split == "train")
        valid = [c for c in self.cases
                 if (self.crop_dir / c / "moving_mask_6ch.nii.gz").exists()]
        self.cases = valid
        print(f"[MRSeg6ch] {split}: {len(self.cases)} cases, augment={self.augment}")

    def __len__(self):
        return len(self.cases)

    def _zscore(self, img):
        s = img.std()
        return (img - img.mean()) / s if s > 1e-6 else img - img.mean()

    def __getitem__(self, idx):
        case_dir = self.crop_dir / self.cases[idx]
        moving = nib.load(str(case_dir / "moving.nii.gz")).get_fdata(dtype=np.float32)
        mask_6ch = nib.load(str(case_dir / "moving_mask_6ch.nii.gz")).get_fdata(dtype=np.float32)

        moving = self._zscore(moving)
        mask_6ch = (mask_6ch > 0.5).astype(np.float32)

        if self.augment:
            for axis in range(3):
                if np.random.rand() < 0.5:
                    moving = np.flip(moving, axis=axis).copy()
                    mask_6ch = np.flip(mask_6ch, axis=axis).copy()
            if np.random.rand() < 0.3:
                gamma = np.random.uniform(0.7, 1.4)
                moving = np.sign(moving) * np.abs(moving) ** gamma
            if np.random.rand() < 0.3:
                noise = np.random.normal(0, 0.05, moving.shape).astype(np.float32)
                moving = moving + noise
            if np.random.rand() < 0.2:
                moving, mask_6ch = self._random_affine(moving, mask_6ch)

        moving_t = torch.from_numpy(moving.copy()).unsqueeze(0)  # (1, H, W, D)
        mask_t = torch.from_numpy(np.transpose(mask_6ch.copy(), (3, 0, 1, 2)))  # (6, H, W, D)
        # Channel validity mask: 1 if channel has >=10 positive voxels
        valid = torch.tensor([(mask_t[ch].sum() >= 10).float() for ch in range(N_CHANNELS)])
        return moving_t, mask_t, valid

    def _random_affine(self, img, mask_6ch):
        from scipy.ndimage import affine_transform
        angle_deg = np.random.uniform(-10, 10)
        angle_rad = np.deg2rad(angle_deg)
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        center = np.array(img.shape[:2]) / 2.0
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        offset = center - rot[:2, :2] @ center
        full_offset = np.array([offset[0], offset[1], 0], dtype=np.float32)
        img_out = affine_transform(img, rot, offset=full_offset, order=1, mode='constant', cval=0)
        out_6ch = np.zeros_like(mask_6ch)
        for ch in range(mask_6ch.shape[-1]):
            out_6ch[..., ch] = affine_transform(
                mask_6ch[..., ch], rot, offset=full_offset, order=0, mode='constant', cval=0)
        return img_out.astype(np.float32), (out_6ch > 0.5).astype(np.float32)


def weighted_dice_bce_loss(logits, target, valid, weights):
    """Per-channel weighted Dice + BCE loss, only on valid channels."""
    total = 0.0
    n_valid = 0
    for ch in range(logits.shape[1]):
        if valid[:, ch].sum() < 0.5:
            continue
        pred_ch = logits[:, ch:ch+1]
        tgt_ch = target[:, ch:ch+1]
        # Focal-style BCE for rare channels
        bce = nn.functional.binary_cross_entropy_with_logits(pred_ch, tgt_ch, reduction='mean')
        pred_s = torch.sigmoid(pred_ch)
        inter = (pred_s * tgt_ch).sum()
        union = pred_s.sum() + tgt_ch.sum()
        dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
        total = total + weights[ch] * (bce + dice)
        n_valid += 1
    return total / max(n_valid, 1)


def compute_per_ch_dsc(pred, target):
    dscs = []
    for ch in range(pred.shape[1]):
        p = (pred[:, ch] > 0.5).float()
        t = (target[:, ch] > 0.5).float()
        inter = (p * t).sum()
        total = p.sum() + t.sum()
        dsc = (2.0 * inter / total).item() if total > 0 else float('nan')
        dscs.append(dsc)
    return dscs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save_dir", default="checkpoints/mr_seg_6ch")
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    save_dir = PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = MRSeg6chDataset("train", augment=True)
    val_ds = MRSeg6chDataset("val", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)

    model = TRUSSegModel(in_channels=1, out_channels=N_CHANNELS,
                         features=(32, 32, 64, 128, 256, 32)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=20, min_lr=1e-6)

    weights = torch.tensor(CHANNEL_WEIGHTS, device=device)
    best_dsc_mean = 0.0

    log_file = save_dir / "train_log.csv"
    with open(log_file, "w") as f:
        f.write("epoch,train_loss,val_dsc_ch0,val_dsc_ch1,val_dsc_ch2,val_dsc_ch3,"
                "val_dsc_ch4,val_dsc_ch5,val_dsc_mean,lr\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for img, mask, valid in train_loader:
            img, mask, valid = img.to(device), mask.to(device), valid.to(device)
            logits = model(img)
            loss = weighted_dice_bce_loss(logits, mask, valid, weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)

        model.eval()
        all_dscs = [[] for _ in range(N_CHANNELS)]
        with torch.no_grad():
            for img, mask, valid in val_loader:
                img, mask = img.to(device), mask.to(device)
                logits = model(img)
                pred = torch.sigmoid(logits)
                dscs = compute_per_ch_dsc(pred, mask)
                for ch, d in enumerate(dscs):
                    if not np.isnan(d):
                        all_dscs[ch].append(d)

        ch_means = [np.mean(d) if d else 0.0 for d in all_dscs]
        # Weighted score: ch0 anchors quality, small channels get bonus
        # This avoids penalizing the model when weak channels start learning
        score_weights = [0.4, 0.15, 0.15, 0.15, 0.075, 0.075]
        val_dsc_mean = sum(w * d for w, d in zip(score_weights, ch_means))

        lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_dsc_mean)

        with open(log_file, "a") as f:
            ch_str = ",".join(f"{m:.4f}" for m in ch_means)
            f.write(f"{epoch},{avg_loss:.4f},{ch_str},{val_dsc_mean:.4f},{lr:.6f}\n")

        if val_dsc_mean > best_dsc_mean:
            best_dsc_mean = val_dsc_mean
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_dsc_per_ch": ch_means,
                "val_dsc_mean": val_dsc_mean,
                "n_channels": N_CHANNELS,
            }, str(save_dir / "best.pth"))
            tag = " * NEW BEST"
        else:
            tag = ""

        if epoch % 10 == 0 or epoch <= 5 or tag:
            ch_str = " ".join(f"ch{i}={ch_means[i]:.3f}" for i in range(N_CHANNELS))
            print(f"Ep {epoch:3d}/{args.epochs} | loss={avg_loss:.4f} | "
                  f"{ch_str} | mean={val_dsc_mean:.4f} | lr={lr:.1e}{tag}")

        # Always save last epoch
        torch.save({
            "model": model.state_dict(),
            "epoch": epoch,
            "val_dsc_per_ch": ch_means,
            "val_dsc_mean": val_dsc_mean,
            "n_channels": N_CHANNELS,
        }, str(save_dir / "last.pth"))

    print(f"\nTraining complete. Best val DSC mean = {best_dsc_mean:.4f}")
    print(f"Per-channel: {[f'{m:.3f}' for m in ch_means]}")
    print(f"Saved to {save_dir}")


if __name__ == "__main__":
    main()
