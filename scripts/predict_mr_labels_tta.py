#!/usr/bin/env python
"""
predict_mr_labels_tta.py — Generate TTA-enhanced 6ch MR label predictions.

Runs the 6ch MR seg model with test-time augmentation (8 flip combinations),
averages soft predictions, then thresholds. This should improve label quality
over single-pass prediction, especially for boundary regions.

Usage:
    conda run -n mic python scripts/predict_mr_labels_tta.py --split test --gpu 0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
sys.path.insert(0, str(PROJECT_ROOT))

from models.seg_model import TRUSSegModel

FLIP_COMBOS = [
    (),          # original
    (2,),        # flip H
    (3,),        # flip W
    (4,),        # flip D
    (2, 3),      # flip H+W
    (2, 4),      # flip H+D
    (3, 4),      # flip W+D
    (2, 3, 4),   # flip H+W+D
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--ckpt", default=str(PROJECT_ROOT / "checkpoints/mr_seg_6ch_v2/best.pth"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save_dir", default=None)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")

    if args.split == "test":
        crop_dir = PROJECT_ROOT / "data" / "crop_img" / "uRegPro" / "test"
    else:
        crop_dir = PROJECT_ROOT / "data" / "crop_img" / "uRegPro" / args.split

    save_dir = Path(args.save_dir) if args.save_dir else \
        PROJECT_ROOT / "data" / "predicted_mr_masks_6ch_tta" / args.split
    save_dir.mkdir(parents=True, exist_ok=True)

    model = TRUSSegModel(in_channels=1, out_channels=6)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"Loaded 6ch model from {args.ckpt}")
    print(f"  epoch={ckpt.get('epoch', '?')}, val_ch0_dsc={ckpt.get('val_dsc', ckpt.get('val_ch0_dsc', '?'))}")

    cases = sorted([d.name for d in crop_dir.iterdir()
                   if d.is_dir() and d.name.startswith("case")])
    print(f"TTA prediction for {len(cases)} {args.split} cases ({len(FLIP_COMBOS)} augmentations)...")

    for i, case_id in enumerate(cases):
        case_dir = crop_dir / case_id
        moving = nib.load(str(case_dir / "moving.nii.gz")).get_fdata(dtype=np.float32)
        s = moving.std()
        moving_norm = (moving - moving.mean()) / s if s > 1e-6 else moving - moving.mean()
        moving_t = torch.from_numpy(moving_norm).unsqueeze(0).unsqueeze(0).to(device)

        # Accumulate soft predictions across augmentations
        soft_sum = torch.zeros(1, 6, *moving.shape, device=device)

        with torch.no_grad():
            for flip_dims in FLIP_COMBOS:
                x = moving_t
                for d in flip_dims:
                    x = torch.flip(x, dims=[d])

                logits = model(x)
                prob = torch.sigmoid(logits)

                # Reverse flips
                for d in reversed(flip_dims):
                    prob = torch.flip(prob, dims=[d])

                soft_sum += prob

        soft_avg = soft_sum / len(FLIP_COMBOS)
        pred = (soft_avg > args.threshold).float()

        # Save as (H, W, D, 6) to match expected format
        pred_np = pred[0].cpu().numpy()  # (6, H, W, D)
        pred_np = np.transpose(pred_np, (1, 2, 3, 0)).astype(np.float32)  # (H, W, D, 6)

        out_path = save_dir / f"{case_id}.nii.gz"
        nib.save(nib.Nifti1Image(pred_np, np.eye(4)), str(out_path))

        n_ch = sum(1 for ch in range(6) if pred_np[..., ch].sum() > 10)
        print(f"  [{i+1}/{len(cases)}] {case_id}: {n_ch}/6 channels, "
              f"ch0_vol={pred_np[...,0].sum():.0f}vox")

    print(f"\nSaved TTA predictions to {save_dir}")


if __name__ == "__main__":
    main()
