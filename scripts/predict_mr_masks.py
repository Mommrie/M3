#!/usr/bin/env python
"""
predict_mr_masks.py — Generate predicted MR prostate masks using trained MR seg model.

Creates pred_moving_mask.nii.gz for each case, replacing GT moving_mask
in IO Dice/Boundary loss (compliance: MR labels are not a test-time input).

Usage:
    conda run -n mic python scripts/predict_mr_masks.py \
        --split test --ckpt checkpoints/mr_seg_model/best.pth --gpu 0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
sys.path.insert(0, str(PROJECT_ROOT))

from models.seg_model import TRUSSegModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save_dir", default=None,
                        help="Output dir. Default: data/predicted_mr_masks/{split}/")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    crop_dir = PROJECT_ROOT / "data" / "crop_img" / "uRegPro" / args.split

    save_dir = Path(args.save_dir) if args.save_dir else \
        PROJECT_ROOT / "data" / "predicted_mr_masks" / args.split
    save_dir.mkdir(parents=True, exist_ok=True)

    model = TRUSSegModel()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"Loaded model from {args.ckpt} (epoch {ckpt.get('epoch', '?')}, "
          f"val_dsc={ckpt.get('val_dsc', '?'):.4f})")

    cases = sorted([d.name for d in crop_dir.iterdir()
                   if d.is_dir() and d.name.startswith("case")])
    print(f"Predicting MR masks for {len(cases)} {args.split} cases...")

    dscs = []
    for i, case_id in enumerate(cases):
        case_dir = crop_dir / case_id
        moving = nib.load(str(case_dir / "moving.nii.gz")).get_fdata(dtype=np.float32)
        s = moving.std()
        moving_norm = (moving - moving.mean()) / s if s > 1e-6 else moving - moving.mean()
        moving_t = torch.from_numpy(moving_norm).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(moving_t)
            pred = (torch.sigmoid(logits) > args.threshold).float()

        pred_np = pred[0, 0].cpu().numpy().astype(np.float32)

        out_dir = save_dir / case_id
        out_dir.mkdir(parents=True, exist_ok=True)
        nib.save(
            nib.Nifti1Image(pred_np, affine=np.eye(4)),
            str(out_dir / "pred_moving_mask.nii.gz")
        )

        gt_mask_path = case_dir / "moving_mask.nii.gz"
        if gt_mask_path.exists():
            gt = nib.load(str(gt_mask_path)).get_fdata(dtype=np.float32)
            gt_b = (gt > 0.5).astype(np.float32)
            inter = (pred_np * gt_b).sum()
            total = pred_np.sum() + gt_b.sum()
            dsc = 2 * inter / total if total > 0 else 1.0
            dscs.append(dsc)
            print(f"  [{i+1}/{len(cases)}] {case_id} DSC={dsc:.4f}")
        else:
            print(f"  [{i+1}/{len(cases)}] {case_id} (no GT)")

    if dscs:
        print(f"\nMean DSC: {np.mean(dscs):.4f} +/- {np.std(dscs):.4f}")
    print(f"Saved to {save_dir}")


if __name__ == "__main__":
    main()
