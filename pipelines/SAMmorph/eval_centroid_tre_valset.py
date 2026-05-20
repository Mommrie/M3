#!/usr/bin/env python
"""
SAMmorph centroid-based TRE on mu-RegPro val set (8 cases).

Goal: Check if SAMmorph's centroid TRE on val matches the paper's claimed 6.06mm,
which would confirm the paper reports val set numbers.

Computes BOTH:
  1. SAMmorph-style centroid TRE (warp 6-ch label mask -> centroid distance * 0.8mm)
  2. Our point-landmark TRE (Gaussian blob warp of apex/base/lesion/urethra)

For comparison: SAMmorph centroid TRE on test set = 11.46mm.

Usage:
    conda run -n mic python pipelines/SAMmorph/eval_centroid_tre_valset.py
"""

import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from pathlib import Path
from glob import glob
from scipy.ndimage import center_of_mass

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
SAMMORPH_ROOT = PROJECT_ROOT / "pipelines" / "SAMmorph"
DATA_ROOT = SAMMORPH_ROOT / "mureg_data"
VAL_ROOT = DATA_ROOT / "val"
CKPT_PATH = SAMMORPH_ROOT / "logs" / "Mureg" / "segmet_cycle_full" / "checkpoints" / "best-epoch-31.pt"

sys.path.insert(0, str(SAMMORPH_ROOT))

SPACING_MM = 0.8

# Padding: same as test set (identical raw shapes)
# MR: (120, 128, 128) -> pad to (128, 128, 128)
# US: (81, 118, 88) -> pad to (128, 128, 128)
MR_PAD = ((0, 0), (4, 4), (0, 0), (0, 0))
US_PAD = ((0, 0), (23, 24), (5, 5), (20, 20))
MR_PAD_OFFSET = np.array([4, 0, 0], dtype=np.float64)
US_PAD_OFFSET = np.array([23, 5, 20], dtype=np.float64)
PADDED_SHAPE = (128, 128, 128)
MR_PAD_6CH = ((0, 0), (4, 4), (0, 0), (0, 0))
US_PAD_6CH = ((0, 0), (23, 24), (5, 5), (20, 20))


def get_reference_grid3d(shape):
    mesh = [torch.linspace(-1, 1, s) for s in shape]
    grid = torch.stack(torch.meshgrid(*mesh, indexing="ij"))
    return grid.unsqueeze(0).float().cuda()


def warp3d(img, ddf):
    grid = get_reference_grid3d(img.shape[-3:])
    new_grid = grid + ddf
    new_grid = new_grid.permute(0, 2, 3, 4, 1)
    new_grid = new_grid[..., [2, 1, 0]]
    return F.grid_sample(img, new_grid, mode="bilinear", align_corners=False)


def compute_centroid_np(mask):
    if mask.sum() < 10:
        return None
    return np.array(center_of_mass(mask > 0.5), dtype=np.float64)


def make_gaussian_blob(shape, center_voxel, sigma=2.0):
    coords = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float64)
    diff = coords - np.array(center_voxel)[:, None, None, None]
    blob = np.exp(-0.5 * np.sum(diff ** 2, axis=0) / sigma ** 2)
    return blob.astype(np.float32)


def warp_landmark_blob(ddf_tensor, lm_voxel_padded, padded_shape, sigma=2.0):
    blob = make_gaussian_blob(padded_shape, lm_voxel_padded, sigma=sigma)
    blob_t = torch.from_numpy(blob).unsqueeze(0).unsqueeze(0).float().cuda()
    warped = warp3d(blob_t, ddf_tensor)
    warped_np = warped[0, 0].detach().cpu().numpy()
    warped_np[warped_np < 0.01 * warped_np.max()] = 0
    if warped_np.sum() < 1e-8:
        return None
    return np.array(center_of_mass(warped_np))


def dice_score(pred, target):
    pred_b = (pred > 0.5).astype(np.float32)
    tgt_b = (target > 0.5).astype(np.float32)
    intersection = (pred_b * tgt_b).sum()
    if pred_b.sum() + tgt_b.sum() == 0:
        return 1.0
    return 2.0 * intersection / (pred_b.sum() + tgt_b.sum())


def extract_landmarks_from_raw_labels(mr_labels, us_labels):
    """Extract point landmarks from raw 6-ch label maps (same as compare_tre_metrics.py)."""
    lm = {"mr": {}, "us": {}}
    for modality, labels in [("mr", mr_labels), ("us", us_labels)]:
        prostate = labels[..., 0]
        z_profile = prostate.sum(axis=(0, 1))
        z_indices = np.where(z_profile > 0)[0]
        if len(z_indices) >= 2:
            z_min, z_max = z_indices[0], z_indices[-1]
            apex_slice = prostate[:, :, z_min]
            if apex_slice.sum() > 0:
                com = center_of_mass(apex_slice)
                lm[modality]["apex"] = np.array([com[0], com[1], z_min], dtype=np.float64)
            base_slice = prostate[:, :, z_max]
            if base_slice.sum() > 0:
                com = center_of_mass(base_slice)
                lm[modality]["base"] = np.array([com[0], com[1], z_max], dtype=np.float64)
        if labels.shape[-1] > 1:
            lesion = labels[..., 1]
            if (lesion > 0.5).sum() >= 10:
                lm[modality]["lesion"] = np.array(center_of_mass(lesion > 0.5), dtype=np.float64)
        if labels.shape[-1] > 3:
            urethra = labels[..., 3]
            if (urethra > 0.5).sum() >= 10:
                lm[modality]["urethra"] = np.array(center_of_mass(urethra > 0.5), dtype=np.float64)
    return lm


def main():
    print("=" * 70)
    print("SAMmorph Centroid TRE on mu-RegPro VAL SET (8 cases)")
    print("Paper claims: 6.06mm TRE. Test set centroid TRE: 11.46mm")
    print("=" * 70)

    # Load model
    print(f"\nLoading checkpoint: {CKPT_PATH}")
    model = torch.load(str(CKPT_PATH), map_location="cuda:0", weights_only=False)
    model.eval()
    model.cuda()

    # Build SegData lookup
    seg_mr_map = {Path(p).stem.replace(".nii", ""): p
                  for p in sorted(glob(str(DATA_ROOT / "SegData" / "mr_labels" / "*.nii.gz")))}
    seg_us_map = {Path(p).stem.replace(".nii", ""): p
                  for p in sorted(glob(str(DATA_ROOT / "SegData" / "us_labels" / "*.nii.gz")))}

    mr_paths = sorted(glob(str(VAL_ROOT / "mr_images" / "*.nii.gz")))
    print(f"Val cases: {len(mr_paths)}")

    # Collect results
    centroid_tres = []
    point_tres = []
    dscs = []
    centroid_per_ch = {i: [] for i in range(6)}
    point_per_lm = {n: [] for n in ["apex", "base", "lesion", "urethra"]}
    ch_names = ["prostate", "lesion", "ch2", "urethra", "ch4", "ch5"]

    for idx, mr_path in enumerate(mr_paths):
        case_id = Path(mr_path).stem.replace(".nii", "")
        print(f"\n{'─'*50}")
        print(f"Case {idx+1}/8: {case_id}")

        # Load raw data
        mr_img = np.squeeze(nib.load(mr_path).get_fdata())
        us_img = np.squeeze(nib.load(str(VAL_ROOT / "us_images" / f"{case_id}.nii.gz")).get_fdata())
        mr_labels = nib.load(str(VAL_ROOT / "mr_labels" / f"{case_id}.nii.gz")).get_fdata()
        us_labels = nib.load(str(VAL_ROOT / "us_labels" / f"{case_id}.nii.gz")).get_fdata()

        # Load SegData (preSeg) for SAMmorph input
        mr_preseg = nib.load(seg_mr_map[case_id]).get_fdata()
        us_preseg = nib.load(seg_us_map[case_id]).get_fdata()

        # Prostate masks for DSC
        mr_prostate = (mr_labels[..., 0] > 127).astype(np.float32)
        us_prostate = (us_labels[..., 0] > 127).astype(np.float32)

        # Pad images
        mr_data = np.pad(mr_img[None, ...], MR_PAD, mode="constant")
        us_data = np.pad(us_img[None, ...], US_PAD, mode="constant")
        mr_mask = np.pad(mr_prostate[None, ...], MR_PAD, mode="constant")
        us_mask = np.pad(us_prostate[None, ...], US_PAD, mode="constant")

        # Pad 6-ch labels for centroid TRE
        mr_labels_t = np.transpose(mr_labels, (3, 0, 1, 2))
        us_labels_t = np.transpose(us_labels, (3, 0, 1, 2))
        mr_labels_padded = np.pad(mr_labels_t, MR_PAD_6CH, mode="constant")
        us_labels_padded = np.pad(us_labels_t, US_PAD_6CH, mode="constant")

        # SegData preseg: prostate channel only for model input
        mr_preseg_p = (mr_preseg[..., 0] > 127).astype(np.float32)
        us_preseg_p = (us_preseg[..., 0] > 127).astype(np.float32)
        mr_preseg_padded = np.pad(mr_preseg_p[None, ...], MR_PAD, mode="constant")
        us_preseg_padded = np.pad(us_preseg_p[None, ...], US_PAD, mode="constant")

        # To tensors
        fx_img_t = torch.FloatTensor(us_data).unsqueeze(0).cuda()
        mv_img_t = torch.FloatTensor(mr_data).unsqueeze(0).cuda()
        fx_preseg_t = torch.FloatTensor(us_preseg_padded).unsqueeze(0).cuda()
        mv_preseg_t = torch.FloatTensor(mr_preseg_padded).unsqueeze(0).cuda()
        fx_mask_t = torch.FloatTensor(us_mask).unsqueeze(0).cuda()
        mv_mask_t = torch.FloatTensor(mr_mask).unsqueeze(0).cuda()

        # Run SAMmorph inference
        with torch.no_grad():
            input_cat = torch.cat([fx_img_t, mv_img_t, fx_preseg_t, mv_preseg_t], dim=1)
            input_seg = [fx_preseg_t, mv_preseg_t]
            ddf_fwd, ddf_rev = model(input_cat, input_seg)
            ddf = (ddf_fwd - ddf_rev) / 2.0

        print(f"  DDF range: [{ddf.min():.4f}, {ddf.max():.4f}]")

        # DSC
        wp_prostate = warp3d(mv_mask_t, ddf)
        dsc_val = dice_score(wp_prostate[0, 0].cpu().numpy(), fx_mask_t[0, 0].cpu().numpy())
        dscs.append(dsc_val)
        print(f"  DSC: {dsc_val:.4f}")

        # ====== CENTROID TRE (SAMmorph paper metric) ======
        case_centroid_tres = []
        mr_labels_tensor = torch.FloatTensor(mr_labels_padded).unsqueeze(0).cuda()

        for ch in range(6):
            mv_ch = mr_labels_tensor[:, ch:ch+1, :, :, :]
            fx_ch_np = us_labels_padded[ch]

            if mv_ch.sum() < 10 or fx_ch_np.sum() < 10:
                break  # SAMmorph breaks on first empty channel

            wp_ch = warp3d(mv_ch, ddf)
            wp_ch_np = wp_ch[0, 0].detach().cpu().numpy()

            c_fx = compute_centroid_np(fx_ch_np)
            c_wp = compute_centroid_np(wp_ch_np)

            if c_fx is not None and c_wp is not None:
                dist = np.linalg.norm(c_fx - c_wp) * SPACING_MM
                case_centroid_tres.append(dist)
                centroid_per_ch[ch].append(dist)
                print(f"    ch{ch} ({ch_names[ch]}): centroid TRE = {dist:.2f}mm")

        if case_centroid_tres:
            case_centroid_mean = np.mean(case_centroid_tres)
            centroid_tres.append(case_centroid_mean)
            print(f"  => Centroid TRE (mean of {len(case_centroid_tres)} channels): {case_centroid_mean:.2f}mm")

        # ====== POINT-LANDMARK TRE (our metric) ======
        lm = extract_landmarks_from_raw_labels(mr_labels, us_labels)
        lm_mr, lm_us = lm["mr"], lm["us"]

        case_point_tres = []
        for lm_name in ["apex", "base", "lesion", "urethra"]:
            if lm_name not in lm_mr or lm_name not in lm_us:
                continue
            mr_vox = lm_mr[lm_name] + MR_PAD_OFFSET
            us_vox = lm_us[lm_name] + US_PAD_OFFSET
            warped = warp_landmark_blob(ddf, mr_vox, PADDED_SHAPE, sigma=2.0)
            if warped is None:
                continue
            tre = np.linalg.norm((warped - us_vox) * SPACING_MM)
            case_point_tres.append(tre)
            point_per_lm[lm_name].append(tre)
            print(f"    {lm_name}: point TRE = {tre:.2f}mm")

        if case_point_tres:
            case_point_mean = np.mean(case_point_tres)
            point_tres.append(case_point_mean)
            print(f"  => Point TRE (mean of {len(case_point_tres)} landmarks): {case_point_mean:.2f}mm")

        del fx_img_t, mv_img_t, fx_preseg_t, mv_preseg_t, fx_mask_t, mv_mask_t
        del ddf, ddf_fwd, ddf_rev, mr_labels_tensor, wp_prostate
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: SAMmorph on mu-RegPro VAL SET (8 cases)")
    print("=" * 70)

    print(f"\n  Centroid TRE (SAMmorph paper metric): {np.mean(centroid_tres):.2f} +/- {np.std(centroid_tres):.2f} mm")
    print(f"  Point-Landmark TRE (our metric):      {np.mean(point_tres):.2f} +/- {np.std(point_tres):.2f} mm")
    print(f"  DSC (prostate):                        {np.mean(dscs):.4f} +/- {np.std(dscs):.4f}")

    print(f"\n  Comparison:")
    print(f"    Paper claims: 6.06mm TRE")
    print(f"    Val centroid TRE: {np.mean(centroid_tres):.2f}mm")
    print(f"    Test centroid TRE: 11.46mm (from previous eval)")
    print(f"    Ratio (test/val): {11.46 / np.mean(centroid_tres):.2f}x" if np.mean(centroid_tres) > 0 else "    N/A")

    print(f"\n  Per-channel centroid TRE:")
    for ch in range(6):
        if centroid_per_ch[ch]:
            print(f"    ch{ch} ({ch_names[ch]}): {np.mean(centroid_per_ch[ch]):.2f} +/- {np.std(centroid_per_ch[ch]):.2f}mm (n={len(centroid_per_ch[ch])})")

    print(f"\n  Per-landmark point TRE:")
    for lm_name in ["apex", "base", "lesion", "urethra"]:
        if point_per_lm[lm_name]:
            print(f"    {lm_name}: {np.mean(point_per_lm[lm_name]):.2f} +/- {np.std(point_per_lm[lm_name]):.2f}mm (n={len(point_per_lm[lm_name])})")

    print(f"\n  Per-case centroid TRE: {['%.2f' % t for t in centroid_tres]}")
    print(f"  Per-case point TRE:    {['%.2f' % t for t in point_tres]}")
    print(f"  Per-case DSC:          {['%.4f' % d for d in dscs]}")
    print("=" * 70)


if __name__ == "__main__":
    main()
