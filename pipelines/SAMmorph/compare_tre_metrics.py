#!/usr/bin/env python
"""
Compare two TRE metrics on SAMmorph test set:
  1. SAMmorph-style: centroid of warped label mask vs fixed label mask
  2. Our-style: point landmark (apex/base from prostate extremes, lesion/urethra centroids)

This script proves the metric discrepancy between papers.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from pathlib import Path
from glob import glob
from scipy.ndimage import center_of_mass

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
SAMMORPH_ROOT = PROJECT_ROOT / "pipelines" / "SAMmorph"
HOLDOUT_ROOT = PROJECT_ROOT / "data" / "raw_images_dataset" / "holdout"
sys.path.insert(0, str(SAMMORPH_ROOT))

SPACING_MM = 0.8
MR_PAD = ((0, 0), (4, 4), (0, 0), (0, 0))
US_PAD = ((0, 0), (23, 24), (5, 5), (20, 20))
MR_PAD_OFFSET = np.array([4, 0, 0], dtype=np.float64)
US_PAD_OFFSET = np.array([23, 5, 20], dtype=np.float64)
PADDED_SHAPE = (128, 128, 128)

# For 6-channel padding (add channel dim padding)
MR_PAD_6CH = ((0, 0), (4, 4), (0, 0), (0, 0))  # (ch, h, w, d) after transpose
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
    """Compute centroid of binary mask, return (h, w, d) or None."""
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


def extract_landmarks_from_raw_labels(mr_labels, us_labels):
    """Extract point landmarks: apex/base from prostate Z-extremes, lesion/urethra from centroids."""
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
    print("METRIC COMPARISON: SAMmorph-style centroid TRE vs Point-landmark TRE")
    print("=" * 70)

    # Load SAMmorph model
    ckpt_path = SAMMORPH_ROOT / "logs/Mureg/segmet_cycle_full/checkpoints/best-epoch-31.pt"
    model = torch.load(str(ckpt_path), map_location="cuda:0", weights_only=False)
    model.eval()
    model.cuda()

    mr_paths = sorted(glob(str(HOLDOUT_ROOT / "mr_images" / "*.nii.gz")))
    print(f"\nTest cases: {len(mr_paths)}")

    # Collect results
    sammorph_tres = []  # per-case centroid-based TRE (SAMmorph style)
    point_tres = []     # per-case point-landmark TRE (our style)

    sammorph_per_ch = {i: [] for i in range(6)}
    point_per_lm = {n: [] for n in ["apex", "base", "lesion", "urethra"]}

    for idx, mr_path in enumerate(mr_paths):
        case_id = Path(mr_path).stem.replace(".nii", "")

        # Load raw data
        mr_img = np.squeeze(nib.load(mr_path).get_fdata())
        us_img = np.squeeze(nib.load(str(HOLDOUT_ROOT / "us_images" / f"{case_id}.nii.gz")).get_fdata())
        mr_labels = nib.load(str(HOLDOUT_ROOT / "mr_labels" / f"{case_id}.nii.gz")).get_fdata()
        us_labels = nib.load(str(HOLDOUT_ROOT / "us_labels" / f"{case_id}.nii.gz")).get_fdata()

        mr_prostate = (mr_labels[..., 0] > 127).astype(np.float32)
        us_prostate = (us_labels[..., 0] > 127).astype(np.float32)

        # Pad images
        mr_data = np.pad(mr_img[None, ...], MR_PAD, mode="constant")
        us_data = np.pad(us_img[None, ...], US_PAD, mode="constant")
        mr_mask = np.pad(mr_prostate[None, ...], MR_PAD, mode="constant")
        us_mask = np.pad(us_prostate[None, ...], US_PAD, mode="constant")

        # Pad 6-channel labels for centroid-based eval
        # mr_labels: (H, W, D, 6) → transpose to (6, H, W, D) → pad
        mr_labels_t = np.transpose(mr_labels, (3, 0, 1, 2))  # (6, 120, 128, 128)
        us_labels_t = np.transpose(us_labels, (3, 0, 1, 2))  # (6, 81, 118, 88)
        mr_labels_padded = np.pad(mr_labels_t, MR_PAD_6CH, mode="constant")
        us_labels_padded = np.pad(us_labels_t, US_PAD_6CH, mode="constant")

        # To tensors
        fx_img_t = torch.FloatTensor(us_data).unsqueeze(0).cuda()
        mv_img_t = torch.FloatTensor(mr_data).unsqueeze(0).cuda()
        fx_mask_t = torch.FloatTensor(us_mask).unsqueeze(0).cuda()
        mv_mask_t = torch.FloatTensor(mr_mask).unsqueeze(0).cuda()

        # Run SAMmorph inference
        with torch.no_grad():
            input_tensors = [fx_img_t, mv_img_t, fx_mask_t, mv_mask_t]
            input_cat = torch.cat(input_tensors, dim=1)
            input_seg = [fx_mask_t, mv_mask_t]
            ddf_fwd, ddf_rev = model(input_cat, input_seg)
            ddf = (ddf_fwd - ddf_rev) / 2.0

        # ====== METHOD 1: SAMmorph-style centroid TRE ======
        case_centroid_tres = []
        mr_labels_t_tensor = torch.FloatTensor(mr_labels_padded).unsqueeze(0).cuda()
        us_labels_padded_np = us_labels_padded  # (6, 128, 128, 128)

        for ch in range(6):
            # Get channel masks
            mv_ch = mr_labels_t_tensor[:, ch:ch+1, :, :, :]
            fx_ch_np = us_labels_padded[ch]

            # Check if both have content
            if mv_ch.sum() < 10 or fx_ch_np.sum() < 10:
                break  # SAMmorph breaks on first empty channel!

            # Warp MR mask with DDF
            wp_ch = warp3d(mv_ch, ddf)
            wp_ch_np = wp_ch[0, 0].detach().cpu().numpy()

            # Compute centroids
            c_fx = compute_centroid_np(fx_ch_np)
            c_wp = compute_centroid_np(wp_ch_np)

            if c_fx is not None and c_wp is not None:
                dist = np.linalg.norm(c_fx - c_wp) * SPACING_MM
                case_centroid_tres.append(dist)
                sammorph_per_ch[ch].append(dist)

        if case_centroid_tres:
            case_centroid_mean = np.mean(case_centroid_tres)
            sammorph_tres.append(case_centroid_mean)

        # ====== METHOD 2: Our point-landmark TRE ======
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

        if case_point_tres:
            case_point_mean = np.mean(case_point_tres)
            point_tres.append(case_point_mean)

        n_ch = len(case_centroid_tres) if case_centroid_tres else 0
        print(f"  [{case_id}] Centroid({n_ch}ch)={case_centroid_mean:.2f}mm  Point={case_point_mean:.2f}mm")

        del fx_img_t, mv_img_t, fx_mask_t, mv_mask_t, ddf, ddf_fwd, ddf_rev
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY (SAMmorph on test set)")
    print("=" * 70)
    print(f"\n  SAMmorph-style Centroid TRE: {np.mean(sammorph_tres):.2f} +/- {np.std(sammorph_tres):.2f} mm")
    print(f"  Our Point-Landmark TRE:      {np.mean(point_tres):.2f} +/- {np.std(point_tres):.2f} mm")
    print(f"\n  Ratio: {np.mean(point_tres)/np.mean(sammorph_tres):.2f}x")

    print(f"\n  Per-channel Centroid TRE (SAMmorph style):")
    ch_names = ["prostate", "lesion", "ch2", "urethra", "ch4", "ch5"]
    for ch in range(6):
        if sammorph_per_ch[ch]:
            print(f"    ch{ch} ({ch_names[ch]}): {np.mean(sammorph_per_ch[ch]):.2f} +/- {np.std(sammorph_per_ch[ch]):.2f} mm (n={len(sammorph_per_ch[ch])})")

    print(f"\n  Per-landmark Point TRE (our style):")
    for lm_name in ["apex", "base", "lesion", "urethra"]:
        if point_per_lm[lm_name]:
            print(f"    {lm_name}: {np.mean(point_per_lm[lm_name]):.2f} +/- {np.std(point_per_lm[lm_name]):.2f} mm (n={len(point_per_lm[lm_name])})")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
