#!/usr/bin/env python
"""
SAMmorph baseline evaluation: point-landmark TRE + prostate DSC
on the mu-RegPro val set (8 cases).

Usage:
    conda run -n mic python pipelines/SAMmorph/eval_tre.py

The script:
  1. Loads the SAMmorph best checkpoint (SegmetModel_Cycle, segmet_idea=3, cycle).
  2. For each val case, loads raw mu-RegPro data in SAMmorph format
     (padded to 128x128x128).
  3. Runs inference to get the DDF (pulling convention, fixed=US, moving=MR).
  4. Warps MR point landmarks through the DDF via Gaussian-blob centroid method.
  5. Computes TRE vs US landmarks in physical mm (0.8 mm isotropic spacing).
  6. Also computes prostate DSC using label channel 0.
"""

import sys
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from pathlib import Path
from glob import glob
from scipy.ndimage import center_of_mass

# ── paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
SAMMORPH_ROOT = PROJECT_ROOT / "pipelines" / "SAMmorph"
DATA_ROOT = SAMMORPH_ROOT / "mureg_data"
CKPT_PATH = SAMMORPH_ROOT / "logs" / "Mureg" / "segmet_cycle_full" / "checkpoints" / "best-epoch-31.pt"
ORIG_LANDMARKS_PATH = PROJECT_ROOT / "data" / "landmarks" / "uregpro_landmarks.json"
CROP_IMG_VAL = PROJECT_ROOT / "data" / "crop_img" / "uRegPro" / "val"

# mu-RegPro raw data uses 0.8 mm isotropic spacing
SPACING_MM = 0.8

# Padding applied by SAMmorph's __expansion_v2__
# US: (81,118,88) -> pad ((0,0),(23,24),(5,5),(20,20)) -> (1,128,128,128)
# MR: (120,128,128) -> pad ((0,0),(4,4),(0,0),(0,0)) -> (1,128,128,128)
US_PAD = ((0, 0), (23, 24), (5, 5), (20, 20))   # (batch_dim, h, w, d)
MR_PAD = ((0, 0), (4, 4), (0, 0), (0, 0))

# Padding offsets for landmark conversion (raw voxel -> padded voxel)
MR_PAD_OFFSET = np.array([4, 0, 0], dtype=np.float64)
US_PAD_OFFSET = np.array([23, 5, 20], dtype=np.float64)

PADDED_SHAPE = (128, 128, 128)


# ── helpers ────────────────────────────────────────────────────────────────

def get_reference_grid3d(shape):
    """Return reference grid in [-1, 1] normalised coords, shape [1, 3, H, W, D]."""
    mesh = [torch.linspace(-1, 1, s) for s in shape]
    grid = torch.stack(torch.meshgrid(*mesh, indexing="ij"))  # [3, H, W, D]
    return grid.unsqueeze(0).float().cuda()  # [1, 3, H, W, D]


def warp3d(img, ddf):
    """Warp img with DDF using SAMmorph convention (pulling, align_corners=False)."""
    grid = get_reference_grid3d(img.shape[-3:])
    new_grid = grid + ddf  # [B, 3, H, W, D]
    new_grid = new_grid.permute(0, 2, 3, 4, 1)  # [B, H, W, D, 3]
    new_grid = new_grid[..., [2, 1, 0]]  # reverse for grid_sample (x,y,z -> z,y,x)
    return F.grid_sample(img, new_grid, mode="bilinear", align_corners=False)


def dice_score(pred, target):
    """Binary Dice score between two numpy arrays."""
    pred_b = (pred > 0.5).astype(np.float32)
    tgt_b = (target > 0.5).astype(np.float32)
    intersection = (pred_b * tgt_b).sum()
    if pred_b.sum() + tgt_b.sum() == 0:
        return 1.0
    return 2.0 * intersection / (pred_b.sum() + tgt_b.sum())


def make_gaussian_blob(shape, center_voxel, sigma=2.0):
    """Create a 3-D Gaussian blob centred at `center_voxel` (float coords)."""
    coords = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float64)
    diff = coords - np.array(center_voxel)[:, None, None, None]
    blob = np.exp(-0.5 * np.sum(diff ** 2, axis=0) / sigma ** 2)
    return blob.astype(np.float32)


def warp_landmark_blob(ddf_tensor, lm_voxel_padded, padded_shape, sigma=2.0):
    """Warp a Gaussian blob at `lm_voxel_padded` through `ddf_tensor`.

    Returns the centroid of the warped blob in voxel coordinates (padded space).
    """
    blob = make_gaussian_blob(padded_shape, lm_voxel_padded, sigma=sigma)
    blob_t = torch.from_numpy(blob).unsqueeze(0).unsqueeze(0).float().cuda()
    warped = warp3d(blob_t, ddf_tensor)
    warped_np = warped[0, 0].detach().cpu().numpy()
    # Threshold to avoid centroid drift from noise
    warped_np[warped_np < 0.01 * warped_np.max()] = 0
    if warped_np.sum() < 1e-8:
        return None
    centroid = np.array(center_of_mass(warped_np))
    return centroid


def load_original_landmarks(json_path):
    """Load original mu-RegPro landmarks (voxel coords in raw data space).

    Returns dict: case_id -> {
        'mr': {'apex': [h,w,d], 'base': ..., 'lesion': ..., 'urethra': ...},
        'us': {'apex': [h,w,d], ...},
    }
    """
    with open(json_path) as f:
        data = json.load(f)
    lm_list = data["landmarks"]
    out = {}
    for item in lm_list:
        cid = item["case_id"]
        mr = {}
        us = {}
        mr_lm = item["mr_landmarks"]
        us_lm = item["us_landmarks"]
        for key in ["apex", "base"]:
            if key in mr_lm:
                mr[key] = np.array(mr_lm[key]["voxel_coord"], dtype=np.float64)
            if key in us_lm:
                us[key] = np.array(us_lm[key]["voxel_coord"], dtype=np.float64)
        # lesion
        if "lesion_centroids" in mr_lm and len(mr_lm["lesion_centroids"]) > 0:
            mr["lesion"] = np.array(mr_lm["lesion_centroids"][0]["voxel_coord"], dtype=np.float64)
        if "lesion_centroids" in us_lm and len(us_lm["lesion_centroids"]) > 0:
            us["lesion"] = np.array(us_lm["lesion_centroids"][0]["voxel_coord"], dtype=np.float64)
        # urethra
        if "urethra_centroids" in mr_lm and len(mr_lm["urethra_centroids"]) > 0:
            mr["urethra"] = np.array(mr_lm["urethra_centroids"][0]["voxel_coord"], dtype=np.float64)
        if "urethra_centroids" in us_lm and len(us_lm["urethra_centroids"]) > 0:
            us["urethra"] = np.array(us_lm["urethra_centroids"][0]["voxel_coord"], dtype=np.float64)
        out[cid] = {"mr": mr, "us": us}
    return out


# ── main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("SAMmorph TRE + DSC Evaluation on mu-RegPro val (8 cases)")
    print("=" * 60)

    # ── load checkpoint ───────────────────────────────────────────
    assert CKPT_PATH.exists(), f"Checkpoint not found: {CKPT_PATH}"
    print(f"\nLoading checkpoint: {CKPT_PATH}")
    model = torch.load(str(CKPT_PATH), map_location="cuda:0", weights_only=False)
    model.eval()
    model.cuda()
    print(f"Model type: {type(model).__name__}")

    # ── load original landmarks ───────────────────────────────────
    all_landmarks = load_original_landmarks(ORIG_LANDMARKS_PATH)

    # ── list val cases ────────────────────────────────────────────
    val_mr_paths = sorted(glob(str(DATA_ROOT / "val" / "mr_images" / "*.nii.gz")))
    val_us_paths = sorted(glob(str(DATA_ROOT / "val" / "us_images" / "*.nii.gz")))
    val_mr_label_paths = sorted(glob(str(DATA_ROOT / "val" / "mr_labels" / "*.nii.gz")))
    val_us_label_paths = sorted(glob(str(DATA_ROOT / "val" / "us_labels" / "*.nii.gz")))
    seg_mr_paths = sorted(glob(str(DATA_ROOT / "SegData" / "mr_labels" / "*.nii.gz")))
    seg_us_paths = sorted(glob(str(DATA_ROOT / "SegData" / "us_labels" / "*.nii.gz")))

    assert len(val_mr_paths) == 8, f"Expected 8 val MR images, got {len(val_mr_paths)}"

    # Build SegData lookup by case_id
    seg_mr_map = {Path(p).stem.replace(".nii", ""): p for p in seg_mr_paths}
    seg_us_map = {Path(p).stem.replace(".nii", ""): p for p in seg_us_paths}

    # ── per-case evaluation ───────────────────────────────────────
    case_tres = []
    case_tres_pre = []
    case_dscs = []
    case_dscs_pre = []
    all_lm_tre = []
    all_lm_tre_pre = []

    for i in range(len(val_mr_paths)):
        case_id = Path(val_mr_paths[i]).stem.replace(".nii", "")
        print(f"\n{'─'*50}")
        print(f"Case {i+1}/8: {case_id}")

        # ── load images ──────────────────────────────────────────
        mr_img = np.squeeze(nib.load(val_mr_paths[i]).get_fdata())  # (120, 128, 128)
        us_img = np.squeeze(nib.load(val_us_paths[i]).get_fdata())  # (81, 118, 88)
        mr_labels = nib.load(val_mr_label_paths[i]).get_fdata()      # (120, 128, 128, 6)
        us_labels = nib.load(val_us_label_paths[i]).get_fdata()      # (81, 118, 88, 6)

        # ── load preSeg (SegData) ────────────────────────────────
        mr_preseg = nib.load(seg_mr_map[case_id]).get_fdata()  # (120, 128, 128, 6)
        us_preseg = nib.load(seg_us_map[case_id]).get_fdata()  # (81, 118, 88, 6)

        # Add batch dim: [1, H, W, D]
        mr_data = mr_img[None, ...]
        us_data = us_img[None, ...]
        mr_ldmks = np.stack(np.transpose(mr_labels, (3, 0, 1, 2)))  # (6, 120, 128, 128)
        us_ldmks = np.stack(np.transpose(us_labels, (3, 0, 1, 2)))  # (6, 81, 118, 88)
        mr_preseg_arr = np.stack(np.transpose(mr_preseg, (3, 0, 1, 2)))  # (6, 120, 128, 128)
        us_preseg_arr = np.stack(np.transpose(us_preseg, (3, 0, 1, 2)))  # (6, 81, 118, 88)

        # ── pad to (128, 128, 128) ───────────────────────────────
        us_data = np.pad(us_data, US_PAD, mode="constant", constant_values=0)
        us_ldmks = np.pad(us_ldmks, US_PAD, mode="constant", constant_values=0)
        us_preseg_arr = np.pad(us_preseg_arr, US_PAD, mode="constant", constant_values=0)
        mr_data = np.pad(mr_data, MR_PAD, mode="constant", constant_values=0)
        mr_ldmks = np.pad(mr_ldmks, MR_PAD, mode="constant", constant_values=0)
        mr_preseg_arr = np.pad(mr_preseg_arr, MR_PAD, mode="constant", constant_values=0)

        # ── to tensors ───────────────────────────────────────────
        # reg_direction=2: fixed=US, moving=MR
        fx_img = torch.FloatTensor(us_data).unsqueeze(0).cuda()   # [1, 1, 128, 128, 128]
        mv_img = torch.FloatTensor(mr_data).unsqueeze(0).cuda()   # [1, 1, 128, 128, 128]
        fx_preseg = torch.FloatTensor(us_preseg_arr).unsqueeze(0).cuda()  # [1, 6, 128, 128, 128]
        mv_preseg = torch.FloatTensor(mr_preseg_arr).unsqueeze(0).cuda()  # [1, 6, 128, 128, 128]
        fx_ldmks_t = torch.FloatTensor(us_ldmks).unsqueeze(0).cuda()  # [1, 6, 128, 128, 128]
        mv_ldmks_t = torch.FloatTensor(mr_ldmks).unsqueeze(0).cuda()  # [1, 6, 128, 128, 128]

        # ── run inference ────────────────────────────────────────
        # segmet_idea=3: input = [fx_img, mv_img, fx_preSeg, mv_preSeg] concatenated
        with torch.no_grad():
            input_tensors = [fx_img, mv_img, fx_preseg, mv_preseg]
            input_cat = torch.cat(input_tensors, dim=1)  # [1, 4, 128, 128, 128] for idea=3 -> actually 1+1+6+6=14 channels...

        # Wait - segmet_idea=3 means 4 tensors, but they are: fx_img(1ch), mv_img(1ch), fx_seg(6ch?), mv_seg(6ch?)
        # Let me check: in get_input_segmet, it returns fx_img, mv_img, fx_ldmks, mv_ldmks, fx_preSeg, mv_preSeg
        # In forward(): input_data = [fx_img, mv_img, fx_preSeg, mv_preSeg]  (from evaluation_segmet line 556)
        # segmet_idea == 3: input_tensors = [input_data[0], input_data[1], input_data[2], input_data[3]]
        # = [fx_img(1ch), mv_img(1ch), fx_preSeg, mv_preSeg]
        # But DownsampleBlock inc=4 for idea=3, so 4 channels total
        # fx_preSeg should be 1 channel (prostate mask only?)

        # Re-check: preSeg is loaded with __get_preSeg__ which loads all channels
        # But the network input channels for idea=3 is inc=4 (from Segmet.py line 20)
        # 4 channels = fx_img(1) + mv_img(1) + fx_preSeg(1) + mv_preSeg(1)
        # So preSeg must be single channel. Let me use just the prostate channel (idx 0).

        # Use prostate channel only for preSeg input
        fx_preseg_1ch = fx_preseg[:, 0:1, :, :, :]  # [1, 1, 128, 128, 128]
        mv_preseg_1ch = mv_preseg[:, 0:1, :, :, :]  # [1, 1, 128, 128, 128]

        with torch.no_grad():
            # segmet_idea=3: concat [fx_img, mv_img, fx_preSeg, mv_preSeg] => 4 channels
            input_tensors = [fx_img, mv_img, fx_preseg_1ch, mv_preseg_1ch]
            input_seg = [fx_preseg_1ch, mv_preseg_1ch]

            # model.forward expects (x, x_seg) where x is the concatenated input
            input_cat = torch.cat(input_tensors, dim=1)  # [1, 4, 128, 128, 128]
            ddf_fwd, ddf_rev = model(input_cat, input_seg)

            # Cycle consistency: average forward and negated reverse
            ddf = (ddf_fwd - ddf_rev) / 2.0  # [1, 3, 128, 128, 128]

        print(f"  DDF shape: {ddf.shape}, range: [{ddf.min():.4f}, {ddf.max():.4f}]")

        # ── DSC: warp MR prostate mask to US space ───────────────
        mv_prostate = mv_ldmks_t[:, 0:1, :, :, :]  # MR prostate mask
        fx_prostate = fx_ldmks_t[:, 0:1, :, :, :]  # US prostate mask
        wp_prostate = warp3d(mv_prostate, ddf)

        dsc_val = dice_score(
            wp_prostate[0, 0].cpu().numpy(),
            fx_prostate[0, 0].cpu().numpy(),
        )
        # Pre-registration DSC
        dsc_pre = dice_score(
            mv_prostate[0, 0].cpu().numpy(),
            fx_prostate[0, 0].cpu().numpy(),
        )
        case_dscs.append(dsc_val)
        case_dscs_pre.append(dsc_pre)
        print(f"  DSC: {dsc_val:.4f}  (pre-reg: {dsc_pre:.4f})")

        # ── Jacobian determinant ─────────────────────────────────
        ddf_np = ddf[0].detach().cpu().numpy()  # [3, 128, 128, 128]
        # Compute fraction of negative Jacobian determinant
        jac_d0 = np.gradient(ddf_np[0], axis=0) + 1
        jac_d1 = np.gradient(ddf_np[0], axis=1)
        jac_d2 = np.gradient(ddf_np[0], axis=2)
        jac_d3 = np.gradient(ddf_np[1], axis=0)
        jac_d4 = np.gradient(ddf_np[1], axis=1) + 1
        jac_d5 = np.gradient(ddf_np[1], axis=2)
        jac_d6 = np.gradient(ddf_np[2], axis=0)
        jac_d7 = np.gradient(ddf_np[2], axis=1)
        jac_d8 = np.gradient(ddf_np[2], axis=2) + 1

        # Note: the DDF is in normalised space, but gradient-based Jacobian
        # gives a qualitative measure of folding
        jac_det = (jac_d0 * (jac_d4 * jac_d8 - jac_d5 * jac_d7)
                   - jac_d1 * (jac_d3 * jac_d8 - jac_d5 * jac_d6)
                   + jac_d2 * (jac_d3 * jac_d7 - jac_d4 * jac_d6))
        neg_jac_pct = (jac_det < 0).sum() / jac_det.size * 100
        print(f"  |J|<0: {neg_jac_pct:.2f}%")

        # ── TRE: point landmarks ─────────────────────────────────
        if case_id not in all_landmarks:
            print(f"  WARNING: no landmarks for {case_id}, skipping TRE")
            continue

        lm_data = all_landmarks[case_id]
        lm_mr = lm_data["mr"]
        lm_us = lm_data["us"]

        per_case_tre = []
        per_case_tre_pre = []

        for lm_name in ["apex", "base", "lesion", "urethra"]:
            if lm_name not in lm_mr or lm_name not in lm_us:
                continue

            # Raw voxel coords -> padded voxel coords
            mr_vox = lm_mr[lm_name] + MR_PAD_OFFSET  # in padded MR space
            us_vox = lm_us[lm_name] + US_PAD_OFFSET  # in padded US space

            # Pre-registration TRE (MR padded vs US padded, in mm)
            tre_pre = np.linalg.norm((mr_vox - us_vox) * SPACING_MM)
            per_case_tre_pre.append(tre_pre)
            all_lm_tre_pre.append(tre_pre)

            # Warp MR landmark through DDF using Gaussian blob method
            warped_centroid = warp_landmark_blob(ddf, mr_vox, PADDED_SHAPE, sigma=2.0)
            if warped_centroid is None:
                print(f"    {lm_name}: blob warping failed (zero result)")
                continue

            tre = np.linalg.norm((warped_centroid - us_vox) * SPACING_MM)
            per_case_tre.append(tre)
            all_lm_tre.append(tre)

            print(f"    {lm_name}: TRE={tre:.2f}mm  (pre-reg={tre_pre:.2f}mm)")

        if per_case_tre:
            mean_tre = np.mean(per_case_tre)
            mean_tre_pre = np.mean(per_case_tre_pre)
            case_tres.append(mean_tre)
            case_tres_pre.append(mean_tre_pre)
            print(f"  Case mean TRE: {mean_tre:.2f}mm  (pre-reg: {mean_tre_pre:.2f}mm)")

        # Free GPU memory
        del fx_img, mv_img, fx_preseg, mv_preseg, fx_preseg_1ch, mv_preseg_1ch
        del ddf_fwd, ddf_rev, ddf, fx_ldmks_t, mv_ldmks_t, wp_prostate
        torch.cuda.empty_cache()

    # ── summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY: SAMmorph on mu-RegPro val (8 cases)")
    print("=" * 60)

    if case_tres:
        print(f"\n  TRE (per-case mean):")
        print(f"    Mean: {np.mean(case_tres):.2f} +/- {np.std(case_tres):.2f} mm")
        print(f"    Pre-reg: {np.mean(case_tres_pre):.2f} +/- {np.std(case_tres_pre):.2f} mm")

    if all_lm_tre:
        print(f"\n  TRE (all landmarks pooled):")
        print(f"    Mean: {np.mean(all_lm_tre):.2f} +/- {np.std(all_lm_tre):.2f} mm")
        print(f"    Median: {np.median(all_lm_tre):.2f} mm")
        print(f"    Pre-reg: {np.mean(all_lm_tre_pre):.2f} +/- {np.std(all_lm_tre_pre):.2f} mm")

    if case_dscs:
        print(f"\n  DSC (prostate):")
        print(f"    Mean: {np.mean(case_dscs):.4f} +/- {np.std(case_dscs):.4f}")
        print(f"    Pre-reg: {np.mean(case_dscs_pre):.4f} +/- {np.std(case_dscs_pre):.4f}")

    print(f"\n  Per-case TRE: {['%.2f' % t for t in case_tres]}")
    print(f"  Per-case DSC: {['%.4f' % d for d in case_dscs]}")
    print("=" * 60)


if __name__ == "__main__":
    main()
