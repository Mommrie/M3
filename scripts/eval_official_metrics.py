#!/usr/bin/env python
"""
eval_official_metrics.py
========================
Compute ALL official μ-RegPro challenge metrics for our pipeline.

Official metrics (from github.com/muregpro/Baseline-Networks):
  DSC    - Dice Similarity Coefficient (prostate, ch0 only)
  RDSC   - Robustness of DSC (68% highest-DSC cases)
  TRE    - Target Registration Error: per-case RMS of per-label centroid L1/3 MAE (voxels)
  RTRE   - Robustness of TRE (68% lowest-TRE cases)
  RTs    - Robustness over Targets (per-case: 68% lowest-error labels → RMS)
  HD95   - 95th Percentile Hausdorff Distance (prostate surface, voxels)
  Score  - Combined: 0.2*DSC + 0.1*RDSC + 0.3*(1-TRE') + 0.1*(1-RTRE') + 0.1*(1-RTs') + 0.2*(1-HD95')
            where *' denotes normalised by pre-registration value.

Also reports our point-landmark TRE (L2*spacing mm) for comparison.

Usage:
    conda run -n mic python scripts/eval_official_metrics.py --split test
    conda run -n mic python scripts/eval_official_metrics.py --split val
    conda run -n mic python scripts/eval_official_metrics.py --split test --with_io
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from scipy.ndimage import center_of_mass, zoom, shift as scipy_shift
from scipy.spatial.distance import directed_hausdorff

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
sys.path.insert(0, str(PROJECT_ROOT))

from models.module_3_reg import (
    build_reg_net, warp_image, warp_label, warp_points, SPACING,
)
from models.module_3_reg.instance_optimize import build_instance_optimizer
from models.module_2_feature import build_landmark_predictor, URegProModule2Dataset
from models.module_2_feature.visual_prompting import RigidAligner

# ── Constants ─────────────────────────────────────────────────────────
RAW_ROOT = PROJECT_ROOT / "data" / "raw_images_dataset"
CROP_IMG_ROOT = PROJECT_ROOT / "data" / "crop_img" / "uRegPro"
UNIFIED_ROOT = PROJECT_ROOT / "data" / "unified" / "uRegPro"
TARGET_SHAPE = (128, 128, 64)
RAW_SPACING = 0.8   # mm, isotropic (official data spacing)
CH_NAMES = ["prostate", "lesion", "zonal", "urethra", "ch4", "ch5"]
LM_NAMES = ["apex", "base", "lesion", "urethra"]

M2_CKPT = PROJECT_ROOT / "checkpoints" / "module2_s28_corrvol_wing" / "best.pth"
M3_CKPT = PROJECT_ROOT / "checkpoints" / "module3_s33_bidi2" / "best_tre.pth"


# ── Label transform helpers ────────────────────────────────────────────

def resize_volume(data, target_shape, order=0):
    if data.shape == target_shape:
        return data
    factors = [t / s for t, s in zip(target_shape, data.shape)]
    resized = zoom(data, factors, order=order, prefilter=(order > 0))
    if resized.shape != target_shape:
        out = np.zeros(target_shape, dtype=data.dtype)
        sl = tuple(slice(0, min(r, t)) for r, t in zip(resized.shape, target_shape))
        out[sl] = resized[sl]
        resized = out
    return resized


def safe_crop(data, start, size):
    H, W, D = data.shape
    sh, sw, sd = [int(round(s)) for s in start]
    ch, cw, cd = [int(round(s)) for s in size]
    out = np.zeros((ch, cw, cd), dtype=data.dtype)
    src_h0, src_h1 = max(sh, 0), min(sh + ch, H)
    src_w0, src_w1 = max(sw, 0), min(sw + cw, W)
    src_d0, src_d1 = max(sd, 0), min(sd + cd, D)
    dst_h0, dst_w0, dst_d0 = src_h0 - sh, src_w0 - sw, src_d0 - sd
    dh, dw, dd = src_h1 - src_h0, src_w1 - src_w0, src_d1 - src_d0
    if dh > 0 and dw > 0 and dd > 0:
        out[dst_h0:dst_h0+dh, dst_w0:dst_w0+dw, dst_d0:dst_d0+dd] = \
            data[src_h0:src_h1, src_w0:src_w1, src_d0:src_d1]
    return out


def transform_raw_6ch_to_crop_space(raw_labels, meta_unified, meta_crop, is_moving=True):
    """Transform 6-channel raw labels to crop_img space. Returns (H,W,D,6) float32."""
    n_ch = raw_labels.shape[-1]
    crop_start = np.array(meta_crop['crop_start_vox'])
    crop_size = np.array(meta_crop['crop_size_vox'])
    shift_vec = np.array(meta_unified['centroid_alignment']['shift_voxels'])
    result = np.zeros((*TARGET_SHAPE, n_ch), dtype=np.float32)
    for ch in range(n_ch):
        ch_data = (raw_labels[:, :, :, ch] > 127).astype(np.float32)
        if ch_data.sum() < 1:
            continue
        unified = resize_volume(ch_data, TARGET_SHAPE, order=0)
        if is_moving:
            unified = scipy_shift(unified, shift_vec, order=0, mode='constant', cval=0)
        cropped = safe_crop(unified, crop_start, crop_size)
        resized = resize_volume(cropped, TARGET_SHAPE, order=0)
        result[:, :, :, ch] = (resized > 0.5).astype(np.float32)
    return result


# ── Official metric helpers ────────────────────────────────────────────

def compute_centroid(mask):
    """Centroid of binary mask in voxel coordinates. Returns (3,) or None."""
    if mask.sum() < 10:
        return None
    return np.array(center_of_mass(mask > 0.5), dtype=np.float64)


def centroid_mae_vox(c_true, c_pred, crop_spacing, raw_spacing=RAW_SPACING):
    """
    Official μ-RegPro centroid MAE in raw voxel space.
    Converts centroid diff (crop_img voxels) → mm → raw voxels (0.8mm iso),
    then computes L1/3: mean(|dx|, |dy|, |dz|) in raw voxels.
    """
    diff_crop_vox = c_true - c_pred          # in crop_img voxels
    diff_mm = diff_crop_vox * crop_spacing   # in mm (physical)
    diff_raw_vox = diff_mm / raw_spacing     # in raw 0.8mm voxels
    return float(np.mean(np.abs(diff_raw_vox)))   # L1/3


def official_rms(values):
    """RMS of a list of values."""
    return float(np.sqrt(np.mean(np.array(values, dtype=np.float64) ** 2)))


def compute_dsc(mask_true, mask_pred):
    """Dice Similarity Coefficient between two binary masks."""
    t = (mask_true > 0.5)
    p = (mask_pred > 0.5)
    inter = np.logical_and(t, p).sum()
    total = t.sum() + p.sum()
    if total == 0:
        return 1.0
    return float(2.0 * inter / total)


def compute_hd95_vox(mask_true, mask_pred):
    """
    95th percentile Hausdorff Distance in voxel space (no spacing).
    Matches official code: voxelspacing=None.
    Uses boundary points (erosion-based surface extraction).
    """
    t = (mask_true > 0.5).astype(np.uint8)
    p = (mask_pred > 0.5).astype(np.uint8)
    if t.sum() == 0 or p.sum() == 0:
        return 0.0

    # Get boundary voxel coordinates
    from scipy.ndimage import binary_erosion, generate_binary_structure
    struct = generate_binary_structure(3, 1)
    t_border = np.argwhere(t ^ binary_erosion(t, structure=struct))
    p_border = np.argwhere(p ^ binary_erosion(p, structure=struct))

    if len(t_border) == 0 or len(p_border) == 0:
        return 0.0

    # Bidirectional Hausdorff distances
    d1 = directed_hausdorff(t_border, p_border)[0]
    d2 = directed_hausdorff(p_border, t_border)[0]

    # For HD95 we need all pairwise distances: use scipy's cdist more carefully
    # But for efficiency, follow the official approach using distance_transform_edt
    from scipy.ndimage import distance_transform_edt
    dt_t = distance_transform_edt(~(t.astype(bool)))
    dt_p = distance_transform_edt(~(p.astype(bool)))
    sds1 = dt_t[p_border[:, 0], p_border[:, 1], p_border[:, 2]]
    sds2 = dt_p[t_border[:, 0], t_border[:, 1], t_border[:, 2]]
    sds = np.concatenate([sds1, sds2])
    return float(np.percentile(sds, 95))


def compute_official_score(dsc, rdsc, tre_norm, rtre_norm, rts_norm, hd95_norm):
    """
    Official challenge score formula.
    All TRE/HD95 values must be pre-normalized to [0,1] (divided by pre-reg value, clipped).
    """
    return (0.2 * dsc + 0.1 * rdsc +
            0.3 * (1 - tre_norm) + 0.1 * (1 - rtre_norm) +
            0.1 * (1 - rts_norm) + 0.2 * (1 - hd95_norm))


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--with_io", action="store_true")
    parser.add_argument("--posthoc_alpha", type=float, default=0.2)
    parser.add_argument("--io_steps", type=int, default=300)
    parser.add_argument("--io_lr", type=float, default=0.005)
    parser.add_argument("--io_lambda_lm", type=float, default=5.0,
                        help="Weight of landmark loss during IO (0 = image-only)")
    parser.add_argument("--io_lambda_dice", type=float, default=0.0,
                        help="Weight of Dice loss during IO (uses fixed_mask, legitimate input)")
    parser.add_argument("--io_lambda_smooth", type=float, default=0.03,
                        help="Weight of smoothness regularization during IO")
    parser.add_argument("--io_lambda_jac", type=float, default=0.1,
                        help="Weight of Jacobian penalty during IO")
    parser.add_argument("--io_lambda_ncc", type=float, default=1.0,
                        help="Weight of NCC loss during IO")
    parser.add_argument("--io_lambda_mind", type=float, default=2.0,
                        help="Weight of MIND-SSC loss during IO")
    parser.add_argument("--io_lambda_label_dice", type=float, default=0.0,
                        help="Weight of 6-channel label Dice loss during IO (0=disabled)")
    parser.add_argument("--io_lambda_centroid", type=float, default=0.0,
                        help="Weight of differentiable centroid alignment loss during IO (0=disabled)")
    parser.add_argument("--smooth_ddf_sigma", type=float, default=0.0,
                        help="Gaussian sigma for DDF smoothing before warping (0=disabled)")
    parser.add_argument("--blend_ddf_dir", default=None,
                        help="Directory with external DDFs to blend (e.g. DINO-Reg predictions)")
    parser.add_argument("--blend_alpha", type=float, default=0.5,
                        help="Blend weight for OUR DDF: ddf = α*ours + (1-α)*external")
    parser.add_argument("--bilinear_prostate", action="store_true",
                        help="Use bilinear warping for prostate (ch0) → smoother surface for HD95")
    parser.add_argument("--m3_ckpt", default=None,
                        help="Override M3 checkpoint path (default: best_tre.pth)")
    parser.add_argument("--m3_in_channels", type=int, default=4,
                        help="M3 net input channels (4=mov+fix+mov_mask+fix_mask, 3=leak-free no fix_mask, 2=images only)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--landmark_weights", type=float, nargs='+', default=None,
                        help="Per-landmark IO weights, e.g. 1.0 1.0 1.0 0.1")
    parser.add_argument("--blend_before_io", action="store_true",
                        help="Blend external DDF before IO (instead of after)")
    parser.add_argument("--io_grad_clip", type=float, default=0.0,
                        help="Max gradient norm for IO (0=no clipping)")
    parser.add_argument("--io_lm_loss_type", default="geman_mcclure",
                        choices=["l2", "huber", "geman_mcclure", "tukey"])
    parser.add_argument("--io_lm_robust_c", type=float, default=3.0)
    parser.add_argument("--io_multi_res", action="store_true",
                        help="Use multi-resolution IO (coarse+fine)")
    parser.add_argument("--io_coarse_steps", type=int, default=200)
    parser.add_argument("--io_fine_steps", type=int, default=800)
    parser.add_argument("--io_coarse_lr", type=float, default=0.01)
    parser.add_argument("--io_fine_lr", type=float, default=0.005)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--atlas_strategy", default="similar",
                        help="Atlas selection strategy: similar, random, fixed:<case_id>")
    parser.add_argument("--surface_blend", action="store_true",
                        help="Use surface-aware spatial blending (more DINO near surface)")
    parser.add_argument("--surface_blend_width", type=float, default=5.0,
                        help="Transition width in voxels for surface-aware blend")
    parser.add_argument("--surface_blend_alpha", type=float, default=0.2,
                        help="Alpha at surface (lower = more DINO for surface)")
    parser.add_argument("--io_lambda_boundary", type=float, default=0.0,
                        help="Weight of boundary loss during IO (distance-transform-based, targets HD95)")
    parser.add_argument("--mask_postproc", action="store_true",
                        help="Apply morphological post-processing to warped prostate mask (smooth boundary for HD95)")
    parser.add_argument("--mask_postproc_sigma", type=float, default=0.8,
                        help="Gaussian sigma for mask smoothing (voxels)")
    parser.add_argument("--pred_mask_mode", default="none",
                        choices=["none", "dino_warp", "seg_model"],
                        help="Predicted TRUS mask for IO Dice target: none=GT, dino_warp=warp moving_mask with DINO DDF, seg_model=load from pred_mask_dir")
    parser.add_argument("--pred_mask_dir", default=None,
                        help="Directory with predicted TRUS masks (for seg_model mode): {case_id}/pred_fixed_mask.nii.gz")
    parser.add_argument("--pred_moving_mask_dir", default=None,
                        help="Directory with predicted MR masks: {case_id}/pred_moving_mask.nii.gz — replaces GT moving_mask in IO Dice/Boundary source (compliance)")
    parser.add_argument("--pred_moving_labels_dir", default=None,
                        help="Directory with predicted 6ch MR labels: {case_id}.nii.gz (H,W,D,6) — replaces GT mr_labels in IO centroid/label_dice (compliance)")
    parser.add_argument("--io_fine_lambda_lm", type=float, default=None,
                        help="Override LM loss weight in fine phase (multi-res only). Default: same as io_lambda_lm")
    parser.add_argument("--io_fine_lambda_dice", type=float, default=None,
                        help="Override Dice loss weight in fine phase (multi-res only). Default: same as io_lambda_dice")
    parser.add_argument("--io_fine_lambda_boundary", type=float, default=None,
                        help="Override Boundary loss weight in fine phase (multi-res only). Default: same as io_lambda_boundary")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")

    # Determine raw data paths
    if args.split == "test":
        raw_split_dir = RAW_ROOT / "holdout"
    else:
        # train/val raw labels are in data/raw_images/uRegPro/{split}/
        raw_split_dir = PROJECT_ROOT / "data" / "raw_images" / "uRegPro" / args.split

    crop_split_dir = CROP_IMG_ROOT / args.split
    unified_split_dir = UNIFIED_ROOT / args.split

    if args.pred_mask_mode != "none" and (args.io_lambda_dice > 0 or args.io_lambda_boundary > 0):
        print(f"\n  ⚡ Predicted TRUS mask mode: {args.pred_mask_mode}")
        if args.pred_mask_mode == "seg_model" and args.pred_mask_dir:
            print(f"     Loading from: {args.pred_mask_dir}")
    if args.pred_moving_mask_dir and (args.io_lambda_dice > 0 or args.io_lambda_boundary > 0):
        print(f"\n  ⚡ Predicted MR mask (compliance): {args.pred_moving_mask_dir}")

    print("=" * 72)
    print(f"OFFICIAL μ-RegPro METRICS — Split: {args.split.upper()}")
    print(f"  Alpha: {args.posthoc_alpha}, IO: {'yes, ' + str(args.io_steps) + ' steps' if args.with_io else 'no'}")
    print("=" * 72)

    # ── Load M3 ──────────────────────────────────────────────────────
    m3_ckpt_path = Path(args.m3_ckpt) if args.m3_ckpt else M3_CKPT
    print(f"\nLoading M3: {m3_ckpt_path}")
    m3_model = build_reg_net(config={
        'in_channels': args.m3_in_channels, 'num_channel_initial': 32, 'depth': 4,
        'extract_levels': [0, 1, 2, 3, 4], 'use_prior': True, 'mask_fusion': 'concat',
    })
    m3_ckpt = torch.load(str(m3_ckpt_path), map_location=device, weights_only=False)
    m3_model.load_state_dict(m3_ckpt['model'])
    m3_model.to(device).eval()

    # ── Load M2 ──────────────────────────────────────────────────────
    print(f"Loading M2: {M2_CKPT.name}")
    m2_ckpt_data = torch.load(str(M2_CKPT), map_location=device)
    m2_config = m2_ckpt_data.get('config', {})
    m2_model = build_landmark_predictor(config=m2_config).to(device)
    sd = m2_ckpt_data['model']
    model_keys = set(m2_model.state_dict().keys())
    if set(sd.keys()) != model_keys:
        remapped = {}
        for k, v in sd.items():
            nk = k
            if '.ffn.2.' in k and k not in model_keys:
                nk = k.replace('.ffn.2.', '.ffn.3.')
            elif '.ffn.3.' in k and k not in model_keys:
                nk = k.replace('.ffn.3.', '.ffn.2.')
            remapped[nk] = v
        sd = remapped
    m2_model.load_state_dict(sd, strict=False)
    m2_model.eval()

    # ── Similarity map ────────────────────────────────────────────────
    if args.split == "test":
        sim_map_path = PROJECT_ROOT / "data/precomputed/uregpro_atlas_similarity_test_from_train.json"
    elif args.split == "val":
        sim_map_path = PROJECT_ROOT / "data/precomputed/uregpro_atlas_similarity_val_from_train.json"
    else:
        sim_map_path = None

    # ── M2 dataset ────────────────────────────────────────────────────
    m2_dataset = URegProModule2Dataset(
        split=args.split, augment=False, atlas_strategy=args.atlas_strategy,
        similarity_map_path=str(sim_map_path) if sim_map_path and sim_map_path.exists() else None,
    )
    m2_loader = torch.utils.data.DataLoader(m2_dataset, batch_size=1, shuffle=False)

    # ── IO optimizer ──────────────────────────────────────────────────
    io_optimizer = None
    if args.with_io:
        io_optimizer = build_instance_optimizer({
            'io_steps': args.io_steps, 'io_lr': args.io_lr,
            'io_lambda_ncc': args.io_lambda_ncc, 'io_lambda_mind': args.io_lambda_mind,
            'io_lambda_dice': args.io_lambda_dice,
            'io_lambda_smooth': args.io_lambda_smooth,
            'io_lambda_jac': args.io_lambda_jac,
            'io_lambda_lm': args.io_lambda_lm,
            'io_lambda_label_dice': args.io_lambda_label_dice,
            'io_lambda_centroid': args.io_lambda_centroid,
            'io_lambda_boundary': args.io_lambda_boundary,
            'spacing': SPACING, 'io_ncc_win': 9, 'io_verbose': False,
            'io_cosine_lr': True, 'io_lm_loss_type': args.io_lm_loss_type,
            'io_lm_robust_c': args.io_lm_robust_c,
            'io_grad_clip': args.io_grad_clip,
            'landmark_weights': tuple(args.landmark_weights) if getattr(args, 'landmark_weights', None) else None,
        })
        if args.io_multi_res:
            from models.module_3_reg.instance_optimize import MultiResolutionIO
            io_optimizer = MultiResolutionIO(
                coarse_steps=args.io_coarse_steps,
                fine_steps=args.io_fine_steps,
                coarse_scale=2,
                coarse_lr=args.io_coarse_lr,
                fine_lr=args.io_fine_lr,
                lambda_ncc=args.io_lambda_ncc,
                lambda_mind=args.io_lambda_mind,
                lambda_dice=args.io_lambda_dice,
                lambda_smooth=args.io_lambda_smooth,
                lambda_jac=args.io_lambda_jac,
                lambda_lm=args.io_lambda_lm,
                lambda_boundary=args.io_lambda_boundary,
                lm_loss_type=args.io_lm_loss_type,
                lm_robust_c=args.io_lm_robust_c,
                ncc_win=9,
                spacing=SPACING,
                verbose=False,
                cosine_lr=True,
                grad_clip=args.io_grad_clip,
                fine_lambda_lm=args.io_fine_lambda_lm,
                fine_lambda_dice=args.io_fine_lambda_dice,
                fine_lambda_boundary=args.io_fine_lambda_boundary,
                lambda_label_dice=args.io_lambda_label_dice,
                lambda_centroid=args.io_lambda_centroid,
            )

    # ── M2 inference ──────────────────────────────────────────────────
    print("\nRunning Module 2...")
    rigid_aligner = RigidAligner()
    m2_predictions = {}

    for batch in m2_loader:
        new_mri = batch['new_mri'].to(device)
        new_trus = batch['new_trus'].to(device)
        atlas_mri = batch['atlas_mri'].to(device)
        atlas_lm_mri = batch['atlas_lm_mri'].to(device)
        atlas_mask = batch['atlas_mask'].to(device)
        patient_mask = batch['patient_mask'].to(device)
        with torch.no_grad():
            out = m2_model(new_mri, new_trus, atlas_mri, atlas_lm_mri, atlas_mask, patient_mask)
        pred_mri = out['lm_mri'][0].cpu().numpy()
        pred_trus = out['lm_trus'][0].cpu().numpy()
        if args.posthoc_alpha > 0:
            aligned_atlas, _ = rigid_aligner(atlas_lm_mri, atlas_mask, patient_mask)
            aligned_np = aligned_atlas[0].cpu().numpy()
            sp_arr = np.array([0.75, 0.75, 1.25])
            for i in range(pred_mri.shape[0]):
                diff_mm = np.abs((pred_mri[i] - aligned_np[i]) * sp_arr)
                disagree = float(np.sqrt((diff_mm ** 2).sum()))
                alpha_i = args.posthoc_alpha if disagree <= 50 else 0.0
                pred_mri[i] = alpha_i * aligned_np[i] + (1 - alpha_i) * pred_mri[i]
        case_id = batch['case_id'][0]
        m2_predictions[case_id] = {
            'pred_lm_mri': pred_mri,
            'pred_lm_trus': pred_trus,
            'valid_mask': batch['valid_mask'][0].numpy().astype(bool),
        }

    print(f"  M2 done: {len(m2_predictions)} cases")

    # ── Main evaluation loop ──────────────────────────────────────────
    test_cases = sorted([d.name for d in crop_split_dir.iterdir() if d.is_dir()])
    print(f"\nEvaluating {len(test_cases)} cases...\n")

    # Per-case accumulators for official metrics
    all_dscs = []
    all_label_maes = []     # list of list: per-case, per-label L1/3 vox MAE
    all_label_maes_prereg = []  # pre-registration MAEs (for normalisation)
    all_hd95s = []
    all_hd95s_prereg = []

    # Per-case point-landmark TREs
    point_tres = []

    per_case = []

    for idx, case_id in enumerate(test_cases):
        t0 = time.time()
        print(f"[{idx+1:02d}/{len(test_cases)}] {case_id}", end=" ", flush=True)

        case_dir = crop_split_dir / case_id

        # Load metas
        with open(unified_split_dir / case_id / "meta.json") as f:
            meta_unified = json.load(f)
        with open(case_dir / "meta.json") as f:
            meta_crop = json.load(f)
        crop_spacing = np.array(meta_crop['unified_spacing'])  # (0.75, 0.75, 1.25)

        # Load + transform 6-channel labels to crop_img space
        mr_labels_raw = nib.load(str(raw_split_dir / "mr_labels" / f"{case_id}.nii.gz")).get_fdata()
        us_labels_raw = nib.load(str(raw_split_dir / "us_labels" / f"{case_id}.nii.gz")).get_fdata()
        mr_labels_crop = transform_raw_6ch_to_crop_space(
            mr_labels_raw, meta_unified, meta_crop, is_moving=True)
        us_labels_crop = transform_raw_6ch_to_crop_space(
            us_labels_raw, meta_unified, meta_crop, is_moving=False)

        # Load crop_img images for M3
        moving = nib.load(str(case_dir / "moving.nii.gz")).get_fdata(dtype=np.float32)
        fixed = nib.load(str(case_dir / "fixed.nii.gz")).get_fdata(dtype=np.float32)
        moving_mask = nib.load(str(case_dir / "moving_mask.nii.gz")).get_fdata(dtype=np.float32)
        fixed_mask = nib.load(str(case_dir / "fixed_mask.nii.gz")).get_fdata(dtype=np.float32)

        # Z-score normalize images (must match M3 training dataset normalization)
        def _zscore(img):
            s = img.std()
            return (img - img.mean()) / s if s > 1e-6 else img - img.mean()
        moving = _zscore(moving)
        fixed = _zscore(fixed)

        moving_t = torch.from_numpy(moving).unsqueeze(0).unsqueeze(0).to(device)
        fixed_t = torch.from_numpy(fixed).unsqueeze(0).unsqueeze(0).to(device)
        moving_mask_t = torch.from_numpy(moving_mask).unsqueeze(0).unsqueeze(0).to(device)
        fixed_mask_t = torch.from_numpy(fixed_mask).unsqueeze(0).unsqueeze(0).to(device)

        # M3 inference
        with torch.no_grad():
            m3_out = m3_model(moving_t, fixed_t,
                               moving_mask=moving_mask_t, fixed_mask=fixed_mask_t)
        ddf = m3_out['ddf']

        # Pre-IO DDF blending (blend external DDF before IO for better init)
        if args.blend_before_io and args.blend_ddf_dir:
            ext_ddf_path = Path(args.blend_ddf_dir) / case_id / "ddf.npy"
            if ext_ddf_path.exists():
                ext_ddf_np = np.load(str(ext_ddf_path))
                ext_ddf_t = torch.from_numpy(
                    np.transpose(ext_ddf_np, (3, 0, 1, 2))
                ).unsqueeze(0).float().to(device)

                if args.surface_blend:
                    from scipy.ndimage import distance_transform_edt
                    fm_np = fixed_mask  # (H, W, D)
                    dist_in = distance_transform_edt(fm_np > 0.5)
                    dist_out = distance_transform_edt(fm_np <= 0.5)
                    dist_surface = np.minimum(dist_in, dist_out)  # distance from boundary
                    sigma = args.surface_blend_width
                    a_s = args.surface_blend_alpha  # alpha at surface
                    a_i = args.blend_alpha           # alpha in interior
                    weight = np.exp(-dist_surface / sigma)  # 1 at surface, 0 far away
                    alpha_map = a_i + (a_s - a_i) * weight  # a_s near surface, a_i far
                    alpha_map = torch.from_numpy(alpha_map).float().to(device)
                    alpha_map = alpha_map.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W, D)
                    ddf = alpha_map * ddf + (1 - alpha_map) * ext_ddf_t
                else:
                    ddf = args.blend_alpha * ddf + (1 - args.blend_alpha) * ext_ddf_t

        # IO refinement
        if args.with_io and io_optimizer and case_id in m2_predictions:
            m2p = m2_predictions[case_id]
            pred_mri_t = torch.from_numpy(m2p['pred_lm_mri']).unsqueeze(0).float().to(device)
            pred_trus_t = torch.from_numpy(m2p['pred_lm_trus']).unsqueeze(0).float().to(device)
            valid_t = torch.from_numpy(m2p['valid_mask'].astype(np.float32)).unsqueeze(0).to(device)

            # Determine which masks to use for IO Dice/Boundary losses
            # fixed_mask (US mask) = official moving_label = legit test input, use GT
            io_fixed_mask_t = fixed_mask_t
            if args.pred_mask_mode == "dino_warp" and args.blend_ddf_dir:
                dino_ddf_path = Path(args.blend_ddf_dir) / case_id / "ddf.npy"
                if dino_ddf_path.exists():
                    dino_ddf_np = np.load(str(dino_ddf_path))
                    dino_ddf_t = torch.from_numpy(
                        np.transpose(dino_ddf_np, (3, 0, 1, 2))
                    ).unsqueeze(0).float().to(device)
                    pred_fm = warp_image(moving_mask_t, dino_ddf_t)
                    io_fixed_mask_t = (pred_fm > 0.5).float()
            elif args.pred_mask_mode == "seg_model" and args.pred_mask_dir:
                pm_path = Path(args.pred_mask_dir) / case_id / "pred_fixed_mask.nii.gz"
                if pm_path.exists():
                    pm_np = nib.load(str(pm_path)).get_fdata(dtype=np.float32)
                    io_fixed_mask_t = torch.from_numpy(pm_np).unsqueeze(0).unsqueeze(0).to(device)

            # moving_mask (MR mask) = official fixed_label = NOT a test input
            # Must use predicted MR mask for compliance
            io_moving_mask_t = moving_mask_t  # default: GT (only valid for oracle experiments)
            if args.pred_moving_mask_dir:
                pmm_path = Path(args.pred_moving_mask_dir) / case_id / "pred_moving_mask.nii.gz"
                if pmm_path.exists():
                    pmm_np = nib.load(str(pmm_path)).get_fdata(dtype=np.float32)
                    io_moving_mask_t = torch.from_numpy(pmm_np).unsqueeze(0).unsqueeze(0).to(device)

            io_kwargs = dict(
                initial_ddf=ddf, moving=moving_t, fixed=fixed_t,
                moving_mask=io_moving_mask_t, fixed_mask=io_fixed_mask_t,
                lm_mri=pred_mri_t, lm_trus=pred_trus_t, lm_valid=valid_t,
            )
            if args.io_lambda_label_dice > 0 or args.io_lambda_centroid > 0:
                # Use predicted 6ch MR labels if available (compliant), else GT (oracle)
                if args.pred_moving_labels_dir:
                    pml_path = Path(args.pred_moving_labels_dir) / f"{case_id}.nii.gz"
                    if pml_path.exists():
                        pml_np = nib.load(str(pml_path)).get_fdata(dtype=np.float32)
                        pml_np = (pml_np > 0.5).astype(np.float32)
                        mv_lbl_t = torch.from_numpy(
                            np.transpose(pml_np, (3, 0, 1, 2))
                        ).unsqueeze(0).float().to(device)
                    else:
                        print(f"    WARN: no predicted 6ch labels for {case_id}, skip label losses")
                        mv_lbl_t = None
                else:
                    mv_lbl_t = torch.from_numpy(
                        np.transpose(mr_labels_crop, (3, 0, 1, 2))
                    ).unsqueeze(0).float().to(device)
                fx_lbl_t = torch.from_numpy(
                    np.transpose(us_labels_crop, (3, 0, 1, 2))
                ).unsqueeze(0).float().to(device)
                if mv_lbl_t is not None:
                    io_kwargs['moving_labels'] = mv_lbl_t
                    io_kwargs['fixed_labels'] = fx_lbl_t
            io_result = io_optimizer.optimize(**io_kwargs)
            ddf = io_result['ddf']

        # ── Optional DDF blending with external method (post-IO) ────
        if args.blend_ddf_dir and not args.blend_before_io:
            ext_ddf_path = Path(args.blend_ddf_dir) / case_id / "ddf.npy"
            if ext_ddf_path.exists():
                ext_ddf_np = np.load(str(ext_ddf_path))  # (H,W,D,3)
                ext_ddf_t = torch.from_numpy(
                    np.transpose(ext_ddf_np, (3, 0, 1, 2))  # -> (3,H,W,D)
                ).unsqueeze(0).float().to(device)
                ddf = args.blend_alpha * ddf + (1 - args.blend_alpha) * ext_ddf_t

        # ── Optional DDF Gaussian smoothing ───────────────────────
        if args.smooth_ddf_sigma > 0:
            from scipy.ndimage import gaussian_filter
            ddf_np = ddf.detach().cpu().numpy()[0]  # (3, H, W, D)
            for c in range(3):
                ddf_np[c] = gaussian_filter(ddf_np[c], sigma=args.smooth_ddf_sigma)
            ddf = torch.from_numpy(ddf_np).unsqueeze(0).to(device)

        # ── Warp MR labels ─────────────────────────────────────────
        mr_labels_tensor = torch.from_numpy(
            np.transpose(mr_labels_crop, (3, 0, 1, 2))
        ).unsqueeze(0).float().to(device)  # (1, 6, H, W, D)

        warped_labels = []
        for ch in range(6):
            mv_ch = mr_labels_tensor[:, ch:ch+1, :, :, :]
            if ch == 0 and args.bilinear_prostate:
                wp = warp_image(mv_ch, ddf, mode='bilinear')
                warped_labels.append((wp[0, 0].detach().cpu().numpy() > 0.5).astype(np.float32))
            else:
                wp = warp_label(mv_ch, ddf)  # nearest-neighbor for binary labels
                warped_labels.append(wp[0, 0].detach().cpu().numpy())

        # ── Optional mask post-processing (smooth boundary for HD95) ──
        if args.mask_postproc and len(warped_labels) > 0:
            from scipy.ndimage import gaussian_filter, binary_fill_holes, label as ndlabel
            mask_raw = warped_labels[0]
            smoothed = gaussian_filter(mask_raw.astype(np.float64), sigma=args.mask_postproc_sigma)
            binary = (smoothed > 0.5).astype(np.float32)
            binary = binary_fill_holes(binary).astype(np.float32)
            labeled, n_comp = ndlabel(binary)
            if n_comp > 1:
                sizes = [(labeled == i).sum() for i in range(1, n_comp + 1)]
                largest = np.argmax(sizes) + 1
                binary = (labeled == largest).astype(np.float32)
            warped_labels[0] = binary

        # ── DSC (ch0 = prostate only) ──────────────────────────────
        dsc = compute_dsc(us_labels_crop[:, :, :, 0], warped_labels[0])
        all_dscs.append(dsc)

        # ── Pre-registration DSC and centroid (for normalisation) ──
        dsc_prereg = compute_dsc(us_labels_crop[:, :, :, 0], mr_labels_crop[:, :, :, 0])

        # ── TRE: official L1/3 centroid MAE (raw voxel space) ─────
        # Post-registration
        case_maes = []
        case_maes_prereg = []
        for ch in range(6):
            fx_ch = us_labels_crop[:, :, :, ch]
            mv_ch_np = mr_labels_crop[:, :, :, ch]
            wp_ch_np = warped_labels[ch]

            # Skip if either is empty
            if fx_ch.sum() < 10:
                continue
            if mv_ch_np.sum() < 10 and wp_ch_np.sum() < 10:
                continue

            c_fx = compute_centroid(fx_ch)
            c_wp = compute_centroid(wp_ch_np)
            c_mv = compute_centroid(mv_ch_np)

            if c_fx is not None and c_wp is not None:
                mae_post = centroid_mae_vox(c_fx, c_wp, crop_spacing)
                case_maes.append(mae_post)

            if c_fx is not None and c_mv is not None:
                mae_pre = centroid_mae_vox(c_fx, c_mv, crop_spacing)
                case_maes_prereg.append(mae_pre)

        if case_maes:
            all_label_maes.append(case_maes)
        if case_maes_prereg:
            all_label_maes_prereg.append(case_maes_prereg)

        # ── HD95 (prostate only, voxel space) ──────────────────────
        hd95_post = compute_hd95_vox(us_labels_crop[:, :, :, 0], warped_labels[0])
        hd95_pre = compute_hd95_vox(us_labels_crop[:, :, :, 0], mr_labels_crop[:, :, :, 0])
        all_hd95s.append(hd95_post)
        all_hd95s_prereg.append(hd95_pre)

        # ── Point-landmark TRE (our metric, mm) ────────────────────
        lm_path = case_dir / "landmarks.json"
        pt_tres_case = []
        if lm_path.exists() and case_id in m2_predictions:
            with open(lm_path) as f:
                lm_data = json.load(f)
            m2p = m2_predictions[case_id]
            pred_mri_t = torch.from_numpy(m2p['pred_lm_mri']).unsqueeze(0).float().to(device)
            warped_lm = warp_points(pred_mri_t, ddf)[0].cpu().numpy()
            for i, name in enumerate(LM_NAMES):
                if name in lm_data.get('us', {}):
                    gt_vox = np.array(lm_data['us'][name]) / crop_spacing
                    dist_mm = float(np.linalg.norm((warped_lm[i] - gt_vox) * crop_spacing))
                    pt_tres_case.append({'lm': name, 'tre_mm': dist_mm})
            if pt_tres_case:
                point_tres.append(np.mean([x['tre_mm'] for x in pt_tres_case]))

        elapsed = time.time() - t0
        case_tre = official_rms(case_maes) if case_maes else float('nan')
        print(f"| TRE={case_tre:.2f}vox DSC={dsc:.3f} HD95={hd95_post:.1f}vox  [{elapsed:.1f}s]")

        per_case.append({
            'case_id': case_id,
            'dsc': dsc, 'dsc_prereg': dsc_prereg,
            'official_tre_rms_vox': case_tre,
            'official_label_maes': case_maes,
            'hd95_vox': hd95_post, 'hd95_prereg_vox': hd95_pre,
            'pt_tres': pt_tres_case,
        })

        # Cleanup
        del ddf, moving_t, fixed_t, moving_mask_t, fixed_mask_t
        del mr_labels_tensor
        torch.cuda.empty_cache()

    # ── Aggregate metrics ─────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("OFFICIAL μ-RegPro METRICS")
    print("=" * 72)

    n = len(test_cases)
    n68 = int(round(n * 0.68))

    # DSC and RDSC
    dscs = np.array(all_dscs)
    fin_dsc = float(np.mean(dscs))
    sorted_dscs_desc = np.sort(dscs)[::-1]
    fin_rdsc = float(np.mean(sorted_dscs_desc[:n68]))

    # TRE: per-case RMS over label MAEs
    per_case_rms = [official_rms(maes) for maes in all_label_maes]
    per_case_rms_arr = np.array(per_case_rms)
    fin_tre = float(np.mean(per_case_rms_arr))

    per_case_rms_prereg = [official_rms(maes) for maes in all_label_maes_prereg]
    fin_tre_prereg = float(np.mean(per_case_rms_prereg)) if per_case_rms_prereg else None

    # RTRE: 68% lowest-TRE cases
    sorted_rms = np.sort(per_case_rms_arr)
    fin_rtre = float(np.mean(sorted_rms[:n68]))
    sorted_rms_prereg = np.sort(np.array(per_case_rms_prereg))
    fin_rtre_prereg = float(np.mean(sorted_rms_prereg[:n68])) if len(per_case_rms_prereg) > 0 else None

    # RTs: per-case 68% lowest-error labels → RMS, then mean over cases
    rts_per_case = []
    rts_prereg_per_case = []
    for maes in all_label_maes:
        n_labels = len(maes)
        n_labels_68 = max(1, int(round(n_labels * 0.68)))
        sorted_maes = np.sort(maes)
        rts_per_case.append(official_rms(sorted_maes[:n_labels_68]))
    for maes in all_label_maes_prereg:
        n_labels = len(maes)
        n_labels_68 = max(1, int(round(n_labels * 0.68)))
        sorted_maes = np.sort(maes)
        rts_prereg_per_case.append(official_rms(sorted_maes[:n_labels_68]))
    fin_rts = float(np.mean(rts_per_case))
    fin_rts_prereg = float(np.mean(rts_prereg_per_case)) if rts_prereg_per_case else None

    # HD95
    hd95s = np.array(all_hd95s)
    hd95s_prereg = np.array(all_hd95s_prereg)
    fin_hd95 = float(np.mean(hd95s))
    fin_hd95_prereg = float(np.mean(hd95s_prereg))

    # Normalised values (clip to [0,1])
    def norm(val, lim):
        if lim is None or lim == 0:
            return None
        return float(np.clip(val / lim, 0.0, 1.0))

    tre_norm = norm(fin_tre, fin_tre_prereg)
    rtre_norm = norm(fin_rtre, fin_rtre_prereg)
    rts_norm = norm(fin_rts, fin_rts_prereg)
    hd95_norm = norm(fin_hd95, fin_hd95_prereg)

    fin_score = None
    if all(x is not None for x in [tre_norm, rtre_norm, rts_norm, hd95_norm]):
        fin_score = compute_official_score(fin_dsc, fin_rdsc, tre_norm, rtre_norm, rts_norm, hd95_norm)

    # Point-landmark TRE (our metric)
    fin_pt_tre = float(np.mean(point_tres)) if point_tres else None
    fin_pt_tre_std = float(np.std(point_tres)) if point_tres else None

    # ── Print results ─────────────────────────────────────────────────
    print(f"\n  n_cases = {len(test_cases)}, n68 = {n68}")
    print()
    print(f"  ┌{'─'*55}┐")
    print(f"  │ {'Metric':<25} {'Post-reg':>12} {'Pre-reg':>12} │")
    print(f"  ├{'─'*55}┤")
    print(f"  │ {'DSC':.<25} {fin_dsc:>12.4f}               │")
    print(f"  │ {'RDSC (68%)':.<25} {fin_rdsc:>12.4f}               │")
    print(f"  │ {'TRE (vox, L1/3)':.<25} {fin_tre:>12.3f} {fin_tre_prereg or 0:>12.3f} │")
    print(f"  │ {'RTRE (vox, 68%)':.<25} {fin_rtre:>12.3f} {fin_rtre_prereg or 0:>12.3f} │")
    print(f"  │ {'RTs (vox, 68% lm)':.<25} {fin_rts:>12.3f} {fin_rts_prereg or 0:>12.3f} │")
    print(f"  │ {'HD95 (vox)':.<25} {fin_hd95:>12.2f} {fin_hd95_prereg:>12.2f} │")
    print(f"  └{'─'*55}┘")
    print()
    if all(x is not None for x in [tre_norm, rtre_norm, rts_norm, hd95_norm]):
        print(f"  Normalised TRE:  {tre_norm:.4f}   RTRE: {rtre_norm:.4f}   RTs: {rts_norm:.4f}")
        print(f"  Normalised HD95: {hd95_norm:.4f}")
        print()
    if fin_score is not None:
        print(f"  ★ Official Score: {fin_score:.4f}")
        print(f"    (0.2*DSC + 0.1*RDSC + 0.3*(1-TRE') + 0.1*(1-RTRE') + 0.1*(1-RTs') + 0.2*(1-HD95'))")
    print()
    if fin_pt_tre is not None:
        print(f"  --- Our Point-Landmark TRE (mm, L2*spacing) ---")
        print(f"  TRE: {fin_pt_tre:.2f} +/- {fin_pt_tre_std:.2f} mm  (n={len(point_tres)})")
    print()

    # Paper comparison
    print("  === Comparison with Literature ===")
    print(f"  SAMmorph paper: TRE=6.06 (official L1/3 vox on their split)")
    print(f"  Ours (official metric): TRE={fin_tre:.2f} vox, RTRE={fin_rtre:.2f} vox")
    print(f"  Ours (our metric): {fin_pt_tre:.2f}mm point-landmark TRE" if fin_pt_tre else "")
    print()

    # ── Save results ──────────────────────────────────────────────────
    if args.save_dir:
        save_dir = Path(args.save_dir)
    else:
        tag = f"{args.split}_official"
        if args.with_io:
            tag += "_io"
        save_dir = PROJECT_ROOT / "results" / args.split / tag
    save_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "split": args.split,
        "n_cases": len(test_cases),
        "config": {
            "posthoc_alpha": args.posthoc_alpha,
            "with_io": args.with_io,
            "io_steps": args.io_steps if args.with_io else 0,
        },
        "official_metrics": {
            "dsc": fin_dsc, "rdsc": fin_rdsc,
            "tre_vox": fin_tre, "tre_prereg_vox": fin_tre_prereg,
            "rtre_vox": fin_rtre, "rtre_prereg_vox": fin_rtre_prereg,
            "rts_vox": fin_rts, "rts_prereg_vox": fin_rts_prereg,
            "hd95_vox": fin_hd95, "hd95_prereg_vox": fin_hd95_prereg,
            "tre_norm": tre_norm, "rtre_norm": rtre_norm,
            "rts_norm": rts_norm, "hd95_norm": hd95_norm,
            "score": fin_score,
        },
        "our_metrics": {
            "point_lm_tre_mm": fin_pt_tre,
            "point_lm_tre_std_mm": fin_pt_tre_std,
            "n_cases_with_lm": len(point_tres),
        },
        "per_case": [
            {
                "case_id": pc["case_id"],
                "dsc": pc["dsc"],
                "official_tre_rms_vox": pc["official_tre_rms_vox"],
                "hd95_vox": pc["hd95_vox"],
                "pt_tres": pc["pt_tres"],
            }
            for pc in per_case
        ],
    }

    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    out_file = save_dir / "official_metrics.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, cls=NpEncoder)
    print(f"  Saved to {out_file}")
    print("=" * 72)


if __name__ == "__main__":
    main()
