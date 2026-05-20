#!/usr/bin/env python
"""
eval_baseline_official_metrics.py
=================================
Compute ALL official μ-RegPro challenge metrics for baseline methods.

Supports baselines that provide DDFs in numpy format (H,W,D,3).
Can also re-run registration for methods without saved DDFs.

Metrics computed:
  DSC, RDSC, TRE (centroid L1/3 vox), RTRE, RTs, HD95 (vox), Score

Usage:
    # ConvexAdam v1 (DDFs already saved)
    conda run -n mic python scripts/eval_baseline_official_metrics.py \
        --method convexadam --ddf_dir pipelines/convexadam/predictions_test

    # ConvexAdam v2
    conda run -n mic python scripts/eval_baseline_official_metrics.py \
        --method convexadam_v2 --ddf_dir pipelines/convexadam/predictions_test_v2

    # ANTs SyN (re-run registration, save DDFs)
    conda run -n mic python scripts/eval_baseline_official_metrics.py \
        --method ants --rerun

    # Elastix (re-run registration, save DDFs)
    conda run -n mic python scripts/eval_baseline_official_metrics.py \
        --method elastix --rerun

    # uniGradICON (re-run registration, save DDFs)
    conda run -n mic python scripts/eval_baseline_official_metrics.py \
        --method unigradicon --rerun
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import center_of_mass, zoom, shift as scipy_shift
from scipy.ndimage import binary_erosion, generate_binary_structure, distance_transform_edt
from scipy.spatial.distance import directed_hausdorff

PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
sys.path.insert(0, str(PROJECT_ROOT))

# ── Constants ─────────────────────────────────────────────────────────
RAW_ROOT = PROJECT_ROOT / "data" / "raw_images_dataset"
CROP_IMG_ROOT = PROJECT_ROOT / "data" / "crop_img" / "uRegPro"
UNIFIED_ROOT = PROJECT_ROOT / "data" / "unified" / "uRegPro"
TARGET_SHAPE = (128, 128, 64)
RAW_SPACING = 0.8       # mm, isotropic
CROP_SPACING = np.array([0.75, 0.75, 1.25])   # μ-RegPro crop_img spacing
CH_NAMES = ["prostate", "lesion", "zonal", "urethra", "ch4", "ch5"]
LM_NAMES = ["apex", "base", "lesion", "urethra"]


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


def warp_volume_with_ddf(volume, ddf_hwdc):
    """Warp a 3D volume using a DDF in (H,W,D,3) format. Pull-type convention.

    Args:
        volume: (H,W,D) array
        ddf_hwdc: (H,W,D,3) displacement field in voxels, pull-type
    Returns:
        warped: (H,W,D) array
    """
    from scipy.ndimage import map_coordinates
    H, W, D = volume.shape
    identity = np.meshgrid(np.arange(H), np.arange(W), np.arange(D), indexing='ij')
    # Pull-type: result(x) = source(x + ddf(x))
    coords = np.array(identity) + ddf_hwdc.transpose(3, 0, 1, 2)  # (3, H, W, D)
    return map_coordinates(volume, coords, order=0, mode='constant', cval=0.0)


# ── Official metric computation ────────────────────────────────────────

def compute_centroid(mask):
    if mask.sum() < 10:
        return None
    return np.array(center_of_mass(mask > 0.5), dtype=np.float64)


def centroid_mae_vox(c_true, c_pred, crop_spacing=CROP_SPACING, raw_spacing=RAW_SPACING):
    diff_crop_vox = c_true - c_pred
    diff_mm = diff_crop_vox * crop_spacing
    diff_raw_vox = diff_mm / raw_spacing
    return float(np.mean(np.abs(diff_raw_vox)))  # L1/3


def official_rms(values):
    return float(np.sqrt(np.mean(np.array(values, dtype=np.float64) ** 2)))


def compute_dsc(mask_true, mask_pred):
    t = (mask_true > 0.5)
    p = (mask_pred > 0.5)
    inter = np.logical_and(t, p).sum()
    total = t.sum() + p.sum()
    if total == 0:
        return 1.0
    return float(2.0 * inter / total)


def compute_hd95_vox(mask_true, mask_pred):
    t = (mask_true > 0.5).astype(np.uint8)
    p = (mask_pred > 0.5).astype(np.uint8)
    if t.sum() == 0 or p.sum() == 0:
        return 0.0
    struct = generate_binary_structure(3, 1)
    t_border = np.argwhere(t ^ binary_erosion(t, structure=struct))
    p_border = np.argwhere(p ^ binary_erosion(p, structure=struct))
    if len(t_border) == 0 or len(p_border) == 0:
        return 0.0
    dt_t = distance_transform_edt(~(t.astype(bool)))
    dt_p = distance_transform_edt(~(p.astype(bool)))
    sds1 = dt_t[p_border[:, 0], p_border[:, 1], p_border[:, 2]]
    sds2 = dt_p[t_border[:, 0], t_border[:, 1], t_border[:, 2]]
    sds = np.concatenate([sds1, sds2])
    return float(np.percentile(sds, 95))


def compute_official_score(dsc, rdsc, tre_norm, rtre_norm, rts_norm, hd95_norm):
    return (0.2 * dsc + 0.1 * rdsc +
            0.3 * (1 - tre_norm) + 0.1 * (1 - rtre_norm) +
            0.1 * (1 - rts_norm) + 0.2 * (1 - hd95_norm))


# ── DDF loading for each baseline ──────────────────────────────────────

def load_ddf_convexadam(ddf_dir, case_id):
    """Load ConvexAdam DDF: (H,W,D,3) float64, pull-type, voxel units."""
    ddf_path = Path(ddf_dir) / case_id / "ddf.npy"
    if not ddf_path.exists():
        return None
    return np.load(str(ddf_path))


def run_ants_and_get_ddf(case_dir, save_dir=None):
    """Re-run ANTs SyN and return DDF in (H,W,D,3) format."""
    import ants
    moving_path = str(case_dir / "moving.nii.gz")
    fixed_path = str(case_dir / "fixed.nii.gz")

    moving_np = nib.load(moving_path).get_fdata(dtype=np.float32)
    fixed_np = nib.load(fixed_path).get_fdata(dtype=np.float32)

    sp = tuple(CROP_SPACING.tolist())
    moving_ants = ants.from_numpy(moving_np, spacing=sp)
    fixed_ants = ants.from_numpy(fixed_np, spacing=sp)

    reg = ants.registration(
        fixed=fixed_ants, moving=moving_ants,
        type_of_transform='SyNOnly',
        syn_metric='mattes', syn_sampling=32,
        reg_iterations=(100, 70, 50, 20),
        flow_sigma=3, total_sigma=0, grad_step=0.2,
        verbose=False,
    )

    # Extract DDF from forward transform
    warp_path = reg['fwdtransforms'][0]
    warp_img = ants.image_read(warp_path, pixeltype='float')
    warp_np = warp_img.numpy()  # (H,W,D,3) in mm

    # Convert mm → voxel displacement
    sp_arr = np.array(sp)
    ddf_vox = warp_np.copy()
    for i in range(3):
        ddf_vox[..., i] = warp_np[..., i] / sp_arr[i]

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(save_dir / 'ddf.npy'), ddf_vox.astype(np.float32))

    return ddf_vox


def run_elastix_and_get_ddf(case_dir, save_dir=None):
    """Re-run Elastix B-spline and return DDF in (H,W,D,3) format."""
    import itk
    moving_path = str(case_dir / "moving.nii.gz")
    fixed_path = str(case_dir / "fixed.nii.gz")

    moving_np = nib.load(moving_path).get_fdata(dtype=np.float32)
    fixed_np = nib.load(fixed_path).get_fdata(dtype=np.float32)

    sp = CROP_SPACING.tolist()

    # Convert to ITK images
    fixed_itk = itk.GetImageFromArray(fixed_np.transpose(2, 1, 0).astype(np.float32))
    fixed_itk.SetSpacing(sp[::-1])  # ITK uses (D,W,H) order
    moving_itk = itk.GetImageFromArray(moving_np.transpose(2, 1, 0).astype(np.float32))
    moving_itk.SetSpacing(sp[::-1])

    # Setup Elastix
    parameter_object = itk.ParameterObject.New()
    default_bspline = parameter_object.GetDefaultParameterMap('bspline')
    default_bspline['Metric'] = ['AdvancedMattesMutualInformation']
    default_bspline['MaximumNumberOfIterations'] = ['500']
    default_bspline['NumberOfResolutions'] = ['4']
    default_bspline['FinalGridSpacingInPhysicalUnits'] = ['8.0']
    default_bspline['NumberOfSpatialSamples'] = ['4096']
    default_bspline['ImageSampler'] = ['RandomCoordinate']
    default_bspline['Interpolator'] = ['BSplineInterpolator']
    default_bspline['ResampleInterpolator'] = ['FinalBSplineInterpolator']
    default_bspline['BSplineInterpolationOrder'] = ['1']
    default_bspline['FinalBSplineInterpolationOrder'] = ['3']
    default_bspline['WriteResultImage'] = ['false']
    parameter_object.AddParameterMap(default_bspline)

    # Run registration
    result_image, result_transform = itk.elastix_registration_method(
        fixed_itk, moving_itk, parameter_object=parameter_object, log_to_console=False
    )

    # Extract DDF
    deformation_field = itk.transformix_deformation_field(fixed_itk, result_transform)
    ddf_itk = itk.GetArrayFromImage(deformation_field)  # (D,W,H,3) in ITK order, mm

    # Convert ITK (D,W,H,3) → (H,W,D,3)
    ddf_mm = ddf_itk.transpose(2, 1, 0, 3)  # (H,W,D,3) in mm

    ddf_vox = ddf_mm.copy()
    for i in range(3):
        ddf_vox[..., i] = ddf_mm[..., i] / sp[i]

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(save_dir / 'ddf.npy'), ddf_vox.astype(np.float32))

    return ddf_vox


def run_unigradicon_and_get_ddf(case_dir, save_dir=None):
    """Re-run uniGradICON and return DDF in (H,W,D,3) format."""
    import icon_registration
    from icon_registration.itk_wrapper import register_pair
    import itk

    moving_path = str(case_dir / "moving.nii.gz")
    fixed_path = str(case_dir / "fixed.nii.gz")

    moving_np = nib.load(moving_path).get_fdata(dtype=np.float32)
    fixed_np = nib.load(fixed_path).get_fdata(dtype=np.float32)

    sp = CROP_SPACING.tolist()

    # Convert to ITK
    fixed_itk = itk.GetImageFromArray(fixed_np.transpose(2, 1, 0).astype(np.float32))
    fixed_itk.SetSpacing(sp[::-1])
    moving_itk = itk.GetImageFromArray(moving_np.transpose(2, 1, 0).astype(np.float32))
    moving_itk.SetSpacing(sp[::-1])

    # Register with IO
    model = icon_registration.pretrained_models.OAI_knees_gradICON_model()
    phi_AB, phi_BA = register_pair(model, fixed_itk, moving_itk, finetune_steps=50)

    # Get DDF from warp field
    phi_AB_arr = itk.GetArrayFromImage(phi_AB)  # (D,W,H,3) mm

    # Identity coordinates in mm
    D, W, H = phi_AB_arr.shape[:3]
    grid_d = np.arange(D) * sp[2]
    grid_w = np.arange(W) * sp[1]
    grid_h = np.arange(H) * sp[0]
    id_d, id_w, id_h = np.meshgrid(grid_d, grid_w, grid_h, indexing='ij')
    identity_mm = np.stack([id_h, id_w, id_d], axis=-1)  # (D,W,H,3)

    ddf_mm_dwh = phi_AB_arr - identity_mm  # displacement in mm, (D,W,H,3)
    ddf_mm = ddf_mm_dwh.transpose(2, 1, 0, 3)  # (H,W,D,3)

    ddf_vox = ddf_mm.copy()
    for i in range(3):
        ddf_vox[..., i] = ddf_mm[..., i] / sp[i]

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(save_dir / 'ddf.npy'), ddf_vox.astype(np.float32))

    return ddf_vox


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compute official μ-RegPro metrics for baselines")
    parser.add_argument("--method", required=True,
                        help="Method name: convexadam, convexadam_v2, ants, elastix, unigradicon")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--ddf_dir", default=None,
                        help="Directory with pre-computed DDFs (per-case subdirs with ddf.npy)")
    parser.add_argument("--rerun", action="store_true",
                        help="Re-run registration to generate DDFs (for methods without saved DDFs)")
    parser.add_argument("--save_dir", default=None,
                        help="Output directory for results JSON")
    args = parser.parse_args()

    # Determine paths
    if args.split == "test":
        raw_split_dir = RAW_ROOT / "holdout"
    else:
        raw_split_dir = PROJECT_ROOT / "data" / "raw_images" / "uRegPro" / args.split

    crop_split_dir = CROP_IMG_ROOT / args.split
    unified_split_dir = UNIFIED_ROOT / args.split

    # DDF directory
    ddf_dir = None
    if args.ddf_dir:
        ddf_dir = PROJECT_ROOT / args.ddf_dir if not Path(args.ddf_dir).is_absolute() else Path(args.ddf_dir)

    # Auto-detect DDF dirs for known methods
    method_ddf_dirs = {
        'convexadam': PROJECT_ROOT / "pipelines" / "convexadam" / f"predictions_{args.split}",
        'convexadam_v2': PROJECT_ROOT / "pipelines" / "convexadam" / f"predictions_{args.split}_v2",
        'dinoreg': PROJECT_ROOT / "pipelines" / "DINO-Reg-main" / f"predictions_{args.split}",
    }
    if ddf_dir is None and args.method in method_ddf_dirs:
        ddf_dir = method_ddf_dirs[args.method]

    # Save directory for DDFs generated by re-run
    rerun_ddf_save_root = PROJECT_ROOT / "pipelines" / args.method.replace('_v2', '') / f"ddfs_{args.split}"
    if args.method == 'convexadam_v2':
        rerun_ddf_save_root = PROJECT_ROOT / "pipelines" / "convexadam" / f"ddfs_{args.split}_v2"

    print("=" * 72)
    print(f"OFFICIAL μ-RegPro METRICS — {args.method.upper()}")
    print(f"  Split: {args.split}, DDF dir: {ddf_dir}, Rerun: {args.rerun}")
    print("=" * 72)

    test_cases = sorted([d.name for d in crop_split_dir.iterdir() if d.is_dir()])
    print(f"\n{len(test_cases)} cases to evaluate\n")

    # Per-case accumulators
    all_dscs = []
    all_dscs_prereg = []
    all_label_maes = []
    all_label_maes_prereg = []
    all_hd95s = []
    all_hd95s_prereg = []
    per_case_results = []

    for idx, case_id in enumerate(test_cases):
        t0 = time.time()
        print(f"[{idx+1:02d}/{len(test_cases)}] {case_id}", end=" ", flush=True)

        case_dir = crop_split_dir / case_id

        # Load metas
        with open(unified_split_dir / case_id / "meta.json") as f:
            meta_unified = json.load(f)
        with open(case_dir / "meta.json") as f:
            meta_crop = json.load(f)
        crop_sp = np.array(meta_crop['unified_spacing'])

        # Load + transform 6-channel labels to crop_img space
        mr_labels_raw = nib.load(str(raw_split_dir / "mr_labels" / f"{case_id}.nii.gz")).get_fdata()
        us_labels_raw = nib.load(str(raw_split_dir / "us_labels" / f"{case_id}.nii.gz")).get_fdata()
        mr_labels_crop = transform_raw_6ch_to_crop_space(
            mr_labels_raw, meta_unified, meta_crop, is_moving=True)
        us_labels_crop = transform_raw_6ch_to_crop_space(
            us_labels_raw, meta_unified, meta_crop, is_moving=False)

        # Get DDF
        ddf = None
        if ddf_dir and (ddf_dir / case_id / "ddf.npy").exists():
            ddf = np.load(str(ddf_dir / case_id / "ddf.npy"))
        elif args.rerun:
            rerun_save = rerun_ddf_save_root / case_id
            if args.method == 'ants':
                ddf = run_ants_and_get_ddf(case_dir, save_dir=rerun_save)
            elif args.method == 'elastix':
                ddf = run_elastix_and_get_ddf(case_dir, save_dir=rerun_save)
            elif args.method == 'unigradicon':
                ddf = run_unigradicon_and_get_ddf(case_dir, save_dir=rerun_save)
            else:
                print("SKIP (no DDF)")
                continue

        if ddf is None:
            print("SKIP (no DDF found)")
            continue

        # Ensure DDF is (H,W,D,3)
        if ddf.shape == (3,) + TARGET_SHAPE:
            ddf = ddf.transpose(1, 2, 3, 0)  # (3,H,W,D) → (H,W,D,3)
        assert ddf.shape == (*TARGET_SHAPE, 3), f"Unexpected DDF shape: {ddf.shape}"

        # Warp 6-channel MR labels
        warped_labels = []
        for ch in range(6):
            warped_ch = warp_volume_with_ddf(mr_labels_crop[:, :, :, ch], ddf)
            warped_labels.append((warped_ch > 0.5).astype(np.float32))

        # ── DSC (ch0 = prostate) ──────────────────────────────────
        dsc = compute_dsc(us_labels_crop[:, :, :, 0], warped_labels[0])
        dsc_prereg = compute_dsc(us_labels_crop[:, :, :, 0], mr_labels_crop[:, :, :, 0])
        all_dscs.append(dsc)
        all_dscs_prereg.append(dsc_prereg)

        # ── TRE: centroid L1/3 vox MAE ───────────────────────────
        case_maes = []
        case_maes_prereg = []
        for ch in range(6):
            fx_ch = us_labels_crop[:, :, :, ch]
            mv_ch = mr_labels_crop[:, :, :, ch]
            wp_ch = warped_labels[ch]

            if fx_ch.sum() < 10:
                continue
            if mv_ch.sum() < 10 and wp_ch.sum() < 10:
                continue

            c_fx = compute_centroid(fx_ch)
            c_wp = compute_centroid(wp_ch)
            c_mv = compute_centroid(mv_ch)

            if c_fx is not None and c_wp is not None:
                case_maes.append(centroid_mae_vox(c_fx, c_wp, crop_sp))
            if c_fx is not None and c_mv is not None:
                case_maes_prereg.append(centroid_mae_vox(c_fx, c_mv, crop_sp))

        if case_maes:
            all_label_maes.append(case_maes)
        if case_maes_prereg:
            all_label_maes_prereg.append(case_maes_prereg)

        # ── HD95 (prostate, voxel) ────────────────────────────────
        hd95_post = compute_hd95_vox(us_labels_crop[:, :, :, 0], warped_labels[0])
        hd95_pre = compute_hd95_vox(us_labels_crop[:, :, :, 0], mr_labels_crop[:, :, :, 0])
        all_hd95s.append(hd95_post)
        all_hd95s_prereg.append(hd95_pre)

        # ── Point-landmark TRE (mm) ──────────────────────────────
        lm_path = case_dir / "landmarks.json"
        pt_tres = []
        if lm_path.exists():
            from scipy.ndimage import map_coordinates as _mc
            with open(lm_path) as f:
                lm_data = json.load(f)
            for name in LM_NAMES:
                if name in lm_data.get('us', {}) and name in lm_data.get('mr', {}):
                    gt_us_mm = np.array(lm_data['us'][name])
                    gt_mr_mm = np.array(lm_data['mr'][name])
                    gt_mr_vox = gt_mr_mm / crop_sp
                    gt_us_vox = gt_us_mm / crop_sp

                    # Interpolate DDF at MR landmark position (trilinear)
                    disp = np.array([
                        _mc(ddf[..., i], gt_mr_vox.reshape(3, 1), order=1)[0]
                        for i in range(3)
                    ])
                    # Pull convention: p_fixed = p_moving - ddf(p_moving)
                    warped_vox = gt_mr_vox - disp
                    tre_mm = float(np.linalg.norm((warped_vox - gt_us_vox) * crop_sp))
                    pt_tres.append({'lm': name, 'tre_mm': tre_mm})

        elapsed = time.time() - t0
        case_tre = official_rms(case_maes) if case_maes else float('nan')
        pt_tre_mean = np.mean([x['tre_mm'] for x in pt_tres]) if pt_tres else float('nan')
        print(f"| TRE={case_tre:.2f}vox DSC={dsc:.3f} HD95={hd95_post:.1f}vox ptTRE={pt_tre_mean:.1f}mm [{elapsed:.1f}s]")

        per_case_results.append({
            'case_id': case_id, 'dsc': dsc, 'dsc_prereg': dsc_prereg,
            'official_tre_rms_vox': case_tre,
            'hd95_vox': hd95_post, 'hd95_prereg_vox': hd95_pre,
            'pt_tres': pt_tres,
        })

    # ── Aggregate metrics ─────────────────────────────────────────────
    n = len(all_dscs)
    if n == 0:
        print("No cases evaluated!")
        return

    n68 = max(1, int(round(n * 0.68)))

    dscs = np.array(all_dscs)
    fin_dsc = float(np.mean(dscs))
    fin_rdsc = float(np.mean(np.sort(dscs)[::-1][:n68]))

    per_case_rms = [official_rms(maes) for maes in all_label_maes]
    per_case_rms_arr = np.array(per_case_rms)
    fin_tre = float(np.mean(per_case_rms_arr))
    sorted_rms = np.sort(per_case_rms_arr)
    fin_rtre = float(np.mean(sorted_rms[:n68]))

    per_case_rms_prereg = [official_rms(maes) for maes in all_label_maes_prereg]
    fin_tre_prereg = float(np.mean(per_case_rms_prereg)) if per_case_rms_prereg else None
    sorted_rms_prereg = np.sort(np.array(per_case_rms_prereg))
    fin_rtre_prereg = float(np.mean(sorted_rms_prereg[:n68])) if len(per_case_rms_prereg) > 0 else None

    rts_per_case = []
    rts_prereg_per_case = []
    for maes in all_label_maes:
        n_labels = len(maes)
        n_labels_68 = max(1, int(round(n_labels * 0.68)))
        rts_per_case.append(official_rms(np.sort(maes)[:n_labels_68]))
    for maes in all_label_maes_prereg:
        n_labels = len(maes)
        n_labels_68 = max(1, int(round(n_labels * 0.68)))
        rts_prereg_per_case.append(official_rms(np.sort(maes)[:n_labels_68]))
    fin_rts = float(np.mean(rts_per_case))
    fin_rts_prereg = float(np.mean(rts_prereg_per_case)) if rts_prereg_per_case else None

    hd95s = np.array(all_hd95s)
    hd95s_prereg = np.array(all_hd95s_prereg)
    fin_hd95 = float(np.mean(hd95s))
    fin_hd95_prereg = float(np.mean(hd95s_prereg))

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

    # Point-landmark TRE
    all_pt_tres = []
    per_lm_tres = {name: [] for name in LM_NAMES}
    for pc in per_case_results:
        for pt in pc.get('pt_tres', []):
            all_pt_tres.append(pt['tre_mm'])
            per_lm_tres[pt['lm']].append(pt['tre_mm'])
    fin_pt_tre = float(np.mean(all_pt_tres)) if all_pt_tres else None

    # ── Print results ─────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"OFFICIAL μ-RegPro METRICS — {args.method.upper()}")
    print("=" * 72)
    print(f"\n  n_cases = {n}, n68 = {n68}")
    print()
    print(f"  {'Metric':<25} {'Post-reg':>12} {'Pre-reg':>12}")
    print(f"  {'-'*50}")
    print(f"  {'DSC':<25} {fin_dsc:>12.4f} {np.mean(all_dscs_prereg):>12.4f}")
    print(f"  {'RDSC (68%)':<25} {fin_rdsc:>12.4f}")
    print(f"  {'TRE (vox, L1/3)':<25} {fin_tre:>12.3f} {fin_tre_prereg or 0:>12.3f}")
    print(f"  {'RTRE (vox, 68%)':<25} {fin_rtre:>12.3f} {fin_rtre_prereg or 0:>12.3f}")
    print(f"  {'RTs (vox, 68% lm)':<25} {fin_rts:>12.3f} {fin_rts_prereg or 0:>12.3f}")
    print(f"  {'HD95 (vox)':<25} {fin_hd95:>12.2f} {fin_hd95_prereg:>12.2f}")
    print()
    if fin_score is not None:
        print(f"  ★ Official Score: {fin_score:.4f}")
    print()
    if fin_pt_tre is not None:
        print(f"  Point-Landmark TRE (mm): {fin_pt_tre:.2f}")
        for name in LM_NAMES:
            vals = per_lm_tres[name]
            if vals:
                print(f"    {name:>8}: {np.mean(vals):.2f} ± {np.std(vals):.2f} (n={len(vals)})")
    print()

    # ── Save results ──────────────────────────────────────────────────
    if args.save_dir:
        save_path = Path(args.save_dir)
    else:
        save_path = PROJECT_ROOT / "results" / args.split / f"official_{args.method}"
    save_path.mkdir(parents=True, exist_ok=True)

    results = {
        "method": args.method,
        "split": args.split,
        "n_cases": n,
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
        "point_landmark_tre": {
            "mean_mm": fin_pt_tre,
            "per_landmark": {name: float(np.mean(per_lm_tres[name])) if per_lm_tres[name] else None
                            for name in LM_NAMES},
        },
        "per_case": [{
            "case_id": pc["case_id"], "dsc": pc["dsc"],
            "official_tre_rms_vox": pc["official_tre_rms_vox"],
            "hd95_vox": pc["hd95_vox"],
            "pt_tres": pc.get("pt_tres", []),
        } for pc in per_case_results],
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

    out_file = save_path / "official_metrics.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, cls=NpEncoder)
    print(f"  Saved to {out_file}")
    print("=" * 72)


if __name__ == "__main__":
    main()
