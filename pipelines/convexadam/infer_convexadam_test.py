"""
infer_convexadam_test.py — ConvexAdam on μ-RegPro TEST set (no landmarks)

运行:
  cd /root/autodl-tmp/Project_miccai
  conda run -n mic python pipelines/convexadam/infer_convexadam_test.py
"""

import json
import numpy as np
import torch
import nibabel as nib
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CROP_TEST_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'test'
SAVE_DIR     = Path(__file__).parent / 'predictions_test'
SAVE_DIR.mkdir(parents=True, exist_ok=True)

UREGPRO_SPACING = np.array([0.75, 0.75, 1.25])   # [H, W, D] mm/vx
LANDMARK_NAMES  = ['apex', 'base', 'lesion', 'urethra']

# ConvexAdam 参数（参考 CuRIOUS MRI-US 配置）
MIND_R   = 2    # MIND-SSC radius (CuRIOUS uses 3, default 1)
MIND_D   = 2    # MIND-SSC dilation (CuRIOUS uses 3, default 2)
GRID_SP  = 6    # Grid spacing for convex optimization
DISP_HW  = 4    # Displacement search half-width (CuRIOUS uses 6)
LAMBDA_W = 1.25 # Regularization weight for Adam phase
N_ITER   = 80   # Adam iterations

# ──────────────────────────────────────────────────────────────
# 导入 ConvexAdam
# ──────────────────────────────────────────────────────────────

from convexAdam.convex_adam_MIND import convex_adam_pt
from convexAdam.apply_convex import apply_convex

# ──────────────────────────────────────────────────────────────
# MONAI metrics
# ──────────────────────────────────────────────────────────────

from monai.metrics import (
    compute_dice,
    compute_hausdorff_distance,
    compute_average_surface_distance,
)


def compute_jac_neg(ddf_np):
    """ddf_np: (H, W, D, 3) voxel displacement → fraction of |J|<0"""
    ddf = ddf_np[np.newaxis]  # (1, H, W, D, 3)
    D_y = ddf[:, 1:, :-1, :-1, :] - ddf[:, :-1, :-1, :-1, :]
    D_x = ddf[:, :-1, 1:, :-1, :] - ddf[:, :-1, :-1, :-1, :]
    D_z = ddf[:, :-1, :-1, 1:, :] - ddf[:, :-1, :-1, :-1, :]
    D1 = (D_x[..., 0]+1)*((D_y[..., 1]+1)*(D_z[..., 2]+1) - D_z[..., 1]*D_y[..., 2])
    D2 = D_x[..., 1]*(D_y[..., 0]*(D_z[..., 2]+1) - D_y[..., 2]*D_x[..., 0])
    D3 = D_x[..., 2]*(D_y[..., 0]*D_z[..., 1] - (D_y[..., 1]+1)*D_z[..., 0])
    jac = D1 - D2 + D3
    return float((jac < 0).sum() / jac.size)


def warp_landmarks(ddf_np, landmarks_mm, spacing):
    """
    用 DDF 变换 landmarks
    ddf_np: (H, W, D, 3) voxel displacement field
    landmarks_mm: dict of landmark_name -> [h, w, d] in mm
    spacing: [h_sp, w_sp, d_sp]

    ConvexAdam DDF: pull-type, ddf[x] = displacement at fixed voxel x
    warped_moving(x) = moving(x + ddf(x))
    So for landmarks: given MRI landmark p_mr (in voxels),
    we need to find where it maps to in TRUS space.

    For a pull-type DDF from fixed to moving:
    fixed_voxel + ddf(fixed_voxel) -> moving_voxel
    So if we want to map a moving landmark to fixed space:
    We need the inverse mapping. But we can use the DDF directly:
    for each fixed voxel x, x + ddf(x) = corresponding moving voxel
    So to find where moving landmark p maps in fixed space,
    we find x such that x + ddf(x) ≈ p (which requires inversion).

    Alternative: interpolate the DDF at the moving landmark position and subtract.
    For pull-type: p_fixed ≈ p_moving - ddf(p_moving)
    This is an approximation but commonly used.
    """
    from scipy.ndimage import map_coordinates

    results = {}
    for lm_name, mm_coords in landmarks_mm.items():
        vox = np.array(mm_coords) / spacing
        # Interpolate DDF at moving landmark position
        # ddf shape: (H, W, D, 3)
        disp = np.array([
            map_coordinates(ddf_np[..., i], vox.reshape(3, 1), order=1)[0]
            for i in range(3)
        ])
        # Pull-type DDF: fixed + ddf = moving → fixed = moving - ddf
        pred_vox = vox - disp
        pred_mm = pred_vox * spacing
        results[lm_name] = pred_mm
    return results


# ──────────────────────────────────────────────────────────────
# 推理循环
# ──────────────────────────────────────────────────────────────

test_cases = sorted([d.name for d in CROP_TEST_DIR.iterdir() if d.is_dir()])
print(f"Test cases ({len(test_cases)}): {test_cases[:5]}...{test_cases[-2:]}\n")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
print(f"ConvexAdam config: mind_r={MIND_R}, mind_d={MIND_D}, grid_sp={GRID_SP}, "
      f"disp_hw={DISP_HW}, lambda={LAMBDA_W}, niter={N_ITER}\n")

metrics = {
    'dsc': [], 'hd95': [], 'msd': [], 'jac': [], 'tre': [],
}
per_lm_tre = {n: [] for n in LANDMARK_NAMES}

for case_id in test_cases:
    case_dir = CROP_TEST_DIR / case_id
    print(f"\n{'='*55}")
    print(f"[{case_id}] registering ...")

    # 加载 NIfTI (H, W, D)
    fixed_nii  = nib.load(str(case_dir / 'fixed.nii.gz'))
    moving_nii = nib.load(str(case_dir / 'moving.nii.gz'))
    fixed_np   = fixed_nii.get_fdata().astype(np.float32)
    moving_np  = moving_nii.get_fdata().astype(np.float32)

    fixed_mask_np  = nib.load(str(case_dir / 'fixed_mask.nii.gz')).get_fdata().astype(np.float32)
    moving_mask_np = nib.load(str(case_dir / 'moving_mask.nii.gz')).get_fdata().astype(np.float32)

    # ConvexAdam MIND-SSC 配准
    # convex_adam_pt 接受 torch.Tensor, np.ndarray, nib.Nifti1Image 等
    # 返回 displacement field (H, W, D, 3) in voxels
    try:
        disp = convex_adam_pt(
            img_fixed=fixed_np,
            img_moving=moving_np,
            mind_r=MIND_R,
            mind_d=MIND_D,
            grid_sp=GRID_SP,
            disp_hw=DISP_HW,
            lambda_weight=LAMBDA_W,
            selected_niter=N_ITER,
            ic=True,  # inverse consistency
        )
    except Exception as e:
        print(f"  ERROR: ConvexAdam failed: {e}")
        for k in metrics:
            metrics[k].append(float('nan'))
        continue

    disp_np = np.array(disp) if not isinstance(disp, np.ndarray) else disp

    # Warp moving mask
    warped_mask = apply_convex(disp=disp_np, moving=moving_mask_np)
    warped_mask_np = np.array(warped_mask) if not isinstance(warped_mask, np.ndarray) else warped_mask

    # DSC
    wm_t = torch.tensor(warped_mask_np > 0.5).float().unsqueeze(0).unsqueeze(0)
    fm_t = torch.tensor(fixed_mask_np > 0.5).float().unsqueeze(0).unsqueeze(0)

    dsc = compute_dice(y_pred=wm_t, y=fm_t, include_background=False).mean().item()
    metrics['dsc'].append(dsc)

    # HD95
    hd95 = compute_hausdorff_distance(
        y_pred=wm_t, y=fm_t, include_background=False, percentile=95,
        spacing=UREGPRO_SPACING.tolist(),
    ).mean().item()
    metrics['hd95'].append(hd95)

    # MSD
    msd = compute_average_surface_distance(
        y_pred=wm_t, y=fm_t, include_background=False, symmetric=True,
        spacing=UREGPRO_SPACING.tolist(),
    ).mean().item()
    metrics['msd'].append(msd)

    # |J|<0
    jac_neg = compute_jac_neg(disp_np)
    metrics['jac'].append(jac_neg)

    # ── TRE ──────────────────────────────────────────────────
    lm_file = case_dir / 'landmarks.json'
    tre_list = []
    if lm_file.exists():
        with open(lm_file) as f:
            lm_data = json.load(f)
        paired = lm_data.get('paired_landmarks', {})
        mr_coords = {n: paired[n]['mr'] for n in LANDMARK_NAMES
                     if n in paired and 'mr' in paired[n]}
        us_coords = {n: paired[n]['us'] for n in LANDMARK_NAMES
                     if n in paired and 'us' in paired[n]}
        warped_mr = warp_landmarks(disp_np, mr_coords, UREGPRO_SPACING)
        for lm_name in LANDMARK_NAMES:
            if lm_name in warped_mr and lm_name in us_coords:
                err = float(np.linalg.norm(
                    np.array(warped_mr[lm_name]) - np.array(us_coords[lm_name])
                ))
                per_lm_tre[lm_name].append(err)
                tre_list.append(err)
    if tre_list:
        metrics['tre'].append(float(np.mean(tre_list)))
    tre_str = f'{np.mean(tre_list):.2f}mm' if tre_list else 'N/A'

    jac_str = f'{jac_neg*100:.2f}%' if not np.isnan(jac_neg) else 'N/A'
    print(f'  DSC={dsc:.4f}  HD95={hd95:.2f}mm  MSD={msd:.2f}mm  |J|<0={jac_str}  TRE={tre_str}')

    # Save predictions for later evaluation
    case_save_dir = SAVE_DIR / case_id
    case_save_dir.mkdir(exist_ok=True)

    # Save warped mask
    nib.save(nib.Nifti1Image(warped_mask_np.astype(np.float32), np.eye(4)),
             str(case_save_dir / 'moved_mask.nii.gz'))

    # Save DDF
    np.save(str(case_save_dir / 'ddf.npy'), disp_np)

# ──────────────────────────────────────────────────────────────
# 汇总
# ──────────────────────────────────────────────────────────────

print('\n' + '=' * 60)
print(' ConvexAdam (MIND-SSC) — μ-RegPro Test Results')
print('=' * 60)
print(f'Prostate DSC   : {np.mean(metrics["dsc"]):.4f} ± {np.std(metrics["dsc"]):.4f}')
print(f'Prostate HD95  : {np.mean(metrics["hd95"]):.2f} ± {np.std(metrics["hd95"]):.2f} mm')
print(f'Prostate MSD   : {np.mean(metrics["msd"]):.2f} ± {np.std(metrics["msd"]):.2f} mm')

valid_jac = [j for j in metrics['jac'] if not np.isnan(j)]
if valid_jac:
    print(f'|J|<0%        : {np.mean(valid_jac)*100:.2f} ± {np.std(valid_jac)*100:.2f} %')
if metrics['tre']:
    print(f'TRE           : {np.nanmean(metrics["tre"]):.2f} ± {np.nanstd(metrics["tre"]):.2f} mm')
    for lm in LANDMARK_NAMES:
        if per_lm_tre[lm]:
            print(f'  {lm:10s}: {np.mean(per_lm_tre[lm]):.2f} ± {np.std(per_lm_tre[lm]):.2f} mm')

print('=' * 60)
print(f'\n✓ Predictions saved to: {SAVE_DIR}')

print(f'\nConfig: mind_r={MIND_R}, mind_d={MIND_D}, grid_sp={GRID_SP}, '
      f'disp_hw={DISP_HW}, lambda={LAMBDA_W}, niter={N_ITER}')
print('=' * 60)

# Save results
out = PROJECT_ROOT / 'results' / 'test_set' / 'baselines' / 'test_convexadam.json'
out.parent.mkdir(parents=True, exist_ok=True)
summary = {
    'method': 'convexadam',
    'config': dict(mind_r=MIND_R, mind_d=MIND_D, grid_sp=GRID_SP,
                   disp_hw=DISP_HW, lambda_weight=LAMBDA_W, selected_niter=N_ITER),
    'split': 'test', 'n_cases': len(test_cases),
    'summary': {
        'dsc_mean': float(np.nanmean(metrics['dsc'])), 'dsc_std': float(np.nanstd(metrics['dsc'])),
        'hd95_mean': float(np.nanmean(metrics['hd95'])), 'hd95_std': float(np.nanstd(metrics['hd95'])),
        'msd_mean': float(np.nanmean(metrics['msd'])), 'msd_std': float(np.nanstd(metrics['msd'])),
        'neg_jac_pct_mean': float(np.mean(valid_jac)*100) if valid_jac else None,
        'neg_jac_pct_std': float(np.std(valid_jac)*100) if valid_jac else None,
        'tre_mean': float(np.nanmean(metrics['tre'])) if metrics['tre'] else None,
        'tre_std': float(np.nanstd(metrics['tre'])) if metrics['tre'] else None,
    },
    'per_landmark_tre': {lm: {'mean': float(np.mean(per_lm_tre[lm])), 'std': float(np.std(per_lm_tre[lm]))}
                         for lm in LANDMARK_NAMES if per_lm_tre[lm]},
}
out.write_text(json.dumps(summary, indent=2))
print(f'Saved: {out}')
