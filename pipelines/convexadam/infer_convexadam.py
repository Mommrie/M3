"""
infer_convexadam.py — ConvexAdam (MIND-SSC) 跨模态配准推理脚本

ConvexAdam: Self-Configuring Dual-Optimisation-Based 3D Multitask Medical Image Registration
TMI 2024, #1 on Learn2Reg

方法:
  1. 计算 MIND-SSC 结构自相似描述符（跨模态不变）
  2. 凸优化搜索粗位移场
  3. Adam 实例优化精调位移场

运行:
  cd /root/autodl-tmp/Project_miccai
  conda run -n mic python pipelines/convexadam/infer_convexadam.py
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
CROP_VAL_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'val'
SAVE_DIR     = Path(__file__).parent / 'predictions'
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

val_cases = sorted([d.name for d in CROP_VAL_DIR.iterdir() if d.is_dir()])
print(f"Val cases ({len(val_cases)}): {val_cases}\n")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
print(f"ConvexAdam config: mind_r={MIND_R}, mind_d={MIND_D}, grid_sp={GRID_SP}, "
      f"disp_hw={DISP_HW}, lambda={LAMBDA_W}, niter={N_ITER}\n")

metrics = {
    'dsc': [], 'hd95': [], 'msd': [], 'jac': [],
    'tre': [], 'tre_apex': [], 'tre_base': [],
    'tre_lesion': [], 'tre_urethra': [],
}

for case_id in val_cases:
    case_dir = CROP_VAL_DIR / case_id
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

    # TRE
    lm_path = case_dir / 'landmarks.json'
    case_tres = {}
    if lm_path.exists():
        with open(lm_path) as f:
            lm_data = json.load(f)
        paired = lm_data.get('paired_landmarks', {})
        for lm_name in LANDMARK_NAMES:
            if lm_name not in paired:
                continue
            mr_mm = paired[lm_name].get('mr')
            us_mm = paired[lm_name].get('us')
            if mr_mm is None or us_mm is None:
                continue
            try:
                pred = warp_landmarks(
                    disp_np, {lm_name: mr_mm}, UREGPRO_SPACING
                )
                pred_mm = pred[lm_name]
                tre_val = float(np.linalg.norm(pred_mm - np.array(us_mm)))
                case_tres[lm_name] = tre_val
                metrics[f'tre_{lm_name}'].append(tre_val)
            except Exception as e:
                print(f"  WARNING: TRE {lm_name} failed: {e}")

    mean_tre = np.mean(list(case_tres.values())) if case_tres else float('nan')
    metrics['tre'].append(mean_tre)

    jac_str = f'{jac_neg*100:.2f}%' if not np.isnan(jac_neg) else 'N/A'
    tre_str = f'{mean_tre:.2f}mm'   if not np.isnan(mean_tre) else 'N/A'
    print(f'  DSC={dsc:.4f}  HD95={hd95:.2f}mm  MSD={msd:.2f}mm  '
          f'TRE={tre_str}  |J|<0={jac_str}')
    if case_tres:
        print('  landmarks: ' + ', '.join(f'{k}:{v:.1f}mm' for k, v in case_tres.items()))

    # 保存 warped MRI
    warped_mri = apply_convex(disp=disp_np, moving=moving_np)
    warped_mri_np = np.array(warped_mri) if not isinstance(warped_mri, np.ndarray) else warped_mri
    nib.save(nib.Nifti1Image(warped_mri_np.astype(np.float32), np.eye(4)),
             str(SAVE_DIR / f'{case_id}_warped_mri.nii.gz'))

# ──────────────────────────────────────────────────────────────
# 汇总
# ──────────────────────────────────────────────────────────────

print('\n' + '=' * 60)
print(' ConvexAdam (MIND-SSC) — μ-RegPro Val Results')
print('=' * 60)
print(f'Prostate DSC   : {np.mean(metrics["dsc"]):.4f} ± {np.std(metrics["dsc"]):.4f}')
print(f'Prostate HD95  : {np.mean(metrics["hd95"]):.2f} ± {np.std(metrics["hd95"]):.2f} mm')
print(f'Prostate MSD   : {np.mean(metrics["msd"]):.2f} ± {np.std(metrics["msd"]):.2f} mm')

valid_jac = [j for j in metrics['jac'] if not np.isnan(j)]
if valid_jac:
    print(f'|J|<0%%        : {np.mean(valid_jac)*100:.2f} ± {np.std(valid_jac)*100:.2f} %%')

valid_tres = [t for t in metrics['tre'] if not np.isnan(t)]
if valid_tres:
    print(f'Mean TRE       : {np.mean(valid_tres):.2f} ± {np.std(valid_tres):.2f} mm')
    for lm in LANDMARK_NAMES:
        vals = metrics[f'tre_{lm}']
        if vals:
            print(f'  TRE-{lm:10s}: {np.mean(vals):.2f} mm  (n={len(vals)})')

print(f'\nConfig: mind_r={MIND_R}, mind_d={MIND_D}, grid_sp={GRID_SP}, '
      f'disp_hw={DISP_HW}, lambda={LAMBDA_W}, niter={N_ITER}')
print('=' * 60)
