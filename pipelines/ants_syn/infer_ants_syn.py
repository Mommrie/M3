"""
infer_ants_syn.py — ANTs SyN + Mattes MI baseline for MRI-TRUS registration

ANTs SyN is the gold-standard classical diffeomorphic registration method.
We use Mattes Mutual Information as the similarity metric for cross-modal
MRI-TRUS registration.

Coordinate convention:
  ants.from_numpy(arr, spacing) → physical coords = voxel * spacing
  Our landmarks are in mm [H, W, D] = voxel * spacing
  ANTs point coords (x, y, z) correspond to (dim0, dim1, dim2) = (H, W, D)
  For points: invtransforms maps moving→fixed

Run:
  conda run -n mic python pipelines/ants_syn/infer_ants_syn.py
"""

import json
import numpy as np
import nibabel as nib
import ants
import pandas as pd
import torch
from pathlib import Path
from scipy.ndimage import map_coordinates
from monai.metrics import (
    compute_dice,
    compute_hausdorff_distance,
    compute_average_surface_distance,
)

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CROP_VAL_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'val'
SAVE_DIR     = Path(__file__).parent / 'predictions'
SAVE_DIR.mkdir(parents=True, exist_ok=True)

UREGPRO_SPACING = (0.75, 0.75, 1.25)   # (H, W, D) mm/voxel
LANDMARK_NAMES  = ['apex', 'base', 'lesion', 'urethra']

# ANTs SyN parameters
# SyNOnly: skip affine (images are already co-aligned in crop_img)
# Mattes MI for cross-modal registration
SYN_PARAMS = dict(
    type_of_transform='SyNOnly',
    syn_metric='mattes',
    syn_sampling=32,
    reg_iterations=(100, 70, 50, 20),
    flow_sigma=3,
    total_sigma=0,
    grad_step=0.2,
    verbose=False,
)

# ──────────────────────────────────────────────────────────────
# Scan val cases
# ──────────────────────────────────────────────────────────────

val_cases = sorted([d.name for d in CROP_VAL_DIR.iterdir() if d.is_dir()])
print(f"ANTs SyN + Mattes MI — μ-RegPro Val ({len(val_cases)} cases)")
print(f"Spacing: {UREGPRO_SPACING}")
print(f"SyN params: {SYN_PARAMS}\n")

metrics = {
    'dsc': [], 'hd95': [], 'msd': [],
    'tre': [], 'tre_apex': [], 'tre_base': [],
    'tre_lesion': [], 'tre_urethra': [],
}

# ──────────────────────────────────────────────────────────────
# Inference loop
# ──────────────────────────────────────────────────────────────

for case_id in val_cases:
    case_dir = CROP_VAL_DIR / case_id
    print(f"\n{'='*55}")
    print(f"[{case_id}] registering ...")

    # Load as numpy
    mri_np       = nib.load(str(case_dir / 'moving.nii.gz')).get_fdata().astype(np.float32)
    trus_np      = nib.load(str(case_dir / 'fixed.nii.gz')).get_fdata().astype(np.float32)
    mri_mask_np  = nib.load(str(case_dir / 'moving_mask.nii.gz')).get_fdata().astype(np.float32)
    trus_mask_np = nib.load(str(case_dir / 'fixed_mask.nii.gz')).get_fdata().astype(np.float32)

    # Convert to ANTs images with correct spacing
    fixed  = ants.from_numpy(trus_np,  spacing=UREGPRO_SPACING)
    moving = ants.from_numpy(mri_np,   spacing=UREGPRO_SPACING)

    # Run SyN registration (MRI→TRUS)
    reg = ants.registration(fixed=fixed, moving=moving, **SYN_PARAMS)

    # Warp MRI mask to TRUS space
    moving_mask_ants = ants.from_numpy(mri_mask_np, spacing=UREGPRO_SPACING)
    warped_mask_ants = ants.apply_transforms(
        fixed=fixed,
        moving=moving_mask_ants,
        transformlist=reg['fwdtransforms'],
        interpolator='nearestNeighbor',
    )
    warped_mask_np = warped_mask_ants.numpy()

    # ── DSC ──────────────────────────────────────────────────
    wm_t = torch.tensor(warped_mask_np > 0.5).float().unsqueeze(0).unsqueeze(0)
    tm_t = torch.tensor(trus_mask_np   > 0.5).float().unsqueeze(0).unsqueeze(0)

    dsc = compute_dice(y_pred=wm_t, y=tm_t, include_background=False).mean().item()
    metrics['dsc'].append(dsc)

    # ── HD95 ─────────────────────────────────────────────────
    hd95 = compute_hausdorff_distance(
        y_pred=wm_t, y=tm_t, include_background=False, percentile=95,
        spacing=list(UREGPRO_SPACING),
    ).mean().item()
    metrics['hd95'].append(hd95)

    # ── MSD ──────────────────────────────────────────────────
    msd = compute_average_surface_distance(
        y_pred=wm_t, y=tm_t, include_background=False, symmetric=True,
        spacing=list(UREGPRO_SPACING),
    ).mean().item()
    metrics['msd'].append(msd)

    # ── TRE ──────────────────────────────────────────────────
    # Use inverse warp DDF to map moving landmarks → fixed space
    # InverseWarp: pull-type for fixed→moving image warping
    # So x_fixed = x_moving + d_inv(x_moving)
    lm_path   = case_dir / 'landmarks.json'
    case_tres = {}
    if lm_path.exists():
        with open(lm_path) as f:
            lm_data = json.load(f)
        paired = lm_data.get('paired_landmarks', {})

        # Read inverse warp field
        inv_warp_file = reg['invtransforms'][-1]  # InverseWarp.nii.gz
        inv_warp = ants.image_read(inv_warp_file).numpy()  # (H,W,D,3) in mm

        spacing_arr = np.array(UREGPRO_SPACING)
        for lm_name in LANDMARK_NAMES:
            if lm_name not in paired:
                continue
            mr_mm = paired[lm_name].get('mr')
            us_mm = paired[lm_name].get('us')
            if mr_mm is None or us_mm is None:
                continue

            mr_vox = np.array(mr_mm) / spacing_arr
            # Sample displacement at moving landmark location
            disp_mm = np.array([
                map_coordinates(inv_warp[..., c], mr_vox.reshape(3, 1), order=1)[0]
                for c in range(3)
            ])
            pred_mm = np.array(mr_mm) + disp_mm

            tre_val = float(np.linalg.norm(pred_mm - np.array(us_mm)))
            case_tres[lm_name] = tre_val
            metrics[f'tre_{lm_name}'].append(tre_val)

    mean_tre = np.mean(list(case_tres.values())) if case_tres else float('nan')
    metrics['tre'].append(mean_tre)

    tre_str = f'{mean_tre:.2f}mm' if not np.isnan(mean_tre) else 'N/A'
    print(f'  DSC={dsc:.4f}  HD95={hd95:.2f}mm  MSD={msd:.2f}mm  TRE={tre_str}')
    if case_tres:
        print('  landmarks: ' + ', '.join(f'{k}:{v:.1f}mm' for k, v in case_tres.items()))

    # Save warped MRI
    warped_mri_ants = reg['warpedmovout']
    nib.save(nib.Nifti1Image(warped_mri_ants.numpy(), np.eye(4)),
             str(SAVE_DIR / f'{case_id}_warped_mri.nii.gz'))

# ──────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────

print('\n' + '=' * 60)
print(' ANTs SyN + Mattes MI — μ-RegPro Val Results')
print('=' * 60)
print(f'Prostate DSC   : {np.mean(metrics["dsc"]):.4f} ± {np.std(metrics["dsc"]):.4f}')
print(f'Prostate HD95  : {np.mean(metrics["hd95"]):.2f} ± {np.std(metrics["hd95"]):.2f} mm')
print(f'Prostate MSD   : {np.mean(metrics["msd"]):.2f} ± {np.std(metrics["msd"]):.2f} mm')

valid_tres = [t for t in metrics['tre'] if not np.isnan(t)]
if valid_tres:
    print(f'Mean TRE       : {np.mean(valid_tres):.2f} ± {np.std(valid_tres):.2f} mm')
    for lm in LANDMARK_NAMES:
        vals = metrics[f'tre_{lm}']
        if vals:
            print(f'  TRE-{lm:10s}: {np.mean(vals):.2f} mm  (n={len(vals)})')

print('=' * 60)
