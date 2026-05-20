"""
infer_ants_syn_test.py — ANTs SyN + Mattes MI on μ-RegPro TEST set

Run:
  conda run -n mic python pipelines/ants_syn/infer_ants_syn_test.py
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
CROP_TEST_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'test'
SAVE_DIR     = Path(__file__).parent / 'predictions_test'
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

test_cases = sorted([d.name for d in CROP_TEST_DIR.iterdir() if d.is_dir()])
print(f"ANTs SyN + Mattes MI — μ-RegPro Test ({len(test_cases)} cases)")
print(f"Spacing: {UREGPRO_SPACING}")
print(f"SyN params: {SYN_PARAMS}\n")

metrics = {
    'dsc': [], 'hd95': [], 'msd': [], 'tre': [],
}
per_lm = {n: [] for n in LANDMARK_NAMES}

# ──────────────────────────────────────────────────────────────
# Inference loop
# ──────────────────────────────────────────────────────────────

for case_id in test_cases:
    case_dir = CROP_TEST_DIR / case_id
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
    lm_file = case_dir / 'landmarks.json'
    if lm_file.exists():
        with open(lm_file) as f:
            lm_data = json.load(f)
        paired = lm_data.get('paired_landmarks', {})
        tre_list = []
        for lm_name in LANDMARK_NAMES:
            if lm_name not in paired:
                continue
            mr_mm = paired[lm_name].get('mr')
            us_mm = paired[lm_name].get('us')
            if mr_mm is None or us_mm is None:
                continue
            # ANTs: apply forward transform to MRI landmark point
            # landmark is in physical mm coords (H, W, D) = (x, y, z) in ANTs convention
            # ANTs apply_transforms_to_points expects a DataFrame with columns x,y,z
            import pandas as pd
            pts_df = pd.DataFrame({'x': [mr_mm[0]], 'y': [mr_mm[1]], 'z': [mr_mm[2]]})
            warped_pts = ants.apply_transforms_to_points(
                dim=3,
                points=pts_df,
                transformlist=reg['fwdtransforms'],
            )
            pred_mm = np.array([warped_pts['x'].iloc[0], warped_pts['y'].iloc[0], warped_pts['z'].iloc[0]])
            tre_val = float(np.linalg.norm(pred_mm - np.array(us_mm)))
            per_lm[lm_name].append(tre_val)
            tre_list.append(tre_val)
        if tre_list:
            metrics['tre'].append(np.mean(tre_list))
            print(f'  DSC={dsc:.4f}  HD95={hd95:.2f}mm  MSD={msd:.2f}mm  TRE={np.mean(tre_list):.2f}mm')
        else:
            print(f'  DSC={dsc:.4f}  HD95={hd95:.2f}mm  MSD={msd:.2f}mm')
    else:
        print(f'  DSC={dsc:.4f}  HD95={hd95:.2f}mm  MSD={msd:.2f}mm')

    # Save predictions for later evaluation
    case_save_dir = SAVE_DIR / case_id
    case_save_dir.mkdir(exist_ok=True)

    # Save DDF for official metrics computation
    try:
        warp_path = reg['fwdtransforms'][0]
        warp_img = ants.image_read(warp_path, pixeltype='float')
        warp_np = warp_img.numpy()  # (H,W,D,3) in mm
        ddf_vox = warp_np.copy()
        for i in range(3):
            ddf_vox[..., i] /= UREGPRO_SPACING[i]
        np.save(str(case_save_dir / 'ddf.npy'), ddf_vox.astype(np.float32))
    except Exception as e:
        print(f'  Warning: failed to save DDF: {e}')

    # Save warped mask
    nib.save(nib.Nifti1Image(warped_mask_np, np.eye(4)),
             str(case_save_dir / 'moved_mask.nii.gz'))

# ──────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────

print('\n' + '=' * 60)
print(' ANTs SyN + Mattes MI — μ-RegPro Test Results')
print('=' * 60)
print(f'Prostate DSC   : {np.mean(metrics["dsc"]):.4f} ± {np.std(metrics["dsc"]):.4f}')
print(f'Prostate HD95  : {np.mean(metrics["hd95"]):.2f} ± {np.std(metrics["hd95"]):.2f} mm')
print(f'Prostate MSD   : {np.mean(metrics["msd"]):.2f} ± {np.std(metrics["msd"]):.2f} mm')
if metrics['tre']:
    print(f'TRE            : {np.mean(metrics["tre"]):.2f} ± {np.std(metrics["tre"]):.2f} mm')
    for lm in LANDMARK_NAMES:
        if per_lm[lm]:
            print(f'  {lm:10s}: {np.mean(per_lm[lm]):.2f} ± {np.std(per_lm[lm]):.2f} mm')
print('=' * 60)

# Save updated results
out = PROJECT_ROOT / 'results' / 'test_set' / 'baselines' / 'test_ants.json'
results = {
    'method': 'ANTs SyN (Mattes MI)',
    'split': 'test', 'n_cases': len(test_cases),
    'summary': {
        'dsc_mean': float(np.mean(metrics['dsc'])), 'dsc_std': float(np.std(metrics['dsc'])),
        'hd95_mean': float(np.mean(metrics['hd95'])), 'hd95_std': float(np.std(metrics['hd95'])),
        'msd_mean': float(np.mean(metrics['msd'])), 'msd_std': float(np.std(metrics['msd'])),
        'tre_mean': float(np.mean(metrics['tre'])) if metrics['tre'] else None,
        'tre_std': float(np.std(metrics['tre'])) if metrics['tre'] else None,
    },
    'per_landmark_tre': {lm: {'mean': float(np.mean(per_lm[lm])), 'std': float(np.std(per_lm[lm]))}
                         for lm in LANDMARK_NAMES if per_lm[lm]},
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2))
print(f'\n✓ Results saved: {out}')
print(f'✓ Predictions saved to: {SAVE_DIR}')
