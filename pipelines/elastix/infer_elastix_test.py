"""
infer_elastix.py — Elastix B-spline + Mattes MI baseline for MRI-TRUS registration

Elastix is a classic B-spline registration toolkit. We use Mattes MI for
cross-modal registration, with multi-resolution B-spline optimization.

Axis handling (ITK v5.4.5 via itk-elastix):
  itk.image_from_array(np_HWD) → ITK image
  itk.array_from_image(elastix_result) → reversed axes → transpose(2,1,0) to get back HWD
  DDF components: ITK (x, y, z) = numpy (reversed) → need component reversal too

For point warping:
  DDF is pull-type: warped_moving(x_f) = moving(x_f + ddf(x_f))
  For moving→fixed mapping: x_fixed ≈ x_moving - ddf(x_moving) (approximate inverse)

Run:
  conda run -n mic python pipelines/elastix/infer_elastix.py
"""

import json
import numpy as np
import nibabel as nib
import itk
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

UREGPRO_SPACING = np.array([0.75, 0.75, 1.25])   # (H, W, D) mm/voxel
ITK_SPACING = [float(UREGPRO_SPACING[0]), float(UREGPRO_SPACING[1]), float(UREGPRO_SPACING[2])]
LANDMARK_NAMES = ['apex', 'base', 'lesion', 'urethra']


def make_elastix_params():
    """Create Elastix B-spline parameter map with Mattes MI for cross-modal."""
    param = itk.ParameterObject.New()
    bsp = param.GetDefaultParameterMap('bspline')
    bsp['Metric'] = ['AdvancedMattesMutualInformation']
    bsp['MaximumNumberOfIterations'] = ['500']
    bsp['NumberOfResolutions'] = ['4']
    bsp['FinalGridSpacingInPhysicalUnits'] = ['8']
    bsp['ImageSampler'] = ['RandomCoordinate']
    bsp['NumberOfSpatialSamples'] = ['2048']
    bsp['NewSamplesEveryIteration'] = ['true']
    bsp['NumberOfHistogramBins'] = ['32']
    bsp['WriteResultImage'] = ['true']
    param.AddParameterMap(bsp)
    return param


def itk_result_to_numpy(itk_img):
    """Convert Elastix result image to numpy (H, W, D).

    Elastix allocates results in ITK memory layout, so array_from_image
    returns reversed axes. Transpose (2,1,0) restores numpy order.
    """
    arr = itk.array_from_image(itk_img)
    return arr.transpose(2, 1, 0)


# ──────────────────────────────────────────────────────────────
# Scan val cases
# ──────────────────────────────────────────────────────────────

test_cases = sorted([d.name for d in CROP_TEST_DIR.iterdir() if d.is_dir()])
print(f"Elastix B-spline + Mattes MI — μ-RegPro Test ({len(test_cases)} cases)")
print(f"Spacing (H,W,D): {UREGPRO_SPACING}\n")

metrics = {
    'dsc': [], 'hd95': [], 'msd': [], 'jac_neg': [], 'tre': [],
}
per_lm = {n: [] for n in LANDMARK_NAMES}


def warp_landmarks_ddf(ddf_np, landmarks_mm, spacing):
    """Pull-type DDF: p_fixed ≈ p_moving - ddf(p_moving)
    ddf_np: (H, W, D, 3) in mm
    """
    from scipy.ndimage import map_coordinates
    results = {}
    for lm_name, mm_coords in landmarks_mm.items():
        vox = np.array(mm_coords) / spacing
        # DDF is in mm, convert to voxel displacement for interpolation
        disp_mm = np.array([
            map_coordinates(ddf_np[..., i], vox.reshape(3, 1), order=1)[0]
            for i in range(3)
        ])
        disp_vox = disp_mm / spacing
        pred_vox = vox - disp_vox
        pred_mm = pred_vox * spacing
        results[lm_name] = pred_mm
    return results

# ──────────────────────────────────────────────────────────────
# Inference loop
# ──────────────────────────────────────────────────────────────

for case_id in test_cases:
    case_dir = CROP_TEST_DIR / case_id
    print(f"\n{'='*55}")
    print(f"[{case_id}] registering ...")

    # Load as numpy (H, W, D)
    mri_np       = nib.load(str(case_dir / 'moving.nii.gz')).get_fdata().astype(np.float32)
    trus_np      = nib.load(str(case_dir / 'fixed.nii.gz')).get_fdata().astype(np.float32)
    mri_mask_np  = nib.load(str(case_dir / 'moving_mask.nii.gz')).get_fdata().astype(np.float32)
    trus_mask_np = nib.load(str(case_dir / 'fixed_mask.nii.gz')).get_fdata().astype(np.float32)

    # Convert to ITK images
    fixed_itk  = itk.image_from_array(trus_np.astype(np.float32))
    moving_itk = itk.image_from_array(mri_np.astype(np.float32))
    mask_itk   = itk.image_from_array(mri_mask_np.astype(np.float32))
    for img in [fixed_itk, moving_itk, mask_itk]:
        img.SetSpacing(ITK_SPACING)

    # Run Elastix registration
    param = make_elastix_params()
    result_itk, transform_params = itk.elastix_registration_method(
        fixed_itk, moving_itk, parameter_object=param
    )

    # Warp mask using transformix
    warped_mask_itk = itk.transformix_filter(mask_itk, transform_params)

    # Convert results to numpy (H, W, D)
    warped_mask_np = itk_result_to_numpy(warped_mask_itk)
    warped_mri_np  = itk_result_to_numpy(result_itk)

    # Get DDF for Jacobian computation
    ddf_itk = itk.transformix_deformation_field(moving_itk, transform_params)
    ddf_raw = itk.array_from_image(ddf_itk)
    ddf_np = ddf_raw.transpose(2, 1, 0, 3)  # (H, W, D, 3)

    # ── DSC ──────────────────────────────────────────────────
    wm_t = torch.tensor(warped_mask_np > 0.5).float().unsqueeze(0).unsqueeze(0)
    tm_t = torch.tensor(trus_mask_np   > 0.5).float().unsqueeze(0).unsqueeze(0)

    dsc = compute_dice(y_pred=wm_t, y=tm_t, include_background=False).mean().item()
    metrics['dsc'].append(dsc)

    # ── HD95 ─────────────────────────────────────────────────
    hd95 = compute_hausdorff_distance(
        y_pred=wm_t, y=tm_t, include_background=False, percentile=95,
        spacing=UREGPRO_SPACING.tolist(),
    ).mean().item()
    metrics['hd95'].append(hd95)

    # ── MSD ──────────────────────────────────────────────────
    msd = compute_average_surface_distance(
        y_pred=wm_t, y=tm_t, include_background=False, symmetric=True,
        spacing=UREGPRO_SPACING.tolist(),
    ).mean().item()
    metrics['msd'].append(msd)

    # ── Jacobian determinant ─────────────────────────────────
    # Compute |J|<0 (folding voxels)
    def compute_jac_neg(ddf_np):
        """ddf_np: (H, W, D, 3) in mm → fraction of |J|<0"""
        # Convert mm to voxels
        ddf_vox = ddf_np / UREGPRO_SPACING.reshape(1, 1, 1, 3)
        ddf = ddf_vox[np.newaxis]
        D_y = ddf[:, 1:, :-1, :-1, :] - ddf[:, :-1, :-1, :-1, :]
        D_x = ddf[:, :-1, 1:, :-1, :] - ddf[:, :-1, :-1, :-1, :]
        D_z = ddf[:, :-1, :-1, 1:, :] - ddf[:, :-1, :-1, :-1, :]
        D1 = (D_x[..., 0]+1)*((D_y[..., 1]+1)*(D_z[..., 2]+1) - D_z[..., 1]*D_y[..., 2])
        D2 = D_x[..., 1]*(D_y[..., 0]*(D_z[..., 2]+1) - D_y[..., 2]*D_x[..., 0])
        D3 = D_x[..., 2]*(D_y[..., 0]*D_z[..., 1] - (D_y[..., 1]+1)*D_z[..., 0])
        jac = D1 - D2 + D3
        return float((jac < 0).sum() / jac.size)

    jac_neg = compute_jac_neg(ddf_np)
    metrics['jac_neg'].append(jac_neg)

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
        warped_mr = warp_landmarks_ddf(ddf_np, mr_coords, UREGPRO_SPACING)
        for lm_name in LANDMARK_NAMES:
            if lm_name in warped_mr and lm_name in us_coords:
                err = float(np.linalg.norm(
                    np.array(warped_mr[lm_name]) - np.array(us_coords[lm_name])
                ))
                per_lm[lm_name].append(err)
                tre_list.append(err)
    if tre_list:
        metrics['tre'].append(float(np.mean(tre_list)))
    tre_str = f'{np.mean(tre_list):.2f}mm' if tre_list else 'N/A'
    print(f'  DSC={dsc:.4f}  HD95={hd95:.2f}mm  MSD={msd:.2f}mm  |J|<0={jac_neg:.4f}  TRE={tre_str}')

    # Save warped MRI
    nib.save(nib.Nifti1Image(warped_mri_np.astype(np.float32), np.eye(4)),
             str(SAVE_DIR / f'{case_id}_warped_mri.nii.gz'))

# ──────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────

print('\n' + '=' * 60)
print(' Elastix B-spline + Mattes MI — μ-RegPro Test Results')
print('=' * 60)
print(f'Prostate DSC   : {np.mean(metrics["dsc"]):.4f} ± {np.std(metrics["dsc"]):.4f}')
print(f'Prostate HD95  : {np.mean(metrics["hd95"]):.2f} ± {np.std(metrics["hd95"]):.2f} mm')
print(f'Prostate MSD   : {np.mean(metrics["msd"]):.2f} ± {np.std(metrics["msd"]):.2f} mm')
print(f'|J|<0          : {np.mean(metrics["jac_neg"]):.4f} ± {np.std(metrics["jac_neg"]):.4f}')
if metrics['tre']:
    print(f'TRE            : {np.mean(metrics["tre"]):.2f} ± {np.std(metrics["tre"]):.2f} mm')
    for lm in LANDMARK_NAMES:
        if per_lm[lm]:
            print(f'  {lm:10s}: {np.mean(per_lm[lm]):.2f} ± {np.std(per_lm[lm]):.2f} mm')
print('=' * 60)

# Save results
out = PROJECT_ROOT / 'results' / 'test_set' / 'baselines' / 'test_elastix.json'
out.parent.mkdir(parents=True, exist_ok=True)
results = {
    'method': 'Elastix B-spline (Mattes MI)',
    'split': 'test', 'n_cases': len(test_cases),
    'summary': {
        'dsc_mean': float(np.nanmean(metrics['dsc'])), 'dsc_std': float(np.nanstd(metrics['dsc'])),
        'hd95_mean': float(np.nanmean(metrics['hd95'])), 'hd95_std': float(np.nanstd(metrics['hd95'])),
        'msd_mean': float(np.nanmean(metrics['msd'])), 'msd_std': float(np.nanstd(metrics['msd'])),
        'neg_jac_pct_mean': float(np.mean(metrics['jac_neg'])*100),
        'neg_jac_pct_std': float(np.std(metrics['jac_neg'])*100),
        'tre_mean': float(np.mean(metrics['tre'])) if metrics['tre'] else None,
        'tre_std': float(np.std(metrics['tre'])) if metrics['tre'] else None,
    },
    'per_landmark_tre': {lm: {'mean': float(np.mean(per_lm[lm])), 'std': float(np.std(per_lm[lm]))}
                         for lm in LANDMARK_NAMES if per_lm[lm]},
}
out.write_text(json.dumps(results, indent=2))
print(f'\nSaved: {out}')
