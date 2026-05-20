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
CROP_VAL_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'val'
SAVE_DIR     = Path(__file__).parent / 'predictions'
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

val_cases = sorted([d.name for d in CROP_VAL_DIR.iterdir() if d.is_dir()])
print(f"Elastix B-spline + Mattes MI — μ-RegPro Val ({len(val_cases)} cases)")
print(f"Spacing (H,W,D): {UREGPRO_SPACING}\n")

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

    # Get DDF for TRE
    ddf_itk = itk.transformix_deformation_field(moving_itk, transform_params)
    ddf_raw = itk.array_from_image(ddf_itk)  # reversed axes + 3 components
    # Transpose spatial dims to match numpy (H, W, D)
    # Components stay in ITK order (x→dim0→H after transpose, y→W, z→D)
    ddf_np = ddf_raw.transpose(2, 1, 0, 3)
    # Now ddf_np shape: (H, W, D, 3) with displacement components in mm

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

    # ── TRE ──────────────────────────────────────────────────
    # DDF is pull-type: x_moving = x_fixed + ddf(x_fixed)
    # Approximate inverse: x_fixed ≈ x_moving - ddf(x_moving)
    lm_path   = case_dir / 'landmarks.json'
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

            mr_vox = np.array(mr_mm) / UREGPRO_SPACING
            # Sample DDF at moving landmark voxel location
            disp = np.array([
                map_coordinates(ddf_np[..., c], mr_vox.reshape(3, 1), order=1)[0]
                for c in range(3)
            ])
            pred_mm = np.array(mr_mm) - disp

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
    nib.save(nib.Nifti1Image(warped_mri_np.astype(np.float32), np.eye(4)),
             str(SAVE_DIR / f'{case_id}_warped_mri.nii.gz'))

# ──────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────

print('\n' + '=' * 60)
print(' Elastix B-spline + Mattes MI — μ-RegPro Val Results')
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
