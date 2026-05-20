"""
infer_convexadam_test_v2.py — ConvexAdam v2 with improved config:
  - use_mask=True (prostate ROI focused)
  - mind_r=3, mind_d=3 (CuRIOUS MRI-US recommendation)
  - disp_hw=6 (larger search window)

Goal: close the -20% DSC gap vs μ-RegPro paper baselines.
"""
import json
from pathlib import Path
import numpy as np
import torch
import nibabel as nib
from convexAdam.convex_adam_MIND import convex_adam_pt
from convexAdam.apply_convex import apply_convex
from scipy.ndimage import map_coordinates
from monai.metrics import (
    compute_dice, compute_hausdorff_distance, compute_average_surface_distance,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CROP_TEST_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'test'
SAVE_DIR = Path(__file__).parent / 'predictions_test_v2'
SAVE_DIR.mkdir(parents=True, exist_ok=True)
SPACING = np.array([0.75, 0.75, 1.25])
LM_NAMES = ['apex', 'base', 'lesion', 'urethra']

# Improved config (CuRIOUS MRI-US style + masks)
CFG = dict(mind_r=3, mind_d=3, grid_sp=6, disp_hw=6,
           lambda_weight=1.25, selected_niter=80, ic=True, use_mask=True)


def jac_neg(d):
    d = d[np.newaxis]
    Dy = d[:,1:,:-1,:-1] - d[:,:-1,:-1,:-1]
    Dx = d[:,:-1,1:,:-1] - d[:,:-1,:-1,:-1]
    Dz = d[:,:-1,:-1,1:] - d[:,:-1,:-1,:-1]
    D1 = (Dx[...,0]+1)*((Dy[...,1]+1)*(Dz[...,2]+1) - Dz[...,1]*Dy[...,2])
    D2 = Dx[...,1]*(Dy[...,0]*(Dz[...,2]+1) - Dy[...,2]*Dx[...,0])
    D3 = Dx[...,2]*(Dy[...,0]*Dz[...,1] - (Dy[...,1]+1)*Dz[...,0])
    j = D1 - D2 + D3
    return float((j<0).sum() / j.size)


def warp_landmarks(ddf_np, landmarks_mm, spacing):
    """Pull-type DDF: p_fixed ≈ p_moving - ddf(p_moving)"""
    results = {}
    for lm_name, mm_coords in landmarks_mm.items():
        vox = np.array(mm_coords) / spacing
        disp = np.array([
            map_coordinates(ddf_np[..., i], vox.reshape(3, 1), order=1)[0]
            for i in range(3)
        ])
        pred_vox = vox - disp
        pred_mm = pred_vox * spacing
        results[lm_name] = pred_mm
    return results


cases = sorted([d.name for d in CROP_TEST_DIR.iterdir() if d.is_dir()])
print(f"ConvexAdam v2 (use_mask + bigger MIND/disp_hw) on {len(cases)} test cases")
print(f"Config: {CFG}\n")

m = {'dsc':[], 'hd95':[], 'msd':[], 'jac':[], 'tre':[]}
per_lm = {n: [] for n in LM_NAMES}

for case_id in cases:
    cd = CROP_TEST_DIR / case_id
    fixed = nib.load(cd/'fixed.nii.gz').get_fdata().astype(np.float32)
    moving = nib.load(cd/'moving.nii.gz').get_fdata().astype(np.float32)
    fmask = nib.load(cd/'fixed_mask.nii.gz').get_fdata().astype(np.float32)
    mmask = nib.load(cd/'moving_mask.nii.gz').get_fdata().astype(np.float32)

    try:
        disp = convex_adam_pt(
            img_fixed=fixed, img_moving=moving,
            path_fixed_mask=str(cd/'fixed_mask.nii.gz'),
            path_moving_mask=str(cd/'moving_mask.nii.gz'),
            **CFG,
        )
    except Exception as e:
        print(f'  [{case_id}] FAIL: {e}')
        for k in m: m[k].append(float('nan'))
        continue

    disp_np = np.asarray(disp)
    warped = np.asarray(apply_convex(disp=disp_np, moving=mmask))

    wt = torch.tensor(warped>0.5).float()[None,None]
    ft = torch.tensor(fmask>0.5).float()[None,None]
    dsc = compute_dice(y_pred=wt, y=ft, include_background=False).mean().item()
    hd95 = compute_hausdorff_distance(y_pred=wt, y=ft, include_background=False, percentile=95, spacing=SPACING.tolist()).mean().item()
    msd = compute_average_surface_distance(y_pred=wt, y=ft, include_background=False, symmetric=True, spacing=SPACING.tolist()).mean().item()
    jn = jac_neg(disp_np)

    m['dsc'].append(dsc); m['hd95'].append(hd95); m['msd'].append(msd); m['jac'].append(jn)
    print(f'  [{case_id}] DSC={dsc:.4f} HD95={hd95:.2f} MSD={msd:.2f} |J|<0={jn*100:.2f}%', end='')

    # TRE from landmarks
    lm_file = cd / 'landmarks.json'
    if lm_file.exists():
        with open(lm_file) as f:
            lm_data = json.load(f)
        paired = lm_data.get('paired_landmarks', {})
        mr_coords = {n: paired[n]['mr'] for n in LM_NAMES if n in paired and 'mr' in paired[n]}
        us_coords = {n: paired[n]['us'] for n in LM_NAMES if n in paired and 'us' in paired[n]}
        warped_mr = warp_landmarks(disp_np, mr_coords, SPACING)
        tre_list = []
        for lm_name in LM_NAMES:
            if lm_name in warped_mr and lm_name in us_coords:
                err = float(np.linalg.norm(np.array(warped_mr[lm_name]) - np.array(us_coords[lm_name])))
                per_lm[lm_name].append(err)
                tre_list.append(err)
        if tre_list:
            m['tre'].append(np.mean(tre_list))
            print(f' TRE={np.mean(tre_list):.2f}mm', end='')
    print()

    csd = SAVE_DIR / case_id
    csd.mkdir(exist_ok=True)
    nib.save(nib.Nifti1Image(warped.astype(np.float32), np.eye(4)), str(csd/'moved_mask.nii.gz'))
    np.save(str(csd/'ddf.npy'), disp_np)

print('\n' + '='*60)
print('ConvexAdam v2 — Test Set Summary')
print('='*60)
for k in ['dsc','hd95','msd']:
    print(f'  {k:5s}: {np.nanmean(m[k]):.4f} ± {np.nanstd(m[k]):.4f}')
vj = [j for j in m['jac'] if not np.isnan(j)]
print(f'  |J|<0%: {np.mean(vj)*100:.2f} ± {np.std(vj)*100:.2f}')
if m['tre']:
    print(f'  TRE  : {np.mean(m["tre"]):.2f} ± {np.std(m["tre"]):.2f} mm')
    for lm in LM_NAMES:
        if per_lm[lm]:
            print(f'    {lm:10s}: {np.mean(per_lm[lm]):.2f} ± {np.std(per_lm[lm]):.2f} mm')
print('='*60)

summary = {
    'method': 'ConvexAdam v2 (mask+CuRIOUS config)',
    'config': CFG,
    'split': 'test', 'n_cases': len(cases),
    'summary': {
        'dsc_mean': float(np.nanmean(m['dsc'])), 'dsc_std': float(np.nanstd(m['dsc'])),
        'hd95_mean': float(np.nanmean(m['hd95'])), 'hd95_std': float(np.nanstd(m['hd95'])),
        'msd_mean': float(np.nanmean(m['msd'])), 'msd_std': float(np.nanstd(m['msd'])),
        'neg_jac_pct_mean': float(np.mean(vj)*100), 'neg_jac_pct_std': float(np.std(vj)*100),
        'tre_mean': float(np.mean(m['tre'])) if m['tre'] else None,
        'tre_std': float(np.std(m['tre'])) if m['tre'] else None,
    },
    'per_landmark_tre': {lm: {'mean': float(np.mean(per_lm[lm])), 'std': float(np.std(per_lm[lm]))}
                         for lm in LM_NAMES if per_lm[lm]},
}
out = PROJECT_ROOT / 'results' / 'test_set' / 'baselines' / 'test_convexadam_v2.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, indent=2))
print(f'\nSaved: {out}')
