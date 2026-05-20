"""
infer_convexadam_val_v2.py — ConvexAdam v2 on val set for fair comparison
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
CROP_VAL_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'val'
SAVE_DIR = Path(__file__).parent / 'predictions_val_v2'
SAVE_DIR.mkdir(parents=True, exist_ok=True)
SPACING = np.array([0.75, 0.75, 1.25])
LM_NAMES = ['apex', 'base', 'lesion', 'urethra']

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


cases = sorted([d.name for d in CROP_VAL_DIR.iterdir() if d.is_dir()])
print(f"ConvexAdam v2 on {len(cases)} val cases\nConfig: {CFG}\n")

m = {'dsc':[], 'hd95':[], 'msd':[], 'jac':[], 'tre':[]}
per_lm = {n: [] for n in LM_NAMES}

for case_id in cases:
    cd = CROP_VAL_DIR / case_id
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

    # TRE from landmarks
    lm_file = cd / 'landmarks.json'
    if lm_file.exists():
        with open(lm_file) as f:
            lm_data = json.load(f)
        mr_lm = lm_data['paired_landmarks']
        us_lm = lm_data['paired_landmarks']

        # Warp MRI landmarks to TRUS space using DDF
        mr_coords = {n: lm_data['paired_landmarks'][n]['mr'] for n in LM_NAMES
                     if n in lm_data['paired_landmarks']}
        us_coords = {n: lm_data['paired_landmarks'][n]['us'] for n in LM_NAMES
                     if n in lm_data['paired_landmarks']}

        warped_mr = warp_landmarks(disp_np, mr_coords, SPACING)

        tre_list = []
        for lm_name in LM_NAMES:
            if lm_name in warped_mr and lm_name in us_coords:
                err = np.linalg.norm(np.array(warped_mr[lm_name]) - np.array(us_coords[lm_name]))
                per_lm[lm_name].append(err)
                tre_list.append(err)
        if tre_list:
            m['tre'].append(np.mean(tre_list))

    print(f'  [{case_id}] DSC={dsc:.4f} HD95={hd95:.2f} MSD={msd:.2f} |J|<0={jn*100:.2f}% TRE={m["tre"][-1] if m["tre"] else "N/A":.2f}mm')

print('\n' + '='*60)
print('ConvexAdam v2 — Val Set Summary')
print('='*60)
print(f'  DSC  : {np.mean(m["dsc"]):.4f} ± {np.std(m["dsc"]):.4f}')
print(f'  HD95 : {np.mean(m["hd95"]):.2f} ± {np.std(m["hd95"]):.2f}')
print(f'  MSD  : {np.mean(m["msd"]):.2f} ± {np.std(m["msd"]):.2f}')
print(f'  |J|<0: {np.mean(m["jac"])*100:.2f} ± {np.std(m["jac"])*100:.2f}%')
if m['tre']:
    print(f'  TRE  : {np.mean(m["tre"]):.2f} ± {np.std(m["tre"]):.2f} mm')
for lm in LM_NAMES:
    if per_lm[lm]:
        print(f'    {lm}: {np.mean(per_lm[lm]):.2f} ± {np.std(per_lm[lm]):.2f} mm')
print('='*60)
