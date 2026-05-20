"""
infer_dinoreg.py — DINO-Reg 跨模态配准推理脚本 (MRI-TRUS 适配)

DINO-Reg: Training-free multi-modal registration using DINOv2 features + ConvexAdam
TMI 2025, Won OncoReg Challenge

运行:
  cd /root/autodl-tmp/Project_miccai
  XFORMERS_DISABLED=1 conda run -n mic python pipelines/DINO-Reg-main/infer_dinoreg.py
"""

import os
import sys
import json
import time
import numpy as np
import torch
import nibabel as nib
from pathlib import Path
from scipy.ndimage import map_coordinates
from skimage.transform import resize

# ── 环境设置 ──
os.environ['XFORMERS_DISABLED'] = '1'  # 禁用 xformers，使用标准 attention

# 设置工作目录到 DINO-Reg 项目根
DINOREG_DIR = Path(__file__).resolve().parent
os.chdir(str(DINOREG_DIR))
sys.path.insert(0, str(DINOREG_DIR))

# ── 路径配置 ──
PROJECT_ROOT = DINOREG_DIR.parent.parent
CROP_VAL_DIR = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'val'
SAVE_DIR     = DINOREG_DIR / 'predictions'
SAVE_DIR.mkdir(parents=True, exist_ok=True)

UREGPRO_SPACING = np.array([0.75, 0.75, 1.25])
LANDMARK_NAMES  = ['apex', 'base', 'lesion', 'urethra']

# DINO-Reg 配置
FEAT_SIZE = (80, 80)   # 较小的 feature size，适合 128x128 输入
NUM_ITER = 500         # ConvexAdam Adam 迭代数
LR = 3
SMOOTH_WEIGHT = 2
ITER_SMOOTH_KERNEL = 7
ITER_SMOOTH_NUM = 5
FINAL_UPSAMPLE = 1
FM_DOWNSAMPLE = 1
REG_FEATURE_DIM = 24
USE_MASK = True

# ── MONAI metrics ──
from monai.metrics import (
    compute_dice,
    compute_hausdorff_distance,
    compute_average_surface_distance,
)


def compute_jac_neg(ddf_np):
    """ddf_np: (H, W, D, 3) → fraction of |J|<0"""
    ddf = ddf_np[np.newaxis]
    D_y = ddf[:, 1:, :-1, :-1, :] - ddf[:, :-1, :-1, :-1, :]
    D_x = ddf[:, :-1, 1:, :-1, :] - ddf[:, :-1, :-1, :-1, :]
    D_z = ddf[:, :-1, :-1, 1:, :] - ddf[:, :-1, :-1, :-1, :]
    D1 = (D_x[..., 0]+1)*((D_y[..., 1]+1)*(D_z[..., 2]+1) - D_z[..., 1]*D_y[..., 2])
    D2 = D_x[..., 1]*(D_y[..., 0]*(D_z[..., 2]+1) - D_y[..., 2]*D_x[..., 0])
    D3 = D_x[..., 2]*(D_y[..., 0]*D_z[..., 1] - (D_y[..., 1]+1)*D_z[..., 0])
    jac = D1 - D2 + D3
    return float((jac < 0).sum() / jac.size)


def warp_landmarks_disp(disp_np, landmarks_mm, spacing):
    """
    disp_np: (H, W, D, 3) displacement in voxels (pull-type from DINO-Reg)
    DINO-Reg output: disp_field[x] gives the displacement from fixed voxel x to moving voxel
    i.e. warped_moving(x) = moving(x + disp(x))
    So: moving_lm → fixed_lm: fixed = moving - disp(moving)
    """
    results = {}
    for lm_name, mm_coords in landmarks_mm.items():
        vox = np.array(mm_coords) / spacing
        disp = np.array([
            map_coordinates(disp_np[..., i], vox.reshape(3, 1), order=1)[0]
            for i in range(3)
        ])
        pred_vox = vox - disp
        pred_mm = pred_vox * spacing
        results[lm_name] = pred_mm
    return results


def MR_normalize(image_data, quantile=97):
    """Normalize MR/US image to [0, max_quantile]"""
    max_val = np.percentile(image_data, quantile)
    image_data = np.clip(image_data, image_data.min(), max_val)
    denom = max_val - image_data.min()
    if denom > 0:
        image_data = (image_data - image_data.min()) / denom
    return image_data


# ──────────────────────────────────────────────────────────────
# 加载 DINOv2 模型
# ──────────────────────────────────────────────────────────────

print("Loading DINO-Reg model ...")
from dinov2.eval.setup import build_model_for_eval
from dinov2.configs import load_and_merge_config

PATCH_SIZE = 14
EMBED_DIM = 1024
DEVICE_ID = 0

conf_fn = f'{DINOREG_DIR}/dinov2/configs/eval/vitl14_reg4_pretrain'
model_fn = f'{DINOREG_DIR}/models/dinov2/dinov2_vitl14_reg4_pretrain.pth'
model_url = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth'

if not os.path.exists(model_fn):
    import urllib.request
    os.makedirs(os.path.dirname(model_fn), exist_ok=True)
    print(f"Downloading DINOv2 ViT-L/14 from {model_url} ...")
    urllib.request.urlretrieve(model_url, model_fn)
    print("Download complete.")

conf = load_and_merge_config(conf_fn)
dino_model = build_model_for_eval(conf, model_fn)
dino_model.to(device=torch.device('cuda', DEVICE_ID))
dino_model.eval()
print("DINOv2 model loaded.")

# Feature extraction settings
IMG_SIZE = (PATCH_SIZE * FEAT_SIZE[0], PATCH_SIZE * FEAT_SIZE[1])
FEATURE_H = FEAT_SIZE[0]
FEATURE_W = FEAT_SIZE[1]


def extract_dinov2_feature(input_arr_2d):
    """Extract DINOv2 features from a 2D slice (H, W, 3)"""
    input_rgb = input_arr_2d[np.newaxis, :, :, :]
    input_tensor = torch.tensor(np.transpose(input_rgb, [0, 3, 1, 2]), dtype=torch.float32)
    with torch.no_grad():
        features = dino_model.forward_features(
            input_tensor.to(device=torch.device('cuda', DEVICE_ID))
        )['x_norm_patchtokens'].detach().cpu().numpy()
    return features


def encode_3D_gap(input_arr, gap=3):
    """Encode a 3D volume slice-by-slice with gap interpolation"""
    imageH, imageW, slice_num = input_arr.shape

    # Resize to match feature extraction size
    resized = resize(input_arr, (IMG_SIZE[0], IMG_SIZE[1], slice_num), anti_aliasing=True)

    img_feature = np.zeros([FEATURE_H * FEATURE_W, slice_num, EMBED_DIM])
    encoding_slice_idx = list(range(0, slice_num - 1, gap))
    encoding_slice_idx.append(slice_num - 1)

    prev_slice = 0
    for slice_id in encoding_slice_idx:
        input_slice = resized[:, :, slice_id, np.newaxis]
        input_slice = np.repeat(input_slice, 3, axis=2)
        feature = extract_dinov2_feature(input_slice)
        import einops
        feature = einops.rearrange(feature, '1 n c -> n c')
        img_feature[:, slice_id, :] = feature

        # Interpolate skipped slices
        if slice_id > 0 and slice_id < slice_num - 1:
            for i in range(1, gap):
                sid = slice_id - i
                if sid >= 0:
                    feat_gap = (feature * (gap - i) + img_feature[:, prev_slice, :] * i) / gap
                    img_feature[:, sid, :] = feat_gap
        elif slice_id == slice_num - 1:
            last_gap = slice_num - encoding_slice_idx[-2]
            for i in range(1, last_gap):
                sid = slice_num - i
                if sid < slice_num:
                    feat_gap = (feature * (last_gap - i) + img_feature[:, prev_slice, :] * i) / last_gap
                    img_feature[:, sid, :] = feat_gap
        prev_slice = slice_id

    return img_feature.reshape([FEATURE_H * FEATURE_W * slice_num, EMBED_DIM])


# Import ConvexAdam 3D
from utils.convexAdam_3D import convex_adam_3d_param
from utils.img_operations import (
    remove_uniform_intensity_slices, pca_lowrank_transform,
    extract_lung_mask, warp_arr,
)


# ──────────────────────────────────────────────────────────────
# 推理循环
# ──────────────────────────────────────────────────────────────

val_cases = sorted([d.name for d in CROP_VAL_DIR.iterdir() if d.is_dir()])
print(f"\nVal cases ({len(val_cases)}): {val_cases}")
print(f"Config: feat_size={FEAT_SIZE}, num_iter={NUM_ITER}, lr={LR}, smooth={SMOOTH_WEIGHT}\n")

metrics = {
    'dsc': [], 'hd95': [], 'msd': [], 'jac': [],
    'tre': [], 'tre_apex': [], 'tre_base': [],
    'tre_lesion': [], 'tre_urethra': [],
}

for case_id in val_cases:
    case_dir = CROP_VAL_DIR / case_id
    print(f"\n{'='*55}")
    print(f"[{case_id}] registering ...")
    t0 = time.time()

    # Load images (H, W, D)
    fixed_np  = nib.load(str(case_dir / 'fixed.nii.gz')).get_fdata().astype(np.float32)   # TRUS
    moving_np = nib.load(str(case_dir / 'moving.nii.gz')).get_fdata().astype(np.float32)   # MRI
    fixed_mask_np  = nib.load(str(case_dir / 'fixed_mask.nii.gz')).get_fdata().astype(np.float32)
    moving_mask_np = nib.load(str(case_dir / 'moving_mask.nii.gz')).get_fdata().astype(np.float32)

    # Preprocessing: MR normalize for both modalities
    fix_proc = MR_normalize(fixed_np.copy())
    mov_proc = MR_normalize(moving_np.copy())

    # Remove uniform slices from fixed (TRUS may have blank slices)
    _, slices_to_keep = remove_uniform_intensity_slices(fix_proc)
    fix_chunked = fix_proc[:, :, slices_to_keep]
    mov_chunked = mov_proc[:, :, slices_to_keep]
    orig_chunked_shape = fix_chunked.shape

    # Build masks for PCA
    mask_fix_chunked = fixed_mask_np[:, :, slices_to_keep]
    mask_mov_chunked = moving_mask_np[:, :, slices_to_keep]

    # Encode 3D volumes slice-by-slice
    print("  Encoding fixed (TRUS) ...")
    fix_feature = encode_3D_gap(fix_chunked, gap=3)
    print("\n  Encoding moving (MRI) ...")
    mov_feature = encode_3D_gap(mov_chunked, gap=3)
    print()

    feat_sliceNum = fix_chunked.shape[2]

    # Mask-based PCA
    if USE_MASK:
        mask_fix_resized = resize(mask_fix_chunked, (FEATURE_H, FEATURE_W, feat_sliceNum), anti_aliasing=True)
        mask_mov_resized = resize(mask_mov_chunked, (FEATURE_H, FEATURE_W, feat_sliceNum), anti_aliasing=True)
        mask_fix_flat = (mask_fix_resized > 0.5).flatten().astype(bool)
        mask_mov_flat = (mask_mov_resized > 0.5).flatten().astype(bool)

        mov_feat_masked = mov_feature[mask_mov_flat, :]
        fix_feat_masked = fix_feature[mask_fix_flat, :]
    else:
        mov_feat_masked = mov_feature
        fix_feat_masked = fix_feature

    # PCA
    print(f"  PCA: {mov_feat_masked.shape[0]+fix_feat_masked.shape[0]} points, {EMBED_DIM} → {REG_FEATURE_DIM} dims")
    all_features = np.concatenate([mov_feat_masked, fix_feat_masked], axis=0)
    reduced_patches, _ = pca_lowrank_transform(all_features, REG_FEATURE_DIM)
    reduced_patches = reduced_patches.numpy() if hasattr(reduced_patches, 'numpy') else np.array(reduced_patches)

    if USE_MASK:
        n_total = FEATURE_H * FEATURE_W * feat_sliceNum
        mov_pca = np.zeros((n_total, REG_FEATURE_DIM), dtype='float32')
        fix_pca = np.zeros((n_total, REG_FEATURE_DIM), dtype='float32')
        n_mov = mask_mov_flat.sum()
        mov_pca[mask_mov_flat, :] = reduced_patches[:n_mov, :]
        fix_pca[mask_fix_flat, :] = reduced_patches[n_mov:, :]
        mov_pca = mov_pca.reshape([FEATURE_H, FEATURE_W, feat_sliceNum, -1])
        fix_pca = fix_pca.reshape([FEATURE_H, FEATURE_W, feat_sliceNum, -1])
    else:
        n = FEATURE_H * FEATURE_W * feat_sliceNum
        mov_pca = reduced_patches[:n].reshape([FEATURE_H, FEATURE_W, feat_sliceNum, -1])
        fix_pca = reduced_patches[n:].reshape([FEATURE_H, FEATURE_W, feat_sliceNum, -1])

    # Resize PCA features back to original chunked size
    mov_pca_rescaled = resize(mov_pca, (*orig_chunked_shape, REG_FEATURE_DIM), anti_aliasing=True)
    fix_pca_rescaled = resize(fix_pca, (*orig_chunked_shape, REG_FEATURE_DIM), anti_aliasing=True)

    # Reconstruct full volume (with blank slices as zeros)
    H, W, D = fixed_np.shape
    mov_full = np.zeros((H, W, D, REG_FEATURE_DIM), dtype='float32')
    fix_full = np.zeros((H, W, D, REG_FEATURE_DIM), dtype='float32')
    mov_full[:, :, slices_to_keep, :] = mov_pca_rescaled
    fix_full[:, :, slices_to_keep, :] = fix_pca_rescaled

    # ConvexAdam 3D optimization
    print("  Running ConvexAdam on DINOv2 features ...")
    disp = convex_adam_3d_param(
        fix_full, mov_full,
        loss_func="SSD",
        grid_sp_adam=FM_DOWNSAMPLE,
        lambda_weight=SMOOTH_WEIGHT,
        selected_niter=NUM_ITER,
        lr=LR,
        disp_init=None,
        iter_smooth_kernel=ITER_SMOOTH_KERNEL,
        iter_smooth_num=ITER_SMOOTH_NUM,
        end_smooth_kernel=1,
        final_upsample=FINAL_UPSAMPLE,
    )

    # disp shape: (H, W, D, 3) or (3, H, W, D) — check
    if isinstance(disp, torch.Tensor):
        disp = disp.cpu().numpy()
    if disp.shape[0] == 3 and disp.shape[0] != disp.shape[-1]:
        disp = np.moveaxis(disp, 0, -1)  # (3, H, W, D) → (H, W, D, 3)

    print(f"  Done in {time.time()-t0:.1f}s. Disp shape: {disp.shape}")

    # Warp moving mask
    disp_3first = np.moveaxis(disp, -1, 0)  # (3, H, W, D) for warp_arr
    warped_mask_np = warp_arr(moving_mask_np, disp_3first)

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
    jac_neg = compute_jac_neg(disp)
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
                pred = warp_landmarks_disp(disp, {lm_name: mr_mm}, UREGPRO_SPACING)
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

    # Save warped MRI
    warped_mri = warp_arr(moving_np, disp_3first)
    nib.save(nib.Nifti1Image(warped_mri.astype(np.float32), np.eye(4)),
             str(SAVE_DIR / f'{case_id}_warped_mri.nii.gz'))

# ──────────────────────────────────────────────────────────────
# 汇总
# ──────────────────────────────────────────────────────────────

print('\n' + '=' * 60)
print(' DINO-Reg — μ-RegPro Val Results')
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

print(f'\nConfig: feat_size={FEAT_SIZE}, num_iter={NUM_ITER}, lr={LR}')
print('=' * 60)
