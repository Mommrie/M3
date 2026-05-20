"""
eval_m2_m3_pipeline.py
======================
Module 2 → Module 3 端到端管线评估。

目的：
    量化 Module 2 predicted landmarks 对 Module 3 配准性能的实际影响。
    对比多种场景：
        A) GT landmarks（Module 3 训练时的上界）
        B) Module 2 predicted landmarks（端到端管线实际性能）
        D) M2 landmarks → TPS prior → M3 residual refinement
    支持 M3 不同深度 (depth=3/4) 和 test-time instance optimization (IO)。

评估逻辑：
    1. Module 3 以 (moving_MRI, fixed_TRUS) 为输入，生成 DDF（不依赖 landmarks）
    2. 可选：IO refinement（50步 test-time optimization）
    3. 将 MRI landmarks 通过 DDF warp 到 TRUS 空间
    4. 计算 warped landmarks 与 GT TRUS landmarks 的 TRE

使用：
    # 基础评估（depth=3, no IO）
    conda run -n mic python scripts/eval_m2_m3_pipeline.py \
        --posthoc_alpha 0.85

    # depth=4 + IO
    conda run -n mic python scripts/eval_m2_m3_pipeline.py \
        --posthoc_alpha 0.85 \
        --m3_ckpt checkpoints/module3_depth4_ncc_mind/best.pth \
        --m3_depth 4 --io_steps 50 --io_lr 0.005 --io_lambda_lm 5.0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from scipy.interpolate import RBFInterpolator
from torch.utils.data import DataLoader

# ──────────────────────────────────────────────────────────────────
# 路径设置
# ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.module_2_feature import build_landmark_predictor, URegProModule2Dataset
from models.module_2_feature.dataset import SPACING as M2_SPACING
from models.module_2_feature.visual_prompting import (
    RigidAligner, compute_heatmap_uncertainty, uncertainty_to_weights,
)

from models.module_3_reg import (
    build_reg_net, evaluate_single, RegistrationEvaluator,
    URegProModule3Dataset, warp_points, warp_image, warp_label,
    LANDMARK_TYPES, SPACING,
)
from models.module_3_reg.instance_optimize import build_instance_optimizer

LANDMARK_NAMES = ['apex', 'base', 'lesion', 'urethra']
IMAGE_SIZE = (128, 128, 64)


# ──────────────────────────────────────────────────────────────────
# Landmark → TPS Prior DDF
# ──────────────────────────────────────────────────────────────────

def landmarks_to_tps_ddf(lm_mri: np.ndarray, lm_trus: np.ndarray,
                          valid_mask: np.ndarray,
                          grid_shape: tuple = IMAGE_SIZE,
                          smoothing: float = 50.0) -> np.ndarray:
    """
    Generate a TPS-based prior DDF from M2 predicted landmark pairs.

    Args:
        lm_mri:   (N, 3) MRI landmark coords in voxel space
        lm_trus:  (N, 3) TRUS landmark coords in voxel space
        valid_mask: (N,) boolean mask for valid landmarks
        grid_shape: (H, W, D)
        smoothing:  TPS smoothing parameter (higher = smoother, more robust to noise)

    Returns:
        ddf: (3, H, W, D) displacement field in voxel units
    """
    # Filter valid landmarks
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < 2:
        return np.zeros((3,) + grid_shape, dtype=np.float32)

    src = lm_mri[valid_idx]     # (K, 3) MRI positions (control points)
    displacements = lm_trus[valid_idx] - src  # (K, 3) displacements

    degree = 1 if len(valid_idx) >= 4 else 0

    H, W, D = grid_shape
    h_coords = np.arange(H, dtype=np.float32)
    w_coords = np.arange(W, dtype=np.float32)
    d_coords = np.arange(D, dtype=np.float32)

    # For efficiency, compute on a coarse grid then upsample
    stride = 4
    h_c = h_coords[::stride]
    w_c = w_coords[::stride]
    d_c = d_coords[::stride]
    grid = np.stack(np.meshgrid(h_c, w_c, d_c, indexing='ij'), axis=-1)
    grid_flat = grid.reshape(-1, 3)

    # TPS interpolation for each axis
    ddf_coarse = np.zeros((3, len(h_c), len(w_c), len(d_c)), dtype=np.float32)
    for axis in range(3):
        interp = RBFInterpolator(
            src, displacements[:, axis],
            kernel='thin_plate_spline',
            smoothing=smoothing,
            degree=degree,
        )
        vals = interp(grid_flat).astype(np.float32)
        ddf_coarse[axis] = vals.reshape(len(h_c), len(w_c), len(d_c))

    # Upsample to full resolution
    ddf_torch = torch.from_numpy(ddf_coarse).unsqueeze(0)  # (1, 3, Hc, Wc, Dc)
    ddf_full = F.interpolate(ddf_torch, size=grid_shape, mode='trilinear',
                              align_corners=True)
    return ddf_full.squeeze(0).numpy()  # (3, H, W, D)


# ──────────────────────────────────────────────────────────────────
# Module 2 推理
# ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_module2_inference(m2_model, m2_loader, device, posthoc_alpha=0.0,
                           confidence_threshold=0.0,
                           uncertainty_method='none',
                           mc_dropout_n=0,
                           adaptive_alpha_threshold=0.0,
                           smooth_alpha_k=0.0,
                           anat_clamp_margin=0.0):
    """
    运行 Module 2 推理，返回每个 val case 的预测 landmark。

    Args:
        posthoc_alpha: if > 0, blend MRI predictions with rigidly-aligned atlas
                       landmarks: lm_mri = alpha * atlas + (1-alpha) * pred
        confidence_threshold: if > 0, use heatmap peak confidence to filter
                              unreliable landmarks. Below-threshold landmarks
                              are replaced with atlas-aligned landmarks (for MRI)
                              or marked invalid (for TRUS).
        uncertainty_method: 'none' | 'variance' | 'entropy' | 'peak_sharpness'
                            If not 'none', compute heatmap uncertainty and return
                            per-landmark weights for IO.
        mc_dropout_n: if > 0, run MC Dropout with N forward passes.
                      Requires model to have dropout layers (dropout > 0).

    Returns:
        dict: {case_id: {
            'pred_lm_mri':  (4, 3) numpy, voxel coords,
            'pred_lm_trus': (4, 3) numpy, voxel coords,
            'gt_lm_mri':    (4, 3) numpy, voxel coords,
            'gt_lm_trus':   (4, 3) numpy, voxel coords,
            'valid_mask':   (4,) numpy bool,
            'confidence_mri':  (4,) numpy float, heatmap peak confidence,
            'confidence_trus': (4,) numpy float, heatmap peak confidence,
            'lm_weights':    (4,) numpy float or None, uncertainty-based IO weights,
            'uncertainty_mri':  (4,) numpy float or None,
            'uncertainty_trus': (4,) numpy float or None,
        }}
    """
    m2_model.eval()
    rigid_aligner = RigidAligner()
    results = {}

    for batch in m2_loader:
        # Module 2 forward
        new_mri      = batch['new_mri'].to(device)
        new_trus     = batch['new_trus'].to(device)
        atlas_mri    = batch['atlas_mri'].to(device)
        atlas_lm_mri = batch['atlas_lm_mri'].to(device)
        atlas_mask   = batch['atlas_mask'].to(device)
        patient_mask = batch['patient_mask'].to(device)

        # DINOv2 features (optional)
        dino_kw = {}
        if 'dino_mri' in batch:
            dino_kw['dino_mri'] = batch['dino_mri'].to(device)
            dino_kw['dino_trus'] = batch['dino_trus'].to(device)
            dino_kw['dino_atlas_mri'] = batch['dino_atlas_mri'].to(device)

        # ── MC Dropout: multiple forward passes with dropout enabled ──
        if mc_dropout_n > 0:
            # Enable dropout at inference time
            _enable_dropout(m2_model)
            mc_preds_mri = []
            mc_preds_trus = []
            for _ in range(mc_dropout_n):
                out_mc = m2_model(new_mri, new_trus, atlas_mri, atlas_lm_mri,
                                   atlas_mask, patient_mask, **dino_kw)
                mc_preds_mri.append(out_mc['lm_mri'][0].cpu().numpy())
                mc_preds_trus.append(out_mc['lm_trus'][0].cpu().numpy())
            m2_model.eval()  # Re-disable dropout

            mc_preds_mri = np.stack(mc_preds_mri, axis=0)    # (N, 4, 3)
            mc_preds_trus = np.stack(mc_preds_trus, axis=0)   # (N, 4, 3)

            # Mean prediction and per-landmark variance
            pred_mri = mc_preds_mri.mean(axis=0)              # (4, 3)
            pred_trus = mc_preds_trus.mean(axis=0)             # (4, 3)
            mc_var_mri = mc_preds_mri.var(axis=0).sum(axis=-1)  # (4,) spatial variance
            mc_var_trus = mc_preds_trus.var(axis=0).sum(axis=-1)

            # Combined uncertainty: sum of MRI and TRUS variance
            mc_uncertainty = mc_var_mri + mc_var_trus  # (4,)

            # Also run a clean forward for heatmaps
            out = m2_model(new_mri, new_trus, atlas_mri, atlas_lm_mri,
                            atlas_mask, patient_mask, **dino_kw)
        else:
            out = m2_model(new_mri, new_trus, atlas_mri, atlas_lm_mri,
                            atlas_mask, patient_mask, **dino_kw)
            pred_mri = out['lm_mri'][0].cpu().numpy()
            pred_trus = out['lm_trus'][0].cpu().numpy()
            mc_uncertainty = None

        # Extract heatmap confidence (peak probability per landmark)
        conf_mri = np.ones(4, dtype=np.float32)
        conf_trus = np.ones(4, dtype=np.float32)
        if 'heatmaps_mri' in out:
            hm_mri = out['heatmaps_mri'][0]   # (N_lm, H, W, D)
            conf_mri = hm_mri.view(hm_mri.shape[0], -1).max(dim=-1).values.cpu().numpy()
        if 'heatmaps_trus' in out:
            hm_trus = out['heatmaps_trus'][0]
            conf_trus = hm_trus.view(hm_trus.shape[0], -1).max(dim=-1).values.cpu().numpy()

        # ── Heatmap-based uncertainty ──
        heatmap_unc_mri = None
        heatmap_unc_trus = None
        lm_weights = None

        if uncertainty_method != 'none':
            if 'heatmaps_mri' in out:
                unc_mri = compute_heatmap_uncertainty(
                    out['heatmaps_mri'], method=uncertainty_method)
                heatmap_unc_mri = unc_mri[0].cpu().numpy()  # (4,)
            if 'heatmaps_trus' in out:
                unc_trus = compute_heatmap_uncertainty(
                    out['heatmaps_trus'], method=uncertainty_method)
                heatmap_unc_trus = unc_trus[0].cpu().numpy()  # (4,)

            # Combined uncertainty (MRI + TRUS)
            if heatmap_unc_mri is not None and heatmap_unc_trus is not None:
                combined_unc = heatmap_unc_mri + heatmap_unc_trus
            elif heatmap_unc_mri is not None:
                combined_unc = heatmap_unc_mri
            else:
                combined_unc = heatmap_unc_trus if heatmap_unc_trus is not None else np.ones(4)

            # Add MC dropout uncertainty if available
            if mc_uncertainty is not None:
                combined_unc = combined_unc + mc_uncertainty

            # Convert to weights: high uncertainty → low weight
            combined_unc_t = torch.from_numpy(combined_unc).unsqueeze(0).float()
            lm_weights = uncertainty_to_weights(combined_unc_t, normalize=True)
            lm_weights = lm_weights[0].numpy()  # (4,)
        elif mc_uncertainty is not None:
            # MC dropout only (no heatmap uncertainty)
            combined_unc_t = torch.from_numpy(mc_uncertainty).unsqueeze(0).float()
            lm_weights = uncertainty_to_weights(combined_unc_t, normalize=True)
            lm_weights = lm_weights[0].numpy()  # (4,)

        # Apply post-hoc atlas blending (with proper rigid alignment)
        aligned_atlas_np = None
        if posthoc_alpha > 0 or confidence_threshold > 0:
            aligned_atlas, _ = rigid_aligner(atlas_lm_mri, atlas_mask, patient_mask)
            aligned_atlas_np = aligned_atlas[0].cpu().numpy()

        if posthoc_alpha > 0:
            if smooth_alpha_k > 0 and aligned_atlas_np is not None:
                # Smooth adaptive alpha: alpha decays exponentially with disagreement
                spacing = np.array([0.75, 0.75, 1.25])
                for i in range(pred_mri.shape[0]):
                    diff_mm = (pred_mri[i] - aligned_atlas_np[i]) * spacing
                    disagree_mm = np.sqrt((diff_mm ** 2).sum())
                    alpha_i = posthoc_alpha * np.exp(-smooth_alpha_k * disagree_mm)
                    pred_mri[i] = alpha_i * aligned_atlas_np[i] + (1 - alpha_i) * pred_mri[i]
            elif adaptive_alpha_threshold > 0 and aligned_atlas_np is not None:
                # Per-landmark adaptive alpha based on model-atlas disagreement
                spacing = np.array([0.75, 0.75, 1.25])
                for i in range(pred_mri.shape[0]):
                    diff_mm = np.abs((pred_mri[i] - aligned_atlas_np[i]) * spacing)
                    disagree_mm = np.sqrt((diff_mm ** 2).sum())
                    if disagree_mm > adaptive_alpha_threshold:
                        alpha_i = 0.0  # Trust model when atlas is clearly wrong
                    else:
                        alpha_i = posthoc_alpha
                    pred_mri[i] = alpha_i * aligned_atlas_np[i] + (1 - alpha_i) * pred_mri[i]
            else:
                pred_mri = posthoc_alpha * aligned_atlas_np + (1 - posthoc_alpha) * pred_mri

        # Confidence-based outlier filtering
        if mc_dropout_n == 0:
            pred_trus = out['lm_trus'][0].cpu().numpy()
        if confidence_threshold > 0:
            for i in range(4):
                if conf_mri[i] < confidence_threshold and aligned_atlas_np is not None:
                    pred_mri[i] = aligned_atlas_np[i]
                if conf_trus[i] < confidence_threshold and aligned_atlas_np is not None:
                    pred_trus[i] = aligned_atlas_np[i]

        # Anatomical clamp: if any landmark is outside the enlarged prostate
        # bounding box, pull it toward the mask centroid (conservative correction)
        if anat_clamp_margin > 0:
            mri_mask_np = patient_mask[0, 0].cpu().numpy()
            trus_mask_np = batch['fixed_mask'][0, 0].cpu().numpy() if 'fixed_mask' in batch else None
            for modality_lm, mask_vol in [(pred_mri, mri_mask_np),
                                           (pred_trus, trus_mask_np)]:
                if mask_vol is None:
                    continue
                # Compute bounding box of mask with margin (in voxels)
                nz = np.nonzero(mask_vol > 0.5)
                if len(nz[0]) == 0:
                    continue
                bbox_min = np.array([nz[0].min(), nz[1].min(), nz[2].min()], dtype=np.float32)
                bbox_max = np.array([nz[0].max(), nz[1].max(), nz[2].max()], dtype=np.float32)
                margin_vox = anat_clamp_margin / np.array([0.75, 0.75, 1.25])  # mm -> vox
                bbox_min -= margin_vox
                bbox_max += margin_vox
                centroid = np.array([nz[0].mean(), nz[1].mean(), nz[2].mean()], dtype=np.float32)
                for i in range(4):
                    if np.any(modality_lm[i] < bbox_min) or np.any(modality_lm[i] > bbox_max):
                        # Clamp to bbox boundary (pull toward centroid)
                        modality_lm[i] = np.clip(modality_lm[i], bbox_min, bbox_max)

        case_id = batch['case_id'][0]  # batch_size=1
        results[case_id] = {
            'pred_lm_mri':      pred_mri,
            'pred_lm_trus':     pred_trus,
            'gt_lm_mri':        batch['gt_lm_mri'][0].numpy(),
            'gt_lm_trus':       batch['gt_lm_trus'][0].numpy(),
            'valid_mask':       batch['valid_mask'][0].numpy(),
            'confidence_mri':   conf_mri,
            'confidence_trus':  conf_trus,
            'lm_weights':       lm_weights,
            'uncertainty_mri':  heatmap_unc_mri,
            'uncertainty_trus': heatmap_unc_trus,
        }

    return results


def _enable_dropout(model):
    """Enable dropout layers at inference time for MC Dropout."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


@torch.no_grad()
def run_module2_multi_atlas(m2_model, m2_loader, device,
                             multi_atlas_k: int = 3,
                             posthoc_alpha: float = 0.0,
                             adaptive_alpha_threshold: float = 0.0,
                             fusion: str = 'mean'):
    """
    Multi-atlas M2 inference: run M2 K times with different atlases per val case,
    then fuse predictions.

    Args:
        multi_atlas_k: Number of atlases per case (top-K from similarity map)
        fusion: 'mean' or 'median'
    """
    from models.module_2_feature.visual_prompting import RigidAligner

    m2_model.eval()
    rigid_aligner = RigidAligner()

    # Load the similarity map to get top-K atlases
    sim_map_path = PROJECT_ROOT / 'data' / 'precomputed' / 'uregpro_atlas_similarity_train.json'
    if sim_map_path.exists():
        with open(sim_map_path) as f:
            sim_map = json.load(f)
        mappings = sim_map.get('mappings', {})
    else:
        print(f'  WARNING: similarity map not found at {sim_map_path}, falling back to single atlas')
        mappings = {}

    # Load atlas data from crop_img
    crop_root = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'train'

    results = {}

    for batch in m2_loader:
        case_id = batch['case_id'][0]
        new_mri = batch['new_mri'].to(device)
        new_trus = batch['new_trus'].to(device)
        patient_mask = batch['patient_mask'].to(device)

        # Get top-K atlas case IDs
        if case_id in mappings:
            ranked = mappings[case_id]
            atlas_ids = [r['atlas_id'] for r in ranked[:multi_atlas_k]
                         if (crop_root / r['atlas_id']).exists()]
        else:
            atlas_ids = []

        if len(atlas_ids) == 0:
            # Fallback to default atlas from batch
            atlas_ids = [batch.get('atlas_id', [''])[0]]

        all_preds_mri = []
        all_preds_trus = []
        all_aligned_atlas = []

        for atlas_id in atlas_ids:
            atlas_dir = crop_root / atlas_id
            if not atlas_dir.exists():
                continue

            # Load atlas data
            atlas_mri_np = nib.load(str(atlas_dir / 'moving.nii.gz')).get_fdata().astype(np.float32)
            atlas_mask_np = nib.load(str(atlas_dir / 'moving_mask.nii.gz')).get_fdata().astype(np.float32)

            lm_path = atlas_dir / 'landmarks.json'
            if not lm_path.exists():
                continue
            with open(lm_path) as f:
                lm_data = json.load(f)

            # Parse atlas landmarks (physical mm → voxel)
            spacing = np.array([0.75, 0.75, 1.25])
            lm_names = ['apex', 'base', 'lesion', 'urethra']
            atlas_lm = np.zeros((4, 3), dtype=np.float32)
            for i, name in enumerate(lm_names):
                if name in lm_data.get('mr', {}):
                    mm = np.array(lm_data['mr'][name], dtype=np.float32)
                    atlas_lm[i] = mm / spacing  # mm → voxel

            # Normalize atlas MRI (z-score within mask)
            mask_vox = atlas_mask_np > 0.5
            if mask_vox.any():
                mu = atlas_mri_np[mask_vox].mean()
                sd = atlas_mri_np[mask_vox].std() + 1e-8
                atlas_mri_np = (atlas_mri_np - mu) / sd

            atlas_mri_t = torch.from_numpy(atlas_mri_np).unsqueeze(0).unsqueeze(0).to(device)
            atlas_mask_t = torch.from_numpy(atlas_mask_np).unsqueeze(0).unsqueeze(0).to(device)
            atlas_lm_t = torch.from_numpy(atlas_lm).unsqueeze(0).to(device)

            out = m2_model(new_mri, new_trus, atlas_mri_t, atlas_lm_t,
                           atlas_mask_t, patient_mask)

            pred_mri = out['lm_mri'][0].cpu().numpy()
            pred_trus = out['lm_trus'][0].cpu().numpy()
            all_preds_mri.append(pred_mri)
            all_preds_trus.append(pred_trus)

            # Get aligned atlas for blending
            aligned_atlas, _ = rigid_aligner(atlas_lm_t, atlas_mask_t, patient_mask)
            all_aligned_atlas.append(aligned_atlas[0].cpu().numpy())

        if len(all_preds_mri) == 0:
            # Fallback: use batch default
            out = m2_model(new_mri, new_trus,
                           batch['atlas_mri'].to(device),
                           batch['atlas_lm_mri'].to(device),
                           batch['atlas_mask'].to(device),
                           patient_mask)
            pred_mri = out['lm_mri'][0].cpu().numpy()
            pred_trus = out['lm_trus'][0].cpu().numpy()
        else:
            preds_mri_stack = np.stack(all_preds_mri, axis=0)   # (K, 4, 3)
            preds_trus_stack = np.stack(all_preds_trus, axis=0)

            if fusion == 'median':
                pred_mri = np.median(preds_mri_stack, axis=0)
                pred_trus = np.median(preds_trus_stack, axis=0)
            else:
                pred_mri = np.mean(preds_mri_stack, axis=0)
                pred_trus = np.mean(preds_trus_stack, axis=0)

        # Post-hoc atlas blending (use mean of aligned atlases)
        if posthoc_alpha > 0 and len(all_aligned_atlas) > 0:
            avg_aligned = np.mean(np.stack(all_aligned_atlas, axis=0), axis=0)
            if adaptive_alpha_threshold > 0:
                sp = np.array([0.75, 0.75, 1.25])
                for i in range(pred_mri.shape[0]):
                    diff_mm = np.abs((pred_mri[i] - avg_aligned[i]) * sp)
                    disagree_mm = np.sqrt((diff_mm ** 2).sum())
                    if disagree_mm > adaptive_alpha_threshold:
                        alpha_i = 0.0
                    else:
                        alpha_i = posthoc_alpha
                    pred_mri[i] = alpha_i * avg_aligned[i] + (1 - alpha_i) * pred_mri[i]
            else:
                pred_mri = posthoc_alpha * avg_aligned + (1 - posthoc_alpha) * pred_mri

        results[case_id] = {
            'pred_lm_mri':      pred_mri,
            'pred_lm_trus':     pred_trus,
            'gt_lm_mri':        batch['gt_lm_mri'][0].numpy(),
            'gt_lm_trus':       batch['gt_lm_trus'][0].numpy(),
            'valid_mask':       batch['valid_mask'][0].numpy(),
            'confidence_mri':   np.ones(4, dtype=np.float32),
            'confidence_trus':  np.ones(4, dtype=np.float32),
            'lm_weights':       None,
            'uncertainty_mri':  None,
            'uncertainty_trus': None,
            'n_atlases':        len(all_preds_mri),
        }

    return results


# ──────────────────────────────────────────────────────────────────
# Module 3 推理 + 管线评估
# ──────────────────────────────────────────────────────────────────

def run_pipeline_eval(m3_model, m3_loader, m2_predictions, device,
                      tps_smoothing: float = 50.0,
                      io_optimizer=None,
                      m3_in_channels: int = 2,
                      m3_mask_fusion: str = 'concat'):
    """
    运行 Module 3 推理，对比多种场景的 TRE。

    Scenarios:
        A: GT landmarks → M3 warp
        A-IO: GT landmarks → M3+IO warp
        B: M2 pred landmarks → M3 warp
        B-IO: M2 pred landmarks → M3+IO warp
        C: RAG prior → M3 warp
        C-IO: RAG prior → M3+IO(M2 lm) warp
        D: M2 landmarks → TPS prior → M3

    Returns:
        list of dict, 每个 case 的详细评估结果
    """
    m3_model.eval()
    results = []

    for batch in m3_loader:
        case_id = batch['case_id'][0]

        moving      = batch['moving'].to(device)
        fixed       = batch['fixed'].to(device)
        moving_mask = batch['moving_mask'].to(device)
        fixed_mask  = batch['fixed_mask'].to(device)
        lm_moving   = batch['lm_moving'].to(device)    # GT MRI landmarks
        lm_fixed    = batch['lm_fixed'].to(device)     # GT TRUS landmarks
        valid       = batch['valid_mask'].to(device)
        prior_ddf   = batch['prior_ddf'].to(device)

        # Module 3 forward（标准：无 prior）
        with torch.no_grad():
            fwd_kwargs = {}
            if m3_in_channels == 4 or m3_mask_fusion == 'enhance':
                fwd_kwargs['moving_mask'] = moving_mask
                fwd_kwargs['fixed_mask'] = fixed_mask
            out = m3_model(moving, fixed, **fwd_kwargs)
            ddf_final   = out['ddf']
            moved_image = out['moved_image']
            moved_mask  = m3_model.warp_label(moving_mask, ddf_final)

        # Module 3 forward（RAG prior）
        with torch.no_grad():
            rag_fwd_kwargs = dict(prior_ddf=prior_ddf)
            if m3_in_channels == 4 or m3_mask_fusion == 'enhance':
                rag_fwd_kwargs['moving_mask'] = moving_mask
                rag_fwd_kwargs['fixed_mask'] = fixed_mask
            out_rag = m3_model(moving, fixed, **rag_fwd_kwargs)
            ddf_rag = out_rag['ddf']
            moved_image_rag = out_rag['moved_image']
            moved_mask_rag = m3_model.warp_label(moving_mask, ddf_rag)

        # ── IO refinement（needs gradients）─────────────────────
        # A-IO: IO supervised with GT landmarks (upper bound)
        ddf_io_gt = None
        if io_optimizer:
            io_result_gt = io_optimizer.optimize(
                initial_ddf=ddf_final,
                moving=moving,
                fixed=fixed,
                moving_mask=moving_mask,
                fixed_mask=fixed_mask,
                lm_mri=lm_moving,
                lm_trus=lm_fixed,
                lm_valid=valid,
            )
            ddf_io_gt = io_result_gt['ddf']

        # C-IO: RAG prior → M3 + IO supervised with M2-predicted landmarks
        ddf_io_rag_m2 = None
        if io_optimizer and case_id in m2_predictions:
            m2_pred = m2_predictions[case_id]
            pred_lm_mri_t = torch.from_numpy(
                m2_pred['pred_lm_mri']
            ).unsqueeze(0).float().to(device)
            pred_lm_trus_t = torch.from_numpy(
                m2_pred['pred_lm_trus']
            ).unsqueeze(0).float().to(device)
            pred_valid_t = torch.from_numpy(
                m2_pred['valid_mask']
            ).unsqueeze(0).to(device)
            io_result_rag_m2 = io_optimizer.optimize(
                initial_ddf=ddf_rag,
                moving=moving,
                fixed=fixed,
                moving_mask=moving_mask,
                fixed_mask=fixed_mask,
                lm_mri=pred_lm_mri_t,
                lm_trus=pred_lm_trus_t,
                lm_valid=pred_valid_t,
                lm_weights=torch.from_numpy(
                    m2_pred['lm_weights']
                ).unsqueeze(0).float().to(device) if m2_pred.get('lm_weights') is not None else None,
                prior_ddf=prior_ddf,
            )
            ddf_io_rag_m2 = io_result_rag_m2['ddf']

        # B-IO: IO supervised with M2-predicted landmarks (real pipeline)
        ddf_io_m2 = None
        if io_optimizer and case_id in m2_predictions:
            m2_pred = m2_predictions[case_id]
            pred_lm_mri_t = torch.from_numpy(
                m2_pred['pred_lm_mri']
            ).unsqueeze(0).float().to(device)
            pred_lm_trus_t = torch.from_numpy(
                m2_pred['pred_lm_trus']
            ).unsqueeze(0).float().to(device)
            pred_valid_t = torch.from_numpy(
                m2_pred['valid_mask']
            ).unsqueeze(0).to(device)
            io_result_m2 = io_optimizer.optimize(
                initial_ddf=ddf_final,
                moving=moving,
                fixed=fixed,
                moving_mask=moving_mask,
                fixed_mask=fixed_mask,
                lm_mri=pred_lm_mri_t,
                lm_trus=pred_lm_trus_t,
                lm_valid=pred_valid_t,
                lm_weights=torch.from_numpy(
                    m2_pred['lm_weights']
                ).unsqueeze(0).float().to(device) if m2_pred.get('lm_weights') is not None else None,
            )
            ddf_io_m2 = io_result_m2['ddf']

        with torch.no_grad():
            # ── 场景 A：GT landmarks warped (model only) ──────────
            sp = torch.tensor(SPACING, dtype=torch.float32, device=device)

            warped_gt_lm = warp_points(lm_moving, ddf_final)
            diff_gt = (warped_gt_lm - lm_fixed) * sp
            tre_gt_per = diff_gt.norm(dim=-1).squeeze(0)

            # ── 场景 A-IO：GT landmarks warped (model+IO w/ GT lm) ─
            tre_gt_io_per = torch.full((4,), float('nan'), device=device)
            if ddf_io_gt is not None:
                warped_gt_lm_io = warp_points(lm_moving, ddf_io_gt)
                diff_gt_io = (warped_gt_lm_io - lm_fixed) * sp
                tre_gt_io_per = diff_gt_io.norm(dim=-1).squeeze(0)

            # ── 场景 B & B-IO：M2 predicted landmarks warped ─────
            tre_pred_per = torch.full((4,), float('nan'), device=device)
            tre_pred_io_per = torch.full((4,), float('nan'), device=device)
            tre_trus_direct = torch.full((4,), float('nan'), device=device)
            tre_rag_per = torch.full((4,), float('nan'), device=device)
            tre_rag_io_per = torch.full((4,), float('nan'), device=device)
            tre_tps_per = torch.full((4,), float('nan'), device=device)

            if case_id in m2_predictions:
                m2_pred = m2_predictions[case_id]
                pred_lm_mri = torch.from_numpy(
                    m2_pred['pred_lm_mri']
                ).unsqueeze(0).to(device)

                # B: M2 pred → M3 warp (model only)
                warped_pred_lm = warp_points(pred_lm_mri, ddf_final)
                diff_pred = (warped_pred_lm - lm_fixed) * sp
                tre_pred_per = diff_pred.norm(dim=-1).squeeze(0)

                # C: RAG prior → M3 warp
                warped_pred_lm_rag = warp_points(pred_lm_mri, ddf_rag)
                diff_rag = (warped_pred_lm_rag - lm_fixed) * sp
                tre_rag_per = diff_rag.norm(dim=-1).squeeze(0)

                # B-IO: M2 pred → M3+IO(M2 lm) warp
                if ddf_io_m2 is not None:
                    warped_pred_lm_io = warp_points(pred_lm_mri, ddf_io_m2)
                    diff_pred_io = (warped_pred_lm_io - lm_fixed) * sp
                    tre_pred_io_per = diff_pred_io.norm(dim=-1).squeeze(0)

                # C-IO: RAG prior → M3+IO(M2 lm) warp
                if ddf_io_rag_m2 is not None:
                    warped_pred_lm_rag_io = warp_points(pred_lm_mri, ddf_io_rag_m2)
                    diff_rag_io = (warped_pred_lm_rag_io - lm_fixed) * sp
                    tre_rag_io_per = diff_rag_io.norm(dim=-1).squeeze(0)

                # M2 predicted TRUS landmarks vs GT TRUS
                pred_lm_trus = torch.from_numpy(
                    m2_pred['pred_lm_trus']
                ).unsqueeze(0).to(device)
                diff_trus_direct = (pred_lm_trus - lm_fixed) * sp
                tre_trus_direct = diff_trus_direct.norm(dim=-1).squeeze(0)

                # ── 场景 D：M2 landmarks → TPS prior → M3 ────────
                tps_ddf = landmarks_to_tps_ddf(
                    m2_pred['pred_lm_mri'], m2_pred['pred_lm_trus'],
                    m2_pred['valid_mask'],
                    grid_shape=IMAGE_SIZE,
                    smoothing=tps_smoothing,
                )
                tps_prior = torch.from_numpy(tps_ddf).unsqueeze(0).to(device)

                tps_fwd_kwargs = dict(prior_ddf=tps_prior)
                if m3_in_channels == 4 or m3_mask_fusion == 'enhance':
                    tps_fwd_kwargs['moving_mask'] = moving_mask
                    tps_fwd_kwargs['fixed_mask'] = fixed_mask
                out_tps = m3_model(moving, fixed, **tps_fwd_kwargs)
                ddf_tps = out_tps['ddf']

                warped_gt_tps = warp_points(lm_moving, ddf_tps)
                diff_tps = (warped_gt_tps - lm_fixed) * sp
                tre_tps_per = diff_tps.norm(dim=-1).squeeze(0)

            # ── 场景 C：Pre-registration baseline ─────────────────
            diff_prereg = (lm_moving - lm_fixed) * sp
            tre_prereg_per = diff_prereg.norm(dim=-1).squeeze(0)

        # ── DSC 等（不依赖 landmarks）──────────────────────────
        eval_result = evaluate_single(
            moved_image=moved_image,
            fixed_image=fixed,
            moved_mask=moved_mask,
            fixed_mask=fixed_mask,
            ddf=ddf_final,
            pred_lm_mri=warped_gt_lm,
            gt_lm_trus=lm_fixed,
            valid_mask=valid,
        )
        eval_result_rag = evaluate_single(
            moved_image=moved_image_rag,
            fixed_image=fixed,
            moved_mask=moved_mask_rag,
            fixed_mask=fixed_mask,
            ddf=ddf_rag,
            pred_lm_mri=warp_points(lm_moving, ddf_rag),
            gt_lm_trus=lm_fixed,
            valid_mask=valid,
        )

        # ── Post-IO DSC/HD95（如果有 IO refined DDF）────────────
        eval_result_io_m2 = None
        if ddf_io_m2 is not None:
            moved_image_io = m3_model.warp(moving, ddf_io_m2)
            moved_mask_io = m3_model.warp_label(moving_mask, ddf_io_m2)
            eval_result_io_m2 = evaluate_single(
                moved_image=moved_image_io,
                fixed_image=fixed,
                moved_mask=moved_mask_io,
                fixed_mask=fixed_mask,
                ddf=ddf_io_m2,
                pred_lm_mri=warp_points(lm_moving, ddf_io_m2),
                gt_lm_trus=lm_fixed,
                valid_mask=valid,
            )
        eval_result_io_rag_m2 = None
        if ddf_io_rag_m2 is not None:
            moved_image_io_rag = m3_model.warp(moving, ddf_io_rag_m2)
            moved_mask_io_rag = m3_model.warp_label(moving_mask, ddf_io_rag_m2)
            eval_result_io_rag_m2 = evaluate_single(
                moved_image=moved_image_io_rag,
                fixed_image=fixed,
                moved_mask=moved_mask_io_rag,
                fixed_mask=fixed_mask,
                ddf=ddf_io_rag_m2,
                pred_lm_mri=warp_points(lm_moving, ddf_io_rag_m2),
                gt_lm_trus=lm_fixed,
                valid_mask=valid,
            )
        eval_result_io_gt = None
        if ddf_io_gt is not None:
            moved_image_io_gt = m3_model.warp(moving, ddf_io_gt)
            moved_mask_io_gt = m3_model.warp_label(moving_mask, ddf_io_gt)
            eval_result_io_gt = evaluate_single(
                moved_image=moved_image_io_gt,
                fixed_image=fixed,
                moved_mask=moved_mask_io_gt,
                fixed_mask=fixed_mask,
                ddf=ddf_io_gt,
                pred_lm_mri=warp_points(lm_moving, ddf_io_gt),
                gt_lm_trus=lm_fixed,
                valid_mask=valid,
            )

        v = valid.squeeze(0).float().cpu().numpy()

        case_result = {
            'case_id': case_id,
            'dsc': eval_result['dsc'],
            'hd95': eval_result['hd95'],
            'dsc_rag': eval_result_rag['dsc'],
            'hd95_rag': eval_result_rag['hd95'],
            'dsc_io_m2': eval_result_io_m2['dsc'] if eval_result_io_m2 else None,
            'hd95_io_m2': eval_result_io_m2['hd95'] if eval_result_io_m2 else None,
            'dsc_io_rag_m2': eval_result_io_rag_m2['dsc'] if eval_result_io_rag_m2 else None,
            'hd95_io_rag_m2': eval_result_io_rag_m2['hd95'] if eval_result_io_rag_m2 else None,
            'dsc_io_gt': eval_result_io_gt['dsc'] if eval_result_io_gt else None,
            'hd95_io_gt': eval_result_io_gt['hd95'] if eval_result_io_gt else None,
            'valid_mask': v,
        }

        for i, lm_name in enumerate(LANDMARK_NAMES):
            if v[i]:
                case_result[f'tre_prereg_{lm_name}'] = tre_prereg_per[i].item()
                case_result[f'tre_gt_{lm_name}'] = tre_gt_per[i].item()
                case_result[f'tre_gt_io_{lm_name}'] = tre_gt_io_per[i].item()
                case_result[f'tre_m2_{lm_name}'] = tre_pred_per[i].item()
                case_result[f'tre_m2_io_{lm_name}'] = tre_pred_io_per[i].item()
                case_result[f'tre_m2trus_{lm_name}'] = tre_trus_direct[i].item()
                case_result[f'tre_rag_{lm_name}'] = tre_rag_per[i].item()
                case_result[f'tre_rag_io_{lm_name}'] = tre_rag_io_per[i].item()
                case_result[f'tre_tps_{lm_name}'] = tre_tps_per[i].item()
            else:
                case_result[f'tre_prereg_{lm_name}'] = None
                case_result[f'tre_gt_{lm_name}'] = None
                case_result[f'tre_gt_io_{lm_name}'] = None
                case_result[f'tre_m2_{lm_name}'] = None
                case_result[f'tre_m2_io_{lm_name}'] = None
                case_result[f'tre_m2trus_{lm_name}'] = None
                case_result[f'tre_rag_{lm_name}'] = None
                case_result[f'tre_rag_io_{lm_name}'] = None
                case_result[f'tre_tps_{lm_name}'] = None

        # Mean TRE (valid landmarks only)
        n_valid = v.sum()
        if n_valid > 0:
            vmask = valid.squeeze(0).float()
            case_result['tre_prereg_mean'] = float(
                (tre_prereg_per * vmask).sum() / n_valid)
            case_result['tre_gt_mean'] = float(
                (tre_gt_per * vmask).sum() / n_valid)
            case_result['tre_gt_io_mean'] = float(
                (tre_gt_io_per * vmask).sum() / n_valid) if ddf_io_gt is not None else None
            case_result['tre_m2_mean'] = float(
                (tre_pred_per * vmask).sum() / n_valid)
            case_result['tre_m2_io_mean'] = float(
                (tre_pred_io_per * vmask).sum() / n_valid) if ddf_io_m2 is not None else None
            case_result['tre_m2trus_mean'] = float(
                (tre_trus_direct * vmask).sum() / n_valid)
            case_result['tre_rag_mean'] = float(
                (tre_rag_per * vmask).sum() / n_valid)
            case_result['tre_rag_io_mean'] = float(
                (tre_rag_io_per * vmask).sum() / n_valid) if ddf_io_rag_m2 is not None else None
            case_result['tre_tps_mean'] = float(
                (tre_tps_per * vmask).sum() / n_valid)

        results.append(case_result)

    return results


# ──────────────────────────────────────────────────────────────────
# 结果汇总与打印
# ──────────────────────────────────────────────────────────────────

def print_results(results, save_path=None):
    """打印并可选保存评估结果"""
    n = len(results)

    # ── 整体指标 ──────────────────────────────────────────────────
    dsc_vals  = [r['dsc'] for r in results]
    hd95_vals = [r['hd95'] for r in results if not np.isnan(r['hd95'])]
    dsc_rag_vals = [r['dsc_rag'] for r in results]
    hd95_rag_vals = [r['hd95_rag'] for r in results if not np.isnan(r['hd95_rag'])]

    print(f'\n{"="*70}')
    print(f'  Module 2 → Module 3 端到端管线评估 ({n} cases)')
    print(f'{"="*70}')
    print(f'  Module 3 配准质量（不依赖 landmarks）:')
    print(f'    DSC  = {np.mean(dsc_vals):.4f} ± {np.std(dsc_vals):.4f}')
    if hd95_vals:
        print(f'    HD95 = {np.mean(hd95_vals):.2f} ± {np.std(hd95_vals):.2f} mm')
    print(f'  Module 3 配准质量（RAG prior warm-start）:')
    print(f'    DSC  = {np.mean(dsc_rag_vals):.4f} ± {np.std(dsc_rag_vals):.4f}')
    if hd95_rag_vals:
        print(f'    HD95 = {np.mean(hd95_rag_vals):.2f} ± {np.std(hd95_rag_vals):.2f} mm')

    # Post-IO DSC/HD95 (if available)
    dsc_io_m2 = [r['dsc_io_m2'] for r in results if r.get('dsc_io_m2') is not None]
    hd95_io_m2 = [r['hd95_io_m2'] for r in results if r.get('hd95_io_m2') is not None and not np.isnan(r['hd95_io_m2'])]
    if dsc_io_m2:
        print(f'    DSC (post-IO M2)  = {np.mean(dsc_io_m2):.4f} ± {np.std(dsc_io_m2):.4f}')
        if hd95_io_m2:
            print(f'    HD95 (post-IO M2) = {np.mean(hd95_io_m2):.2f} ± {np.std(hd95_io_m2):.2f} mm')
    dsc_io_rag_m2 = [r['dsc_io_rag_m2'] for r in results if r.get('dsc_io_rag_m2') is not None]
    hd95_io_rag_m2 = [r['hd95_io_rag_m2'] for r in results if r.get('hd95_io_rag_m2') is not None and not np.isnan(r['hd95_io_rag_m2'])]
    if dsc_io_rag_m2:
        print(f'    DSC (post-IO RAG+M2)  = {np.mean(dsc_io_rag_m2):.4f} ± {np.std(dsc_io_rag_m2):.4f}')
        if hd95_io_rag_m2:
            print(f'    HD95 (post-IO RAG+M2) = {np.mean(hd95_io_rag_m2):.2f} ± {np.std(hd95_io_rag_m2):.2f} mm')
    dsc_io_gt = [r['dsc_io_gt'] for r in results if r.get('dsc_io_gt') is not None]
    hd95_io_gt = [r['hd95_io_gt'] for r in results if r.get('hd95_io_gt') is not None and not np.isnan(r['hd95_io_gt'])]
    if dsc_io_gt:
        print(f'    DSC (post-IO GT)  = {np.mean(dsc_io_gt):.4f} ± {np.std(dsc_io_gt):.4f}')
        if hd95_io_gt:
            print(f'    HD95 (post-IO GT) = {np.mean(hd95_io_gt):.2f} ± {np.std(hd95_io_gt):.2f} mm')

    # ── TRE 对比表 ───────────────────────────────────────────────
    print(f'\n  TRE 对比 (mm):')
    print(f'  {"Scenario":<28s} | {"Mean":>7s} | ', end='')
    for lm in LANDMARK_NAMES:
        print(f'{lm:>8s} | ', end='')
    print()
    print(f'  {"-"*28}-+-{"-"*7}-+-', end='')
    for _ in LANDMARK_NAMES:
        print(f'{"-"*8}-+-', end='')
    print()

    scenarios = [
        ('Pre-registration (no warp)', 'tre_prereg'),
        ('GT lm → M3 warp', 'tre_gt'),
        ('GT lm → M3+IO(GT) warp', 'tre_gt_io'),
        ('M2 pred lm → M3 warp', 'tre_m2'),
        ('M2 pred lm → M3+IO(M2) warp', 'tre_m2_io'),
        ('M2 pred TRUS (direct)', 'tre_m2trus'),
        ('RAG prior → M3 warp', 'tre_rag'),
        ('RAG prior → M3+IO(M2) warp', 'tre_rag_io'),
        ('M2 lm → TPS prior → M3', 'tre_tps'),
    ]

    summary = {}
    for label, prefix in scenarios:
        mean_vals = [r.get(f'{prefix}_mean', float('nan')) for r in results]
        mean_vals = [v for v in mean_vals if v is not None and not np.isnan(v)]
        overall = np.mean(mean_vals) if mean_vals else float('nan')

        per_lm_means = {}
        for lm in LANDMARK_NAMES:
            vals = [r.get(f'{prefix}_{lm}', None) for r in results]
            vals = [v for v in vals if v is not None and not np.isnan(v)]
            per_lm_means[lm] = np.mean(vals) if vals else float('nan')

        print(f'  {label:<28s} | {overall:7.2f} | ', end='')
        for lm in LANDMARK_NAMES:
            print(f'{per_lm_means[lm]:8.2f} | ', end='')
        print()

        summary[label] = {
            'mean': float(overall),
            **{lm: float(per_lm_means[lm]) for lm in LANDMARK_NAMES},
        }

    # ── 误差传播分析 ──────────────────────────────────────────────
    gt_tre = summary.get('GT lm → M3 warp', {}).get('mean', float('nan'))
    m2_tre = summary.get('M2 pred lm → M3 warp', {}).get('mean', float('nan'))
    prereg = summary.get('Pre-registration (no warp)', {}).get('mean', float('nan'))

    print(f'\n  误差传播分析:')
    print(f'    Module 3 with GT landmarks TRE:   {gt_tre:.2f} mm')
    print(f'    Module 3 with M2 landmarks TRE:   {m2_tre:.2f} mm')
    print(f'    Δ TRE (M2 → GT):                  +{m2_tre - gt_tre:.2f} mm')
    print(f'    Pre-registration baseline:         {prereg:.2f} mm')
    if m2_tre < prereg:
        print(f'    ✓ M2→M3 pipeline 优于 pre-registration ({m2_tre:.2f} < {prereg:.2f})')
    else:
        print(f'    ✗ M2→M3 pipeline 不如 pre-registration ({m2_tre:.2f} > {prereg:.2f})')
    print(f'{"="*70}')

    # ── Per-case 详细表 ──────────────────────────────────────────
    print(f'\n  Per-case 详细结果:')
    print(f'  {"Case":<12s} | {"DSC":>6s} | {"TRE_prereg":>10s} | '
          f'{"TRE_GT":>8s} | {"TRE_M2":>8s} | {"Δ(M2-GT)":>9s}')
    print(f'  {"-"*12}-+-{"-"*6}-+-{"-"*10}-+-{"-"*8}-+-{"-"*8}-+-{"-"*9}')
    for r in results:
        tre_pre = r.get('tre_prereg_mean', float('nan'))
        tre_gt  = r.get('tre_gt_mean', float('nan'))
        tre_m2  = r.get('tre_m2_mean', float('nan'))
        delta   = tre_m2 - tre_gt if (tre_m2 and tre_gt) else float('nan')
        print(f'  {r["case_id"]:<12s} | {r["dsc"]:6.4f} | {tre_pre:10.2f} | '
              f'{tre_gt:8.2f} | {tre_m2:8.2f} | {delta:+9.2f}')

    # ── 保存 JSON ────────────────────────────────────────────────
    if save_path:
        output = {
            'n_cases': n,
            'summary': summary,
            'per_case': results,
            'module3_dsc_mean': float(np.mean(dsc_vals)),
            'module3_dsc_rag_mean': float(np.mean(dsc_rag_vals)),
        }
        with open(save_path, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        print(f'\n  结果已保存: {save_path}')


# ──────────────────────────────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── 加载 Module 2 ────────────────────────────────────────────
    print('\n[1/4] 加载 Module 2 模型...')
    m2_ckpt = torch.load(args.m2_ckpt, map_location=device)
    m2_config = m2_ckpt.get('config', {})
    print(f'  Module 2 config: {m2_config}')
    m2_model = build_landmark_predictor(config=m2_config).to(device)

    # Handle state_dict compatibility: old checkpoints without Dropout
    # have ffn.2.weight/bias, new ones have ffn.3.weight/bias
    sd = m2_ckpt['model']
    model_keys = set(m2_model.state_dict().keys())
    ckpt_keys = set(sd.keys())
    if ckpt_keys != model_keys:
        # Remap ffn.2 <-> ffn.3 if needed
        remapped = {}
        for k, v in sd.items():
            new_k = k
            if '.ffn.2.' in k and k not in model_keys:
                new_k = k.replace('.ffn.2.', '.ffn.3.')
            elif '.ffn.3.' in k and k not in model_keys:
                new_k = k.replace('.ffn.3.', '.ffn.2.')
            remapped[new_k] = v
        sd = remapped

    m2_model.load_state_dict(sd)
    m2_model.eval()
    n_m2 = sum(p.numel() for p in m2_model.parameters())
    print(f'  Module 2: {n_m2/1e6:.2f}M params, loaded from {args.m2_ckpt}')

    # ── 加载 Module 2 数据 ───────────────────────────────────
    print(f'\n[2/4] 加载 Module 2 {args.split} 数据（similar atlas）...')
    m2_kwargs = dict(
        augment=False,
        atlas_strategy=getattr(args, 'atlas_strategy', 'similar'),
    )
    if args.atlas_similarity_map:
        m2_kwargs['similarity_map_path'] = args.atlas_similarity_map
    if args.atlas_pool_splits:
        m2_kwargs['atlas_pool_splits'] = args.atlas_pool_splits.split(',')
    if args.dino_feature_dir:
        m2_kwargs['dino_feature_dir'] = args.dino_feature_dir
    m2_val_ds = URegProModule2Dataset(args.split, **m2_kwargs)
    m2_val_loader = DataLoader(m2_val_ds, batch_size=1, shuffle=False,
                               num_workers=2, pin_memory=True)
    print(f'  {len(m2_val_ds)} {args.split} cases')

    # ── Module 2 推理 ────────────────────────────────────────────
    print('\n[3/4] Module 2 推理...')
    if args.posthoc_alpha > 0:
        print(f'  Post-hoc atlas blending: alpha={args.posthoc_alpha:.2f}')
        if args.adaptive_alpha_threshold > 0:
            print(f'  Adaptive alpha: threshold={args.adaptive_alpha_threshold:.0f}mm (alpha→0 when disagreement > threshold)')
        if args.smooth_alpha_k > 0:
            print(f'  Smooth adaptive alpha: k={args.smooth_alpha_k:.3f} (alpha_i = alpha * exp(-k * disagree_mm))')

    multi_k = getattr(args, 'multi_atlas_k', 1)
    if multi_k > 1:
        print(f'  Multi-atlas fusion: top-{multi_k}, fusion={getattr(args, "multi_atlas_fusion", "mean")}')
        m2_predictions = run_module2_multi_atlas(
            m2_model, m2_val_loader, device,
            multi_atlas_k=multi_k,
            posthoc_alpha=args.posthoc_alpha,
            adaptive_alpha_threshold=args.adaptive_alpha_threshold,
            fusion=getattr(args, 'multi_atlas_fusion', 'mean'),
        )
    else:
        m2_predictions = run_module2_inference(m2_model, m2_val_loader, device,
                                                posthoc_alpha=args.posthoc_alpha,
                                                confidence_threshold=args.confidence_threshold,
                                                uncertainty_method=args.uncertainty_method,
                                                mc_dropout_n=args.mc_dropout_n,
                                                adaptive_alpha_threshold=args.adaptive_alpha_threshold,
                                                smooth_alpha_k=args.smooth_alpha_k,
                                                anat_clamp_margin=getattr(args, 'anat_clamp_margin', 0.0))

    # 打印 M2 predictions TRE（与 GT 对比）+ confidence
    sp = np.array(M2_SPACING)
    print(f'  Module 2 预测 TRE（pred vs GT，体素→mm）:')
    print(f'  {"Case":<12s} | {"MRI TRE":>8s} | {"TRUS TRE":>9s} | ', end='')
    for lm in LANDMARK_NAMES:
        print(f'{lm:>8s} | ', end='')
    print()
    for cid, pred in m2_predictions.items():
        v = pred['valid_mask']
        # MRI: pred vs GT
        diff_mri = (pred['pred_lm_mri'] - pred['gt_lm_mri']) * sp
        tre_mri = np.linalg.norm(diff_mri, axis=1)
        # TRUS: pred vs GT
        diff_trus = (pred['pred_lm_trus'] - pred['gt_lm_trus']) * sp
        tre_trus = np.linalg.norm(diff_trus, axis=1)
        # Mean (valid only)
        mri_mean = np.sum(tre_mri * v) / max(v.sum(), 1)
        trus_mean = np.sum(tre_trus * v) / max(v.sum(), 1)
        print(f'  {cid:<12s} | {mri_mean:8.2f} | {trus_mean:9.2f} | ', end='')
        for i, lm in enumerate(LANDMARK_NAMES):
            if v[i]:
                print(f'{tre_mri[i]:8.2f} | ', end='')
            else:
                print(f'{"N/A":>8s} | ', end='')
        print()

    # Print confidence scores
    if args.confidence_threshold > 0:
        print(f'\n  Heatmap confidence (threshold={args.confidence_threshold:.3f}):')
        for cid, pred in m2_predictions.items():
            conf_m = pred.get('confidence_mri', np.ones(4))
            conf_t = pred.get('confidence_trus', np.ones(4))
            filtered = []
            for i, lm in enumerate(LANDMARK_NAMES):
                if conf_m[i] < args.confidence_threshold or conf_t[i] < args.confidence_threshold:
                    filtered.append(lm)
            f_str = ', '.join(filtered) if filtered else 'none'
            print(f'  {cid}: MRI conf={conf_m.round(4)}, TRUS conf={conf_t.round(4)}, filtered=[{f_str}]')

    # 释放 Module 2 显存
    del m2_model
    torch.cuda.empty_cache()

    # ── 加载 Module 3 ────────────────────────────────────────────
    print('\n[4/4] 加载 Module 3 模型并运行管线评估...')
    depth = args.m3_depth
    m3_model = build_reg_net(config={
        'in_channels': args.m3_in_channels,
        'num_channel_initial': 32,
        'depth': depth,
        'extract_levels': list(range(depth + 1)),
        'use_prior': True,
        'mask_fusion': getattr(args, 'm3_mask_fusion', 'concat'),
        'prior_ddf_input': getattr(args, 'prior_ddf_input', False),
    }).to(device)
    m3_ckpt = torch.load(args.m3_ckpt, map_location=device, weights_only=False)
    m3_model.load_state_dict(m3_ckpt['model'])
    m3_model.eval()
    n_m3 = sum(p.numel() for p in m3_model.parameters())
    print(f'  Module 3: {n_m3/1e6:.2f}M params, depth={depth}, loaded from {args.m3_ckpt}')
    if 'val_metrics' in m3_ckpt:
        m3_dsc = m3_ckpt['val_metrics'].get('dsc_mean', '?')
        m3_tre = m3_ckpt['val_metrics'].get('tre_mean_mean', '?')
        print(f'  Checkpoint metrics: DSC={m3_dsc}, TRE={m3_tre}')

    m3_val_ds = URegProModule3Dataset(args.split, augment=False, use_prior_ddf=True)
    m3_val_loader = DataLoader(m3_val_ds, batch_size=1, shuffle=False,
                               num_workers=2, pin_memory=True)

    # ── IO optimizer (optional) ────────────────────────────────
    io_opt = None
    if args.io_steps > 0:
        io_opt = build_instance_optimizer({
            'io_steps': args.io_steps,
            'io_lr': args.io_lr,
            'io_lambda_ncc': 1.0,
            'io_lambda_mind': 2.0,
            'io_lambda_dice': 1.0,
            'io_lambda_smooth': getattr(args, 'io_lambda_smooth', 0.03),
            'io_lambda_jac': getattr(args, 'io_lambda_jac', 0.1),
            'io_lambda_lm': args.io_lambda_lm,
            'io_lambda_prior': getattr(args, 'io_lambda_prior', 0.0),
            'spacing': SPACING,
            'io_ncc_win': 9,
            'io_verbose': False,
            'io_cosine_lr': args.cosine_lr,
            'io_grad_clip': args.io_grad_clip,
            'io_lm_loss_type': args.lm_loss_type,
            'io_lm_robust_c': args.lm_robust_c,
            'io_irls_interval': args.irls_interval,
            'io_irls_type': args.irls_type,
            'io_irls_c': args.irls_c,
            'io_irls_anneal': args.irls_anneal,
            'landmark_weights': tuple(args.landmark_weights) if args.landmark_weights else None,
        })
        print(f'  IO: {args.io_steps} steps, lr={args.io_lr}, lambda_lm={args.io_lambda_lm}'
              f'{f", lambda_prior={args.io_lambda_prior}" if args.io_lambda_prior > 0 else ""}'
              f'{", cosine_lr" if args.cosine_lr else ""}'
              f'{f", grad_clip={args.io_grad_clip}" if args.io_grad_clip > 0 else ""}')

    # ── 管线评估 ─────────────────────────────────────────────
    results = run_pipeline_eval(m3_model, m3_val_loader, m2_predictions, device,
                                tps_smoothing=args.tps_smoothing,
                                io_optimizer=io_opt,
                                m3_in_channels=args.m3_in_channels,
                                m3_mask_fusion=getattr(args, 'm3_mask_fusion', 'concat'))

    # ── 结果输出 ─────────────────────────────────────────────────
    save_path = Path(args.save_dir) / 'pipeline_eval_results.json'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print_results(results, save_path=str(save_path))


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Module 2 → Module 3 Pipeline Evaluation')
    p.add_argument('--m2_ckpt', type=str,
                   default=str(PROJECT_ROOT / 'checkpoints' / 'module2_best_similar' / 'best.pth'),
                   help='Module 2 best checkpoint path')
    p.add_argument('--m3_ckpt', type=str,
                   default=str(PROJECT_ROOT / 'checkpoints' / 'module3_ncc_mind' / 'best.pth'),
                   help='Module 3 best checkpoint path')
    p.add_argument('--m3_depth', type=int, default=3,
                   help='Module 3 RegUNet depth (3 or 4)')
    p.add_argument('--m3_in_channels', type=int, default=2,
                   help='Module 3 input channels (2=moving+fixed, 4=+masks)')
    p.add_argument('--m3_mask_fusion', type=str, default='concat',
                   choices=['concat', 'enhance'],
                   help='M3 mask fusion mode: concat (4ch) or enhance (multiplicative 2ch)')
    p.add_argument('--prior_ddf_input', action='store_true',
                   help='M3 uses prior DDF as explicit input channels (+3ch)')
    p.add_argument('--save_dir', type=str,
                   default=str(PROJECT_ROOT / 'checkpoints' / 'pipeline_eval'),
                   help='Directory to save evaluation results')
    p.add_argument('--tps_smoothing', type=float, default=50.0,
                   help='TPS smoothing parameter (higher = more robust to noise)')
    p.add_argument('--posthoc_alpha', type=float, default=0.0,
                   help='Post-hoc atlas blending alpha (0=model only, 0.85=85%% atlas)')
    p.add_argument('--adaptive_alpha_threshold', type=float, default=0.0,
                   help='Per-landmark adaptive alpha: if model-atlas disagreement > threshold (mm), use alpha=0')
    p.add_argument('--smooth_alpha_k', type=float, default=0.0,
                   help='Smooth adaptive alpha decay rate (k). alpha_i = alpha * exp(-k * disagree_mm)')
    p.add_argument('--anat_clamp_margin', type=float, default=0.0,
                   help='Anatomical clamp margin (mm). Clip landmarks to enlarged prostate bbox (0=disabled)')
    # IO parameters
    p.add_argument('--io_steps', type=int, default=0,
                   help='Instance optimization steps (0=disabled)')
    p.add_argument('--io_lr', type=float, default=0.005,
                   help='IO learning rate')
    p.add_argument('--io_lambda_lm', type=float, default=5.0,
                   help='IO landmark loss weight')
    p.add_argument('--io_lambda_smooth', type=float, default=0.03,
                   help='IO smoothness regularization weight')
    p.add_argument('--io_lambda_jac', type=float, default=0.1,
                   help='IO Jacobian penalty weight')
    p.add_argument('--io_lambda_prior', type=float, default=0.0,
                   help='IO prior regularization weight (toward prior_ddf)')
    p.add_argument('--cosine_lr', action='store_true',
                   help='Use cosine annealing LR for IO')
    p.add_argument('--io_grad_clip', type=float, default=0.0,
                   help='Gradient clipping for IO (0=disabled)')
    p.add_argument('--lm_loss_type', type=str, default='l2',
                   choices=['l2', 'huber', 'geman_mcclure', 'tukey'],
                   help='Robust loss function for IO landmarks')
    p.add_argument('--lm_robust_c', type=float, default=5.0,
                   help='Scale parameter for robust landmark loss (mm)')
    p.add_argument('--irls_interval', type=int, default=0,
                   help='IRLS reweight every N steps (0=disabled)')
    p.add_argument('--irls_type', type=str, default='geman_mcclure',
                   choices=['geman_mcclure', 'huber', 'tukey'],
                   help='IRLS weight function')
    p.add_argument('--irls_c', type=float, default=5.0,
                   help='IRLS scale parameter (mm)')
    p.add_argument('--irls_anneal', action='store_true',
                   help='Gradually tighten IRLS rejection')
    p.add_argument('--landmark_weights', type=float, nargs='+', default=None,
                   help='Per-landmark IO weights, e.g. 1.0 1.0 1.0 0.1 to downweight urethra')
    p.add_argument('--confidence_threshold', type=float, default=0.0,
                   help='Heatmap confidence threshold for outlier filtering (0=disabled)')
    # Uncertainty parameters
    p.add_argument('--uncertainty_method', type=str, default='none',
                   choices=['none', 'variance', 'entropy', 'peak_sharpness'],
                   help='Heatmap uncertainty method for IO weights')
    p.add_argument('--mc_dropout_n', type=int, default=0,
                   help='MC Dropout forward passes (0=disabled)')
    # Atlas pool parameters
    p.add_argument('--atlas_strategy', type=str, default='similar',
                   help='Atlas selection strategy for M2: similar, random, fixed:<case_id>')
    p.add_argument('--atlas_similarity_map', type=str, default=None,
                   help='Custom similarity map path (e.g. val_from_train)')
    p.add_argument('--atlas_pool_splits', type=str, default=None,
                   help='Comma-separated splits to add to atlas pool (e.g. "train")')
    # Multi-atlas fusion
    p.add_argument('--multi_atlas_k', type=int, default=1,
                   help='Number of atlases for multi-atlas fusion (1=single atlas, >1=top-K fusion)')
    p.add_argument('--multi_atlas_fusion', type=str, default='mean',
                   choices=['mean', 'median'],
                   help='Fusion method for multi-atlas predictions')
    # DINOv2 features
    p.add_argument('--dino_feature_dir', type=str, default=None,
                   help='Directory with precomputed DINOv2 features')
    # Split selection
    p.add_argument('--split', type=str, default='val',
                   choices=['train', 'val', 'test'],
                   help='Dataset split to evaluate (default: val)')
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
