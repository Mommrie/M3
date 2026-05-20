"""
evaluator.py
============
Module 3 综合评估模块 —— TRE / DSC / HD95 / MSD / |J|<0%。

支持：
    - 单 case 评估
    - batch 评估 + 统计汇总
    - 打印 & 返回字典格式结果

指标定义：
    TRE   : Target Registration Error (mm) —— landmark 预测误差
    DSC   : Dice Similarity Coefficient   —— 前列腺 mask 重叠
    HD95  : 95th percentile Hausdorff (mm)—— 边界最大偏差
    MSD   : Mean Surface Distance (mm)    —— 边界平均偏差
    |J|<0 : Jacobian 折叠率 (%)           —— 形变场质量

物理 spacing：μ-RegPro 默认 (0.75, 0.75, 1.25) mm/vx
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from monai.metrics import (
    compute_dice,
    compute_hausdorff_distance,
    compute_average_surface_distance,
)


# ──────────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────────

UREGPRO_SPACING  = [0.75, 0.75, 1.25]   # H, W, D mm/vx
LANDMARK_NAMES   = ['apex', 'base', 'lesion', 'urethra']


# ──────────────────────────────────────────────────────────────────
# Jacobian 行列式计算（CPU numpy）
# ──────────────────────────────────────────────────────────────────

def compute_jacobian_det(ddf: np.ndarray) -> np.ndarray:
    """
    计算形变场的完整 3x3 Jacobian 行列式。

    J = I + ∇(ddf), det(J) = a(ei-fh) - b(di-fg) + c(dh-eg)

    Args:
        ddf: (H, W, D, 3) numpy array，(h, w, d) 方向位移

    Returns:
        jac_det: (H, W, D) Jacobian 行列式
    """
    H, W, D, _ = ddf.shape

    def fwd_diff(arr, axis):
        """Forward finite difference along axis, zero-padded at boundary."""
        out = np.zeros_like(arr)
        slc_src = [slice(None)] * arr.ndim
        slc_dst = [slice(None)] * arr.ndim
        slc_src[axis] = slice(1, None)
        slc_dst[axis] = slice(0, -1)
        out[tuple(slc_dst)] = arr[tuple(slc_src)] - arr[tuple(slc_dst)]
        return out

    # ∂ddf_h/∂h, ∂ddf_h/∂w, ∂ddf_h/∂d
    a = 1.0 + fwd_diff(ddf[..., 0], axis=0)
    b = fwd_diff(ddf[..., 0], axis=1)
    c = fwd_diff(ddf[..., 0], axis=2)
    # ∂ddf_w/∂h, ∂ddf_w/∂w, ∂ddf_w/∂d
    d = fwd_diff(ddf[..., 1], axis=0)
    e = 1.0 + fwd_diff(ddf[..., 1], axis=1)
    f = fwd_diff(ddf[..., 1], axis=2)
    # ∂ddf_d/∂h, ∂ddf_d/∂w, ∂ddf_d/∂d
    g = fwd_diff(ddf[..., 2], axis=0)
    h = fwd_diff(ddf[..., 2], axis=1)
    i = 1.0 + fwd_diff(ddf[..., 2], axis=2)

    jac_det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return jac_det


# ──────────────────────────────────────────────────────────────────
# 单 case 指标
# ──────────────────────────────────────────────────────────────────

def evaluate_single(
    moved_image:  torch.Tensor,
    fixed_image:  torch.Tensor,
    moved_mask:   torch.Tensor,
    fixed_mask:   torch.Tensor,
    ddf:          torch.Tensor,
    pred_lm_mri:  Optional[torch.Tensor] = None,
    gt_lm_trus:   Optional[torch.Tensor] = None,
    valid_mask:   Optional[torch.Tensor] = None,
    spacing:      list = UREGPRO_SPACING,
) -> Dict[str, float]:
    """
    计算单个 case 的所有评估指标。

    Args:
        moved_image: (1, 1, H, W, D) 配准后图像
        fixed_image: (1, 1, H, W, D) 固定图像
        moved_mask:  (1, 1, H, W, D) 配准后 mask（二值）
        fixed_mask:  (1, 1, H, W, D) 固定 mask（二值）
        ddf:         (1, 3, H, W, D) 形变场
        pred_lm_mri: (1, N, 3) 预测 landmark 坐标（体素）—— Warp(P_MRI, φ)
        gt_lm_trus:  (1, N, 3) GT TRUS landmark 坐标（体素）
        valid_mask:  (1, N) Bool
        spacing:     (H_mm, W_mm, D_mm)

    Returns:
        dict: {'dsc', 'hd95', 'msd', 'neg_jac_pct', 'tre_mean', 'tre_per_lm'}
    """
    results = {}

    # ── DSC ──────────────────────────────────────────────────────
    moved_bin = (moved_mask > 0.5).float()
    fixed_bin = (fixed_mask > 0.5).float()
    dsc = compute_dice(y_pred=moved_bin, y=fixed_bin,
                       include_background=False).mean().item()
    results['dsc'] = dsc

    # ── HD95 ─────────────────────────────────────────────────────
    try:
        hd95 = compute_hausdorff_distance(
            y_pred=moved_bin.cpu(), y=fixed_bin.cpu(),
            include_background=False, percentile=95,
            spacing=spacing,
        ).mean().item()
    except Exception:
        hd95 = float('nan')
    results['hd95'] = hd95

    # ── MSD ──────────────────────────────────────────────────────
    try:
        msd = compute_average_surface_distance(
            y_pred=moved_bin.cpu(), y=fixed_bin.cpu(),
            include_background=False, symmetric=True,
            spacing=spacing,
        ).mean().item()
    except Exception:
        msd = float('nan')
    results['msd'] = msd

    # ── |J| < 0 折叠率 ────────────────────────────────────────────
    ddf_np  = ddf[0].permute(1, 2, 3, 0).cpu().detach().numpy()  # (H,W,D,3)
    jac_det = compute_jacobian_det(ddf_np)
    neg_pct = float((jac_det < 0).sum() / jac_det.size) * 100
    results['neg_jac_pct'] = neg_pct

    # ── TRE ──────────────────────────────────────────────────────
    if pred_lm_mri is not None and gt_lm_trus is not None:
        sp   = torch.tensor(spacing, dtype=torch.float32,
                            device=pred_lm_mri.device)
        diff = (pred_lm_mri - gt_lm_trus) * sp  # (1, N, 3) mm
        tre_per = diff.norm(dim=-1).squeeze(0)   # (N,)

        if valid_mask is not None:
            v = valid_mask.squeeze(0).float()
            n_v = v.sum().clamp(min=1.0)
            tre_mean = (tre_per * v).sum() / n_v
            tre_list = [(tre_per[i].item() if v[i] else None)
                        for i in range(len(v))]
        else:
            tre_mean = tre_per.mean()
            tre_list = tre_per.tolist()

        results['tre_mean']   = float(tre_mean)
        results['tre_per_lm'] = tre_list
    else:
        results['tre_mean']   = float('nan')
        results['tre_per_lm'] = [float('nan')] * len(LANDMARK_NAMES)

    return results


# ──────────────────────────────────────────────────────────────────
# Batch 汇总
# ──────────────────────────────────────────────────────────────────

class RegistrationEvaluator:
    """
    多 case 评估汇总器。

    使用：
        evaluator = RegistrationEvaluator()
        for batch in val_loader:
            result = evaluate_single(...)
            evaluator.add(result, case_id='...')
        summary = evaluator.summarize()
        evaluator.print_summary()
    """

    def __init__(self, spacing: list = UREGPRO_SPACING):
        self.spacing  = spacing
        self.records: List[Dict] = []
        self.case_ids: List[str] = []

    def reset(self):
        self.records  = []
        self.case_ids = []

    def add(self, result: Dict, case_id: str = ''):
        self.records.append(result)
        self.case_ids.append(case_id)

    def summarize(self) -> Dict:
        """计算所有 case 的均值/std"""
        if not self.records:
            return {}

        keys = ['dsc', 'hd95', 'msd', 'neg_jac_pct', 'tre_mean']
        summary = {}
        for k in keys:
            vals = [r[k] for r in self.records if k in r and not np.isnan(r[k])]
            if vals:
                summary[f'{k}_mean'] = float(np.mean(vals))
                summary[f'{k}_std']  = float(np.std(vals))

        # Per-landmark TRE
        n_lm = len(LANDMARK_NAMES)
        for i, lm_name in enumerate(LANDMARK_NAMES):
            vals = [r['tre_per_lm'][i] for r in self.records
                    if r.get('tre_per_lm') and r['tre_per_lm'][i] is not None
                    and not np.isnan(r['tre_per_lm'][i])]
            if vals:
                summary[f'tre_{lm_name}_mean'] = float(np.mean(vals))
                summary[f'tre_{lm_name}_std']  = float(np.std(vals))

        summary['n_cases'] = len(self.records)
        return summary

    def print_summary(self):
        summary = self.summarize()
        n = summary.get('n_cases', 0)
        print(f'\n{"="*50}')
        print(f'评估结果（{n} cases）')
        print(f'{"="*50}')
        print(f'  DSC       : {summary.get("dsc_mean", float("nan")):.4f} ± {summary.get("dsc_std", 0):.4f}')
        print(f'  HD95 (mm) : {summary.get("hd95_mean", float("nan")):.2f} ± {summary.get("hd95_std", 0):.2f}')
        print(f'  MSD  (mm) : {summary.get("msd_mean", float("nan")):.2f} ± {summary.get("msd_std", 0):.2f}')
        print(f'  |J|<0 (%) : {summary.get("neg_jac_pct_mean", float("nan")):.3f} ± {summary.get("neg_jac_pct_std", 0):.3f}')
        print(f'  TRE  (mm) : {summary.get("tre_mean_mean", float("nan")):.2f} ± {summary.get("tre_mean_std", 0):.2f}')
        print(f'  Per-landmark TRE:')
        for lm in LANDMARK_NAMES:
            m = summary.get(f'tre_{lm}_mean', float('nan'))
            s = summary.get(f'tre_{lm}_std',  0.0)
            print(f'      {lm:8s}: {m:.2f} ± {s:.2f} mm')
        print(f'{"="*50}')

        return summary


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cpu'
    B = 1

    # 模拟完美配准（moved = fixed）
    mask = torch.zeros(B, 1, 128, 128, 64)
    mask[:, :, 50:80, 50:80, 25:45] = 1.0
    ddf  = torch.zeros(B, 3, 128, 128, 64)

    lm_pred = torch.tensor([[[64., 64., 32.], [64., 64., 10.],
                              [40., 50., 25.], [55., 55., 30.]]])
    lm_gt   = lm_pred + torch.randn_like(lm_pred) * 3  # 3mm 误差
    valid   = torch.ones(B, 4, dtype=torch.bool)

    result = evaluate_single(mask, mask, mask, mask, ddf,
                              lm_pred, lm_gt, valid)
    print('单 case 结果:')
    for k, v in result.items():
        print(f'  {k}: {v}')

    # Batch 汇总
    evaluator = RegistrationEvaluator()
    for i in range(3):
        lm_pred_i = lm_pred + torch.randn_like(lm_pred) * 2
        r = evaluate_single(mask, mask, mask, mask, ddf,
                             lm_pred_i, lm_gt, valid)
        evaluator.add(r, case_id=f'case_{i:03d}')
    evaluator.print_summary()
