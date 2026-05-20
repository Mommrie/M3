"""
losses.py
=========
Module 2 损失函数集合。

损失设计：
    1. LandmarkL2Loss       — 坐标回归 L2 损失（精细化输出 vs GT）
    2. HeatmapFocalLoss     — 中间监督（Heatmap vs GT Gaussian Heatmap）
    3. Module2Loss          — 总损失（组合 + 权重调度）

坐标约定：
    所有坐标为体素坐标（float），范围 [0, 127/63]。
    GT Heatmap 由 GT 体素坐标生成的各向异性 Gaussian 分布。

Landmark 权重：
    训练时 valid_mask 为 0 的 landmark（如缺失 urethra）不参与 loss 计算。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


# ──────────────────────────────────────────────────────────────────
# GT Heatmap 生成器
# ──────────────────────────────────────────────────────────────────

def generate_gaussian_heatmap(
    gt_voxel: torch.Tensor,
    heatmap_size: tuple = (32, 32, 16),
    sigma: float = 2.0,
) -> torch.Tensor:
    """
    从 GT 体素坐标生成高斯热图（用于中间监督）。

    Args:
        gt_voxel:      (B, N_lm, 3)  GT 体素坐标 [h, w, d]（图像空间）
        heatmap_size:  (H, W, D)     特征图尺寸（默认 32×32×16）
        sigma:         高斯标准差（特征图像素）

    Returns:
        heatmaps: (B, N_lm, H, W, D) 归一化高斯热图
    """
    B, N_lm, _ = gt_voxel.shape
    H, W, D    = heatmap_size
    device     = gt_voxel.device
    scale      = 4  # backbone 下采样倍数

    # GT 坐标转换到特征图坐标
    gt_feat = gt_voxel / scale  # (B, N_lm, 3)

    # 创建坐标网格
    h_grid = torch.arange(H, dtype=torch.float32, device=device)
    w_grid = torch.arange(W, dtype=torch.float32, device=device)
    d_grid = torch.arange(D, dtype=torch.float32, device=device)
    hh, ww, dd = torch.meshgrid(h_grid, w_grid, d_grid, indexing='ij')
    # hh, ww, dd: (H, W, D)

    heatmaps = []
    for b in range(B):
        lm_heatmaps = []
        for n in range(N_lm):
            ch, cw, cd = gt_feat[b, n, 0], gt_feat[b, n, 1], gt_feat[b, n, 2]
            gauss = torch.exp(
                -((hh - ch)**2 + (ww - cw)**2 + (dd - cd)**2) / (2 * sigma**2)
            )
            # 归一化
            gauss = gauss / (gauss.sum() + 1e-8)
            lm_heatmaps.append(gauss)
        heatmaps.append(torch.stack(lm_heatmaps, dim=0))  # (N_lm, H, W, D)

    return torch.stack(heatmaps, dim=0)  # (B, N_lm, H, W, D)


# ──────────────────────────────────────────────────────────────────
# 1. Landmark L2 Loss
# ──────────────────────────────────────────────────────────────────

class LandmarkL2Loss(nn.Module):
    """
    精细化输出的 L2 坐标回归损失。

    支持：
        - valid_mask：跳过缺失 landmark（如 urethra）
        - spacing：转换为物理距离（mm）再计算 loss（可选）

    Args:
        spacing: (H_mm, W_mm, D_mm) 物理间距（mm/vx）
                 若为 None，直接用体素距离。
    """

    def __init__(self, spacing: Optional[tuple] = None):
        super().__init__()
        if spacing is not None:
            self.register_buffer('spacing',
                                 torch.tensor(spacing, dtype=torch.float32))
        else:
            self.spacing = None

    def forward(self,
                pred:       torch.Tensor,
                gt:         torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None,
                landmark_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            pred:        (B, N_lm, 3)  预测体素坐标
            gt:          (B, N_lm, 3)  GT 体素坐标
            valid_mask:  (B, N_lm)     Bool，True = 有效
            landmark_weights: (N_lm,)  per-landmark importance weights

        Returns:
            loss: scalar
        """
        diff = pred - gt  # (B, N_lm, 3)

        if self.spacing is not None:
            diff = diff * self.spacing.to(diff.device)  # → mm

        l2 = (diff ** 2).sum(dim=-1).sqrt()  # (B, N_lm) 欧氏距离

        if landmark_weights is not None:
            l2 = l2 * landmark_weights.to(l2.device)

        if valid_mask is not None:
            l2 = l2 * valid_mask.float()
            w = valid_mask.float()
            if landmark_weights is not None:
                w = w * landmark_weights.to(l2.device)
            n_valid = w.sum().clamp(min=1.0)
            return l2.sum() / n_valid
        return l2.mean()


# ──────────────────────────────────────────────────────────────────
# 1b. Wing Loss / Adaptive Wing Loss for Landmark Regression
# ──────────────────────────────────────────────────────────────────

class WingLoss(nn.Module):
    """
    Wing Loss for landmark regression (Feng et al., CVPR 2018).

    Combines log-scale loss for small errors (strong gradient) with
    L1-like loss for large errors (robust). Better than L2 for
    landmark localization because it focuses gradient on small errors.

    Formula:
        L(x) = w * ln(1 + |x|/eps)       if |x| < w
        L(x) = |x| - C                    otherwise
        where C = w - w * ln(1 + w/eps) (continuity constant)

    Args:
        w:   wing width — threshold for log-region (mm, default 10)
        eps: log curvature parameter (default 2)
        spacing: (H, W, D) physical spacing for mm conversion
    """

    def __init__(self, w: float = 10.0, eps: float = 2.0,
                 spacing: Optional[tuple] = None):
        super().__init__()
        self.w = w
        self.eps = eps
        self.C = w - w * np.log(1 + w / eps)
        if spacing is not None:
            self.register_buffer('spacing',
                                 torch.tensor(spacing, dtype=torch.float32))
        else:
            self.spacing = None

    def forward(self, pred: torch.Tensor, gt: torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None,
                landmark_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        diff = pred - gt  # (B, N_lm, 3)
        if self.spacing is not None:
            diff = diff * self.spacing.to(diff.device)

        dist = diff.abs()  # per-axis distance in mm
        # Apply Wing loss per-axis then sum
        mask_small = (dist < self.w).float()
        loss_small = self.w * torch.log(1 + dist / self.eps)
        loss_large = dist - self.C
        loss_per_axis = mask_small * loss_small + (1 - mask_small) * loss_large
        loss_per_lm = loss_per_axis.sum(dim=-1)  # (B, N_lm)

        if landmark_weights is not None:
            loss_per_lm = loss_per_lm * landmark_weights.to(loss_per_lm.device)

        if valid_mask is not None:
            loss_per_lm = loss_per_lm * valid_mask.float()
            w = valid_mask.float()
            if landmark_weights is not None:
                w = w * landmark_weights.to(loss_per_lm.device)
            n_valid = w.sum().clamp(min=1.0)
            return loss_per_lm.sum() / n_valid
        return loss_per_lm.mean()


class AdaptiveWingLoss(nn.Module):
    """
    Adaptive Wing Loss (Wang et al., ICCV 2019).

    Adapts the wing loss with power term for better small-error focus.

    Formula:
        L(x) = w * ln(1 + (|x|/eps)^(alpha-y))   if |x| < w
        L(x) = A * |x| - C                         otherwise

    Args:
        w:     wing width (default 14)
        eps:   curvature (default 1)
        alpha: exponent (default 2.1)
        spacing: (H, W, D) physical spacing
    """

    def __init__(self, w: float = 14.0, eps: float = 1.0, alpha: float = 2.1,
                 spacing: Optional[tuple] = None):
        super().__init__()
        self.w = w
        self.eps = eps
        self.alpha = alpha
        if spacing is not None:
            self.register_buffer('spacing',
                                 torch.tensor(spacing, dtype=torch.float32))
        else:
            self.spacing = None

    def forward(self, pred: torch.Tensor, gt: torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None,
                landmark_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        diff = pred - gt
        if self.spacing is not None:
            diff = diff * self.spacing.to(diff.device)

        dist = diff.abs()  # (B, N_lm, 3)
        a = self.alpha
        w, eps = self.w, self.eps

        # Compute A and C for continuity
        A = w * (1 / (1 + (w / eps) ** (a - dist.detach().clamp(max=w)))) * \
            (a - dist.detach().clamp(max=w)) * ((w / eps) ** (a - dist.detach().clamp(max=w) - 1)) / eps
        C = w * torch.log(1 + (w / eps) ** (a - dist.detach().clamp(max=w))) - A * w

        mask_small = (dist < w).float()
        loss_small = w * torch.log(1 + (dist / eps).pow(a - dist.detach().clamp(max=w)))
        loss_large = A * dist - C
        loss_per_axis = mask_small * loss_small + (1 - mask_small) * loss_large
        loss_per_lm = loss_per_axis.sum(dim=-1)  # (B, N_lm)

        if landmark_weights is not None:
            loss_per_lm = loss_per_lm * landmark_weights.to(loss_per_lm.device)

        if valid_mask is not None:
            loss_per_lm = loss_per_lm * valid_mask.float()
            wt = valid_mask.float()
            if landmark_weights is not None:
                wt = wt * landmark_weights.to(loss_per_lm.device)
            n_valid = wt.sum().clamp(min=1.0)
            return loss_per_lm.sum() / n_valid
        return loss_per_lm.mean()


# ──────────────────────────────────────────────────────────────────
# 2. Heatmap Focal Loss（中间监督）
# ──────────────────────────────────────────────────────────────────

class HeatmapFocalLoss(nn.Module):
    """
    Heatmap 中间监督损失（MSE + Focal 加权）。

    损失公式（来自 CenterNet 风格）：
        L = -Σ (1 - pred_hm)^α · log(pred_hm)   [where GT=1（峰值附近）]
          - Σ (1 - GT_hm)^β · pred_hm^γ · log(1-pred_hm)  [elsewhere]

    简化版：直接使用 MSE，在峰值附近加权。

    Args:
        alpha: 正样本 focal 权重（默认 2.0）
        beta:  负样本衰减指数（默认 4.0）
    """

    def __init__(self, alpha: float = 2.0, beta: float = 4.0):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta

    def forward(self,
                pred_hm:    torch.Tensor,
                gt_voxel:   torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None,
                sigma:      float = 2.0) -> torch.Tensor:
        """
        Args:
            pred_hm:    (B, N_lm, H, W, D) 预测 Heatmap（Softmax 归一化后）
            gt_voxel:   (B, N_lm, 3)       GT 体素坐标
            valid_mask: (B, N_lm)           Bool
            sigma:      GT 高斯标准差

        Returns:
            loss: scalar
        """
        H, W, D = pred_hm.shape[2:]
        gt_hm   = generate_gaussian_heatmap(gt_voxel, (H, W, D), sigma)
        gt_hm   = gt_hm.to(pred_hm.device)

        # MSE（在 GT 峰值附近加权）
        mse = (pred_hm - gt_hm) ** 2  # (B, N, H, W, D)
        # focal weight: 靠近峰值的区域权重更高
        weight = torch.clamp(gt_hm, min=0) ** (1 / self.beta)  # soft weight
        weighted_mse = (mse * (1 + weight * self.alpha)).mean(dim=(2, 3, 4))
        # → (B, N_lm)

        if valid_mask is not None:
            weighted_mse = weighted_mse * valid_mask.float()
            n_valid = valid_mask.float().sum().clamp(min=1.0)
            return weighted_mse.sum() / n_valid
        return weighted_mse.mean()


# ──────────────────────────────────────────────────────────────────
# 2.5 Anatomical Constraint Loss for Urethra
# ──────────────────────────────────────────────────────────────────

class AnatomicalConstraintLoss(nn.Module):
    """
    Soft anatomical constraint: urethra should lie in a plausible zone
    defined by the apex-base axis.

    Training set statistics (65 uRegPro cases, MR modality):
        - Fraction along apex-base axis: mean=0.604, std=0.182
        - Distance to axis: mean=11.4mm, std=6.7mm

    Two terms:
        1. Fraction prior: penalise if urethra projection onto apex-base
           axis is far from the expected fraction (default 0.6)
        2. Distance cap: penalise if urethra is too far from the apex-base
           midpoint (catches grossly wrong predictions)

    Operates on predicted landmarks (B, 4, 3) in voxel coordinates.
    Landmark order: [apex=0, base=1, lesion=2, urethra=3]
    """

    def __init__(self,
                 spacing: tuple = (0.75, 0.75, 1.25),
                 expected_fraction: float = 0.6,
                 fraction_sigma: float = 0.25,
                 max_distance_mm: float = 30.0):
        super().__init__()
        self.register_buffer('spacing',
                             torch.tensor(spacing, dtype=torch.float32))
        self.expected_fraction = expected_fraction
        self.fraction_sigma = fraction_sigma  # ~1 std tolerance
        self.max_distance_mm = max_distance_mm

    def forward(self, pred_lm: torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            pred_lm: (B, 4, 3) predicted landmarks in voxel coords
            valid_mask: (B, 4) boolean, which landmarks are valid

        Returns:
            scalar loss
        """
        sp = self.spacing.to(pred_lm.device)

        apex = pred_lm[:, 0, :]     # (B, 3) voxel
        base = pred_lm[:, 1, :]     # (B, 3)
        urethra = pred_lm[:, 3, :]  # (B, 3)

        # Convert to mm
        apex_mm = apex * sp
        base_mm = base * sp
        urethra_mm = urethra * sp

        axis = base_mm - apex_mm        # (B, 3)
        axis_len = axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, 1)
        axis_unit = axis / axis_len     # (B, 3)

        v = urethra_mm - apex_mm        # (B, 3)
        proj = (v * axis_unit).sum(dim=-1)  # (B,) projection along axis
        fraction = proj / axis_len.squeeze(-1)  # (B,)

        # Term 1: fraction prior — soft L2 penalty centred at expected_fraction
        frac_dev = (fraction - self.expected_fraction) / self.fraction_sigma
        loss_frac = (frac_dev ** 2).mean()

        # Term 2: distance cap — penalise if urethra is too far from midpoint
        midpoint_mm = (apex_mm + base_mm) / 2.0  # (B, 3)
        dist_mm = (urethra_mm - midpoint_mm).norm(dim=-1)  # (B,)
        excess = F.relu(dist_mm - self.max_distance_mm)
        loss_dist = (excess ** 2).mean()

        # Mask out invalid urethra
        if valid_mask is not None:
            urethra_valid = valid_mask[:, 3].float()  # (B,)
            n_valid = urethra_valid.sum().clamp(min=1.0)
            loss_frac = ((frac_dev ** 2) * urethra_valid).sum() / n_valid
            loss_dist = ((excess ** 2) * urethra_valid).sum() / n_valid

        return loss_frac + loss_dist


# ──────────────────────────────────────────────────────────────────
# 3. 总损失（组合 + 权重调度）
# ──────────────────────────────────────────────────────────────────

class Module2Loss(nn.Module):
    """
    Module 2 总损失。

    组合：
        L_total = λ_coord * (L_mri + L_trus) + λ_hm * (L_hm_mri + L_hm_trus)
                + λ_offset_reg * L_offset_reg (optional, for residual_pred mode)

    权重调度（可选）：
        训练初期：λ_hm 较高（依赖中间监督帮助收敛）
        训练后期：λ_coord 较高（精细化坐标更重要）

    Args:
        lambda_coord:  坐标 L2 损失权重（默认 1.0）
        lambda_hm:     Heatmap 中间监督权重（默认 0.5）
        spacing:       物理间距（mm/vx），用于物理距离 loss（可选）
        lambda_offset_reg: offset magnitude regularization weight (for residual_pred)
        lambda_raw_aux: auxiliary loss weight for raw pipeline output (for residual_pred)
    """

    def __init__(self,
                 lambda_coord: float = 1.0,
                 lambda_hm:    float = 0.5,
                 lambda_trus:  float = 1.0,
                 spacing:      Optional[tuple] = None,
                 coord_loss_type: str = 'l2',
                 lambda_offset_reg: float = 0.0,
                 lambda_raw_aux: float = 0.0,
                 lambda_mask: float = 0.0,
                 lambda_anat: float = 0.0,
                 landmark_weights: Optional[list] = None):
        super().__init__()
        self.lambda_coord = lambda_coord
        self.lambda_hm    = lambda_hm
        self.lambda_trus  = lambda_trus
        self.lambda_offset_reg = lambda_offset_reg
        self.lambda_raw_aux = lambda_raw_aux
        self.lambda_mask = lambda_mask
        self.lambda_anat = lambda_anat
        self.coord_loss_type = coord_loss_type
        # Per-landmark importance weights: [apex, base, lesion, urethra]
        if landmark_weights is not None:
            self.register_buffer('landmark_weights',
                                 torch.tensor(landmark_weights, dtype=torch.float32))
        else:
            self.landmark_weights = None

        if coord_loss_type == 'l2':
            self.coord_loss = LandmarkL2Loss(spacing=spacing)
        elif coord_loss_type == 'wing':
            self.coord_loss = WingLoss(w=10.0, eps=2.0, spacing=spacing)
        elif coord_loss_type == 'adaptive_wing':
            self.coord_loss = AdaptiveWingLoss(w=14.0, eps=1.0, spacing=spacing)
        else:
            raise ValueError(f"Unknown coord_loss_type: {coord_loss_type}")
        self.heatmap_loss = HeatmapFocalLoss()
        if lambda_anat > 0:
            self.anat_loss = AnatomicalConstraintLoss(
                spacing=spacing or (0.75, 0.75, 1.25))
        else:
            self.anat_loss = None

    def forward(self,
                pred:       Dict[str, torch.Tensor],
                gt_lm_mri:  torch.Tensor,
                gt_lm_trus: torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None,
                gt_mask_mri: Optional[torch.Tensor] = None,
                gt_mask_trus: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred:        forward() 输出字典，包含：
                         lm_mri, lm_trus, heatmaps_mri, heatmaps_trus
            gt_lm_mri:   (B, N_lm, 3) GT MRI landmark 体素坐标
            gt_lm_trus:  (B, N_lm, 3) GT TRUS landmark 体素坐标
            valid_mask:  (B, N_lm) Bool

        Returns:
            dict with keys: total, coord_mri, coord_trus, hm_mri, hm_trus
        """
        # 坐标回归损失
        # When atlas_residual is used with gradient-stopped design:
        #   lm_mri_raw → full backbone gradient (main MRI loss)
        #   lm_mri     → gated output, gradient only to gate params
        # When residual_pred is used:
        #   lm_mri / lm_trus are the main residual outputs
        #   lm_mri_raw is only an optional auxiliary raw-branch loss
        lw = self.landmark_weights
        is_residual_pred = bool(pred.get('residual_pred', False))
        has_raw_mri = 'lm_mri_raw' in pred

        if is_residual_pred:
            l_coord_mri = self.coord_loss(pred['lm_mri'], gt_lm_mri, valid_mask, lw)
            l_coord_mri_raw = torch.tensor(0.0, device=gt_lm_mri.device)
        elif has_raw_mri:
            # Atlas-residual / gated design:
            #   lm_mri_raw → full backbone gradient
            #   lm_mri     → gated output
            l_coord_mri_raw = self.coord_loss(pred['lm_mri_raw'], gt_lm_mri, valid_mask, lw)
            l_coord_mri = self.coord_loss(pred['lm_mri'], gt_lm_mri, valid_mask, lw)
        else:
            l_coord_mri = self.coord_loss(pred['lm_mri'], gt_lm_mri, valid_mask, lw)
            l_coord_mri_raw = torch.tensor(0.0, device=gt_lm_mri.device)

        l_coord_trus = self.coord_loss(pred['lm_trus'], gt_lm_trus, valid_mask, lw)

        # Heatmap 中间监督
        l_hm_mri  = self.heatmap_loss(pred['heatmaps_mri'],  gt_lm_mri,  valid_mask)
        l_hm_trus = self.heatmap_loss(pred['heatmaps_trus'], gt_lm_trus, valid_mask)

        if is_residual_pred:
            total = (
                self.lambda_coord * (l_coord_mri + self.lambda_trus * l_coord_trus) +
                self.lambda_hm    * (l_hm_mri + self.lambda_trus * l_hm_trus)
            )
        else:
            total = (
                self.lambda_coord * ((l_coord_mri_raw if has_raw_mri else l_coord_mri)
                                     + self.lambda_trus * l_coord_trus) +
                self.lambda_coord * (l_coord_mri if has_raw_mri else 0.0) +
                self.lambda_hm    * (l_hm_mri + self.lambda_trus * l_hm_trus)
            )

        # Offset magnitude regularization (for residual_pred mode)
        l_offset_reg = torch.tensor(0.0, device=gt_lm_mri.device)
        if self.lambda_offset_reg > 0 and 'offset_mri' in pred:
            # Encourage small offsets: L2 penalty on offset magnitude (mm)
            offset = pred['offset_mri']  # (B, N_lm, 3) in voxel coords
            if self.coord_loss.spacing is not None:
                offset_mm = offset * self.coord_loss.spacing.to(offset.device)
            else:
                offset_mm = offset
            l_offset_reg = (offset_mm ** 2).sum(dim=-1)  # (B, N_lm)
            if valid_mask is not None:
                l_offset_reg = (l_offset_reg * valid_mask.float()).sum() / \
                               valid_mask.float().sum().clamp(min=1.0)
            else:
                l_offset_reg = l_offset_reg.mean()
            total = total + self.lambda_offset_reg * l_offset_reg

        # Auxiliary loss on raw MRI pipeline output (mainly for residual_pred mode)
        l_raw_aux = torch.tensor(0.0, device=gt_lm_mri.device)
        if self.lambda_raw_aux > 0 and is_residual_pred and 'lm_mri_raw' in pred:
            l_raw_aux = self.coord_loss(pred['lm_mri_raw'], gt_lm_mri, valid_mask, lw)
            total = total + self.lambda_raw_aux * l_raw_aux

        # Multi-task mask segmentation loss (M2-11)
        l_mask = torch.tensor(0.0, device=gt_lm_mri.device)
        if self.lambda_mask > 0 and 'mask_mri_logits' in pred:
            import torch.nn.functional as _F
            if gt_mask_mri is not None:
                l_mask_mri = _F.binary_cross_entropy_with_logits(
                    pred['mask_mri_logits'], gt_mask_mri)
            else:
                l_mask_mri = torch.tensor(0.0, device=gt_lm_mri.device)
            if gt_mask_trus is not None and 'mask_trus_logits' in pred:
                l_mask_trus = _F.binary_cross_entropy_with_logits(
                    pred['mask_trus_logits'], gt_mask_trus)
            else:
                l_mask_trus = torch.tensor(0.0, device=gt_lm_mri.device)
            l_mask = l_mask_mri + l_mask_trus
            total = total + self.lambda_mask * l_mask

        # Anatomical constraint (urethra relative to apex-base axis)
        l_anat = torch.tensor(0.0, device=gt_lm_mri.device)
        if self.lambda_anat > 0 and self.anat_loss is not None:
            l_anat_mri = self.anat_loss(pred['lm_mri'], valid_mask)
            l_anat_trus = self.anat_loss(pred['lm_trus'], valid_mask)
            l_anat = l_anat_mri + self.lambda_trus * l_anat_trus
            total = total + self.lambda_anat * l_anat

        return {
            'total':      total,
            'coord_mri':  l_coord_mri,
            'coord_mri_raw': l_coord_mri_raw,
            'coord_trus': l_coord_trus,
            'hm_mri':     l_hm_mri,
            'hm_trus':    l_hm_trus,
            'offset_reg': l_offset_reg,
            'raw_aux':    l_raw_aux,
            'mask':       l_mask,
            'anat':       l_anat,
        }

    def update_weights(self, epoch: int, max_epoch: int):
        """
        训练进度相关的权重调度：
            - epoch 0 ~ max/2: lambda_hm 从 0.5 → 0.1（减弱中间监督）
            - lambda_coord 保持 1.0
        """
        progress = min(epoch / (max_epoch / 2 + 1e-8), 1.0)
        self.lambda_hm = 0.5 * (1.0 - progress * 0.8)  # 0.5 → 0.1


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, N_lm, H, W, D = 2, 4, 32, 32, 16

    # 需要 requires_grad=True 才能调用 backward
    lm_mri_pred  = (torch.rand(B, N_lm, 3) * torch.tensor([127., 127., 63.])).to(device).requires_grad_(True)
    lm_trus_pred = (torch.rand(B, N_lm, 3) * torch.tensor([127., 127., 63.])).to(device).requires_grad_(True)
    hm_mri_raw   = torch.randn(B, N_lm, H, W, D, requires_grad=True, device=device)
    hm_trus_raw  = torch.randn(B, N_lm, H, W, D, requires_grad=True, device=device)

    pred = {
        'lm_mri':        lm_mri_pred,
        'lm_trus':       lm_trus_pred,
        'heatmaps_mri':  torch.softmax(hm_mri_raw.view(B, N_lm, -1),  dim=-1).view(B, N_lm, H, W, D),
        'heatmaps_trus': torch.softmax(hm_trus_raw.view(B, N_lm, -1), dim=-1).view(B, N_lm, H, W, D),
    }
    gt_lm_mri  = torch.rand(B, N_lm, 3).to(device) * torch.tensor([127., 127., 63.]).to(device)
    gt_lm_trus = torch.rand(B, N_lm, 3).to(device) * torch.tensor([127., 127., 63.]).to(device)
    valid_mask = torch.ones(B, N_lm, dtype=torch.bool).to(device)
    valid_mask[:, 3] = False  # urethra 缺失

    loss_fn = Module2Loss(lambda_coord=1.0, lambda_hm=0.5,
                          spacing=(0.75, 0.75, 1.25)).to(device)
    losses  = loss_fn(pred, gt_lm_mri, gt_lm_trus, valid_mask)

    for k, v in losses.items():
        print(f'  {k}: {v.item():.4f}')

    losses['total'].backward()
    print('反向传播正常')
