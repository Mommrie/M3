"""
losses.py
=========
Module 3 配准损失函数集合。

组合损失：
    L_total = λ_sim   * L_NCC      (图像相似度，ROI 加权)
            + λ_dice  * L_Dice     (Mask Dice 损失，提升 DSC)
            + λ_lm    * L_landmark  (Landmark 约束，来自 Module 2)
            + λ_reg   * L_smooth    (形变场平滑正则化)
            + λ_jac   * L_jacobian  (防止 Jacobian 折叠)

权重调度（可选）：
    训练初期：λ_lm 较高（强制关键点对齐）
    训练后期：λ_sim 提升（精细像素级配准）

坐标约定：所有 landmark 坐标为体素坐标，spacing 转换为 mm。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ──────────────────────────────────────────────────────────────────
# 1. 局部归一化互相关（Local NCC）
# ──────────────────────────────────────────────────────────────────

class LocalNCC(nn.Module):
    """
    局部归一化互相关损失（适合 MRI-TRUS 跨模态配准）。

    使用滑动窗口计算局部 NCC，比全局 NCC 对强度不均匀更鲁棒。

    Args:
        win_size:  局部窗口大小（奇数，默认 9）
    """

    def __init__(self, win_size: int = 9):
        super().__init__()
        self.win_size = win_size
        # 均值滤波核（卷积实现滑动窗口）
        win = torch.ones(1, 1, win_size, win_size, win_size) / (win_size ** 3)
        self.register_buffer('win', win)

    def forward(self,
                y_pred: torch.Tensor,
                y_true: torch.Tensor,
                mask:   Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            y_pred: (B, 1, H, W, D)  配准后图像
            y_true: (B, 1, H, W, D)  固定图像（TRUS）
            mask:   (B, 1, H, W, D)  前列腺 ROI mask（可选，屏蔽背景噪声）

        Returns:
            loss: scalar（越小越好，NCC ≈ 1 时最优，loss = 1 - NCC）
        """
        pad = self.win_size // 2
        win = self.win.to(y_pred.device)

        # 计算局部统计量
        u_pred = F.conv3d(y_pred, win, padding=pad)
        u_true = F.conv3d(y_true, win, padding=pad)

        cross     = F.conv3d(y_pred * y_true,         win, padding=pad) - u_pred * u_true
        var_pred  = F.conv3d(y_pred * y_pred,         win, padding=pad) - u_pred * u_pred
        var_true  = F.conv3d(y_true * y_true,         win, padding=pad) - u_true * u_true

        var_pred = var_pred.clamp(min=1e-5)
        var_true = var_true.clamp(min=1e-5)

        ncc = (cross ** 2) / (var_pred * var_true + 1e-8)  # (B, 1, H, W, D) ∈ [0,1]

        if mask is not None:
            # 仅在前列腺 ROI 内计算
            ncc    = ncc  * mask
            n_vox  = mask.sum().clamp(min=1.0)
            return 1.0 - ncc.sum() / n_vox
        return 1.0 - ncc.mean()


# ──────────────────────────────────────────────────────────────────
# 1b. MIND-SSC 损失（跨模态配准金标准）
# ──────────────────────────────────────────────────────────────────

class MIND_SSC(nn.Module):
    """
    MIND-SSC (Modality Independent Neighbourhood Descriptor - Self Similarity Context).

    Heinrich et al., "MIND: Modality Independent Neighbourhood Descriptor for
    Multi-Modal Deformable Registration", Medical Image Analysis, 2012.

    核心思想：为每个体素计算局部自相似性模式（与邻居对之间的结构差异），
    生成模态无关的结构描述子。MRI 和 TRUS 中相同解剖结构会产生相似的
    MIND-SSC 描述子，即使强度分布完全不同。

    SSC 变体：比较非共线邻居对之间的距离（而非中心与邻居），
    对噪声和模态差异更鲁棒。

    Args:
        delta:       邻域偏移量（默认 1 voxel）
        sigma:       高斯平滑核标准差（默认 0.8）
    """

    def __init__(self, delta: int = 1, sigma: float = 0.8):
        super().__init__()
        self.delta = delta

        # 高斯平滑核（用于 SSD 平滑）
        kernel_size = 2 * int(4 * sigma + 0.5) + 1
        half = kernel_size // 2
        coords = torch.arange(kernel_size, dtype=torch.float32) - half
        g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        g3d = g1d[:, None, None] * g1d[None, :, None] * g1d[None, None, :]
        g3d = g3d / g3d.sum()
        self.register_buffer('gauss', g3d[None, None, ...])
        self.gauss_pad = half

        # 12 个非共线邻居对 (SSC)
        d = delta
        axes = [(d, 0, 0), (-d, 0, 0),
                (0, d, 0), (0, -d, 0),
                (0, 0, d), (0, 0, -d)]
        self.pairs = []
        for i in range(len(axes)):
            for j in range(i + 1, len(axes)):
                a, b = axes[i], axes[j]
                # 非共线：两个方向不在同一轴上
                same_axis = (a[0] != 0 and b[0] != 0) or \
                            (a[1] != 0 and b[1] != 0) or \
                            (a[2] != 0 and b[2] != 0)
                if not same_axis:
                    self.pairs.append((a, b))
        # 应有 12 个非共线对

    def _shifted(self, img: torch.Tensor, shift: tuple) -> torch.Tensor:
        """沿 (dh, dw, dd) 方向平移图像，边界用 replicate padding"""
        dh, dw, dd = shift
        # 用 F.pad 处理边界（replicate 模式）
        # pad 顺序: (d_left, d_right, w_left, w_right, h_left, h_right) for 5D
        pad_d = (max(0, -dd), max(0, dd))
        pad_w = (max(0, -dw), max(0, dw))
        pad_h = (max(0, -dh), max(0, dh))
        padded = F.pad(img, pad_d + pad_w + pad_h, mode='replicate')
        # 裁剪回原始大小
        B, C, H, W, D = img.shape
        h_start = max(0, dh)
        w_start = max(0, dw)
        d_start = max(0, dd)
        return padded[:, :, h_start:h_start+H, w_start:w_start+W, d_start:d_start+D]

    def _smooth_ssd(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """计算高斯平滑的 SSD"""
        ssd = (img1 - img2) ** 2
        gauss = self.gauss.to(ssd.device, ssd.dtype)
        return F.conv3d(ssd, gauss, padding=self.gauss_pad)

    def compute_descriptor(self, img: torch.Tensor) -> torch.Tensor:
        """
        计算 MIND-SSC 描述子。

        Args:
            img: (B, 1, H, W, D)

        Returns:
            descriptor: (B, 12, H, W, D)  归一化的 MIND-SSC 描述子
        """
        channels = []
        for (s1, s2) in self.pairs:
            shifted1 = self._shifted(img, s1)
            shifted2 = self._shifted(img, s2)
            ssd = self._smooth_ssd(shifted1, shifted2)
            channels.append(ssd)

        desc = torch.cat(channels, dim=1)  # (B, 12, H, W, D)

        # MIND 归一化：exp(-D / V(x))
        # V(x) = mean SSD across channels（局部方差估计）
        var = desc.mean(dim=1, keepdim=True).clamp(min=1e-6)
        desc = torch.exp(-desc / var)

        return desc

    def forward(self,
                moved: torch.Tensor,
                fixed: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        MIND-SSC 损失：配准后图像与固定图像描述子之间的 SSD。

        Args:
            moved: (B, 1, H, W, D)  配准后图像
            fixed: (B, 1, H, W, D)  固定图像
            mask:  (B, 1, H, W, D)  ROI mask（可选）

        Returns:
            loss: scalar
        """
        mind_moved = self.compute_descriptor(moved)
        mind_fixed = self.compute_descriptor(fixed)

        diff = (mind_moved - mind_fixed) ** 2  # (B, 12, H, W, D)

        if mask is not None:
            diff = diff * mask  # mask 广播到 12 channels
            n_vox = mask.sum().clamp(min=1.0) * diff.shape[1]
            return diff.sum() / n_vox
        return diff.mean()


# ──────────────────────────────────────────────────────────────────
# 2. Landmark 约束损失
# ──────────────────────────────────────────────────────────────────

class LandmarkConstraintLoss(nn.Module):
    """
    解剖关键点约束损失（来自 Module 2 输出）。

    公式：L_lm = || Warp(P_MRI, φ_final) - P_TRUS ||² （物理距离 mm²）

    Args:
        spacing:     (H_mm, W_mm, D_mm) 物理间距，用于转换 mm 距离
    """

    def __init__(self, spacing: Tuple[float, float, float] = (0.75, 0.75, 1.25)):
        super().__init__()
        self.register_buffer('spacing',
                             torch.tensor(spacing, dtype=torch.float32))

    def forward(self,
                warped_lm_mri:  torch.Tensor,
                target_lm_trus: torch.Tensor,
                valid_mask:     Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            warped_lm_mri:  (B, N_lm, 3) Warp(P_MRI, φ_final) 体素坐标
            target_lm_trus: (B, N_lm, 3) P_TRUS 体素坐标（来自 Module 2）
            valid_mask:     (B, N_lm) Bool

        Returns:
            loss: scalar (mm²)
        """
        sp   = self.spacing.to(warped_lm_mri.device)
        diff = (warped_lm_mri - target_lm_trus) * sp  # (B, N, 3) in mm
        l2   = (diff ** 2).sum(dim=-1)                 # (B, N) mm²

        if valid_mask is not None:
            l2      = l2 * valid_mask.float()
            n_valid = valid_mask.float().sum().clamp(min=1.0)
            return l2.sum() / n_valid
        return l2.mean()


# ──────────────────────────────────────────────────────────────────
# 3. 形变场平滑正则化（BendingEnergy）
# ──────────────────────────────────────────────────────────────────

class BendingEnergyLoss(nn.Module):
    """
    Bending Energy 正则化：惩罚形变场的二阶导数。

    使用有限差分近似：
        L_be = Σ (∂²φ/∂h²)² + (∂²φ/∂w²)² + (∂²φ/∂d²)²
               + (∂²φ/∂h∂w)² + (∂²φ/∂h∂d)² + (∂²φ/∂w∂d)²
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def _diff(x: torch.Tensor, dim: int) -> torch.Tensor:
        """一阶有限差分"""
        return x.narrow(dim, 1, x.size(dim) - 1) - \
               x.narrow(dim, 0, x.size(dim) - 1)

    def forward(self, ddf: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ddf: (B, 3, H, W, D) 形变场

        Returns:
            loss: scalar
        """
        # 对每个维度计算一阶差分 (H, W, D 方向)
        d_h = self._diff(ddf, 2)  # (B, 3, H-1, W, D)
        d_w = self._diff(ddf, 3)  # (B, 3, H, W-1, D)
        d_d = self._diff(ddf, 4)  # (B, 3, H, W, D-1)

        # 二阶差分（沿同一方向）
        dd_hh = self._diff(d_h, 2)
        dd_ww = self._diff(d_w, 3)
        dd_dd = self._diff(d_d, 4)

        # 交叉差分（沿不同方向）
        dd_hw = self._diff(d_h, 3)
        dd_hd = self._diff(d_h, 4)
        dd_wd = self._diff(d_w, 4)

        be = (dd_hh ** 2).mean() + (dd_ww ** 2).mean() + (dd_dd ** 2).mean() + \
             2 * ((dd_hw ** 2).mean() + (dd_hd ** 2).mean() + (dd_wd ** 2).mean())

        return be


# ──────────────────────────────────────────────────────────────────
# 4. Soft Dice 损失（mask overlap 监督）
# ──────────────────────────────────────────────────────────────────

class SoftDiceLoss(nn.Module):
    """
    软 Dice 损失，直接监督 mask 重叠（提升 DSC）。

    使用软二值化（sigmoid 近似）使梯度可以通过 mask 传回 DDF。
    与 vxm.losses.Dice().loss 等价。

    L_dice = 1 - (2 * |moved_mask ∩ fixed_mask| + ε) / (|moved_mask| + |fixed_mask| + ε)
    """

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def forward(self,
                moved_mask:  torch.Tensor,
                fixed_mask:  torch.Tensor) -> torch.Tensor:
        """
        Args:
            moved_mask: (B, 1, H, W, D)  Warp(moving_mask, φ)，连续值（需软二值化）
            fixed_mask: (B, 1, H, W, D)  固定 mask（二值，0 or 1）

        Returns:
            loss: scalar（1 - mean_dice）
        """
        # 软二值化（对 moved_mask 保持梯度）
        moved_bin = torch.sigmoid((moved_mask - 0.5) * 20)
        fixed_bin = (fixed_mask > 0.5).float()

        inter = (moved_bin * fixed_bin).sum(dim=[2, 3, 4])           # (B, 1)
        union = moved_bin.sum(dim=[2, 3, 4]) + fixed_bin.sum(dim=[2, 3, 4])  # (B, 1)
        dice  = (2 * inter + self.eps) / (union + self.eps)          # (B, 1)
        return 1.0 - dice.mean()


# ──────────────────────────────────────────────────────────────────
# 5b. Contour Awareness Loss（轮廓感知损失, IPMI 2025 inspired）
# ──────────────────────────────────────────────────────────────────

class ContourLoss(nn.Module):
    """
    Penalizes misalignment of mask contours between warped moving mask
    and fixed mask. Uses spatial gradients to extract contours.

    L_contour = MSE(contour(moved_mask), contour(fixed_mask))

    Contour extraction: magnitude of 3D spatial gradient of mask.
    """

    def __init__(self):
        super().__init__()

    def _extract_contour(self, mask: torch.Tensor) -> torch.Tensor:
        """Extract contour via magnitude of spatial gradients."""
        # Spatial gradients (forward differences, zero-padded)
        gh = F.pad(mask[:, :, 1:, :, :] - mask[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
        gw = F.pad(mask[:, :, :, 1:, :] - mask[:, :, :, :-1, :], (0, 0, 0, 1))
        gd = F.pad(mask[:, :, :, :, 1:] - mask[:, :, :, :, :-1], (0, 1))
        contour = (gh ** 2 + gw ** 2 + gd ** 2).sqrt()
        return contour

    def forward(self, moved_mask: torch.Tensor, fixed_mask: torch.Tensor) -> torch.Tensor:
        contour_moved = self._extract_contour(moved_mask)
        contour_fixed = self._extract_contour(fixed_mask)
        return F.mse_loss(contour_moved, contour_fixed)


# ──────────────────────────────────────────────────────────────────
# 5. Jacobian 行列式惩罚（防止折叠）
# ──────────────────────────────────────────────────────────────────

class JacobianRegLoss(nn.Module):
    """
    惩罚负 Jacobian 行列式（防止形变场折叠）。

    L_jac = mean(ReLU(-det(J(φ))))

    使用完整 3x3 Jacobian 矩阵：
        J = I + ∇(ddf)
        det(J) = a(ei - fh) - b(di - fg) + c(dh - eg)
    """

    def __init__(self):
        super().__init__()

    def forward(self, ddf: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ddf: (B, 3, H, W, D) 形变场

        Returns:
            loss: scalar
        """
        # Spatial gradients via forward finite differences (pad to keep size)
        def grad_h(f): return F.pad(f[:, :, 1:, :, :] - f[:, :, :-1, :, :], (0,0,0,0,0,1))
        def grad_w(f): return F.pad(f[:, :, :, 1:, :] - f[:, :, :, :-1, :], (0,0,0,1))
        def grad_d(f): return F.pad(f[:, :, :, :, 1:] - f[:, :, :, :, :-1], (0,1))

        ddf_h = ddf[:, 0:1]  # (B, 1, H, W, D)
        ddf_w = ddf[:, 1:2]
        ddf_d = ddf[:, 2:3]

        # Full 3x3 Jacobian: J = I + ∇(ddf)
        # Row 1: [1+∂ddf_h/∂h, ∂ddf_h/∂w, ∂ddf_h/∂d]
        a = 1.0 + grad_h(ddf_h)
        b = grad_w(ddf_h)
        c = grad_d(ddf_h)
        # Row 2: [∂ddf_w/∂h, 1+∂ddf_w/∂w, ∂ddf_w/∂d]
        d = grad_h(ddf_w)
        e = 1.0 + grad_w(ddf_w)
        f = grad_d(ddf_w)
        # Row 3: [∂ddf_d/∂h, ∂ddf_d/∂w, 1+∂ddf_d/∂d]
        g = grad_h(ddf_d)
        h = grad_w(ddf_d)
        i = 1.0 + grad_d(ddf_d)

        # det(J) = a(ei - fh) - b(di - fg) + c(dh - eg)
        jac_det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

        # Penalize negative Jacobian determinant
        neg_jac = F.relu(-jac_det)
        return neg_jac.mean()


# ──────────────────────────────────────────────────────────────────
# 6. 总损失（组合 + 权重调度）
# ──────────────────────────────────────────────────────────────────

class Module3Loss(nn.Module):
    """
    Module 3 配准总损失。

    L_total = λ_sim   * L_NCC
            + λ_mind  * L_MIND_SSC
            + λ_dice  * L_Dice
            + λ_lm    * L_landmark
            + λ_reg   * L_smooth
            + λ_jac   * L_jacobian

    Args:
        lambda_sim:    NCC 损失权重（默认 1.0）
        lambda_mind:   MIND-SSC 损失权重（默认 0.0，设 >0 启用）
        lambda_dice:   Dice 损失权重（默认 1.0）
        lambda_lm:     Landmark 约束权重（默认 2.0）
        lambda_reg:    平滑正则化权重（默认 0.01）
        lambda_jac:    Jacobian 惩罚权重（默认 0.0，可在训练后期开启）
        spacing:       物理间距（mm/vx）
        ncc_win:       NCC 窗口大小
        mind_delta:    MIND-SSC 邻域偏移
        mind_sigma:    MIND-SSC 高斯核标准差
        multiscale:    是否启用多尺度 NCC+MIND（1/4, 1/2, full resolution）
    """

    def __init__(self,
                 lambda_sim:  float = 1.0,
                 lambda_mind: float = 0.0,
                 lambda_dice: float = 1.0,
                 lambda_lm:   float = 2.0,
                 lambda_reg:  float = 0.01,
                 lambda_jac:  float = 0.0,
                 lambda_lm_min: float = 0.5,
                 lambda_contour: float = 0.0,
                 spacing:     tuple = (0.75, 0.75, 1.25),
                 ncc_win:     int   = 9,
                 mind_delta:  int   = 1,
                 mind_sigma:  float = 0.8,
                 multiscale:  bool  = False):
        super().__init__()
        self.lambda_sim  = lambda_sim
        self.lambda_mind = lambda_mind
        self.lambda_dice = lambda_dice
        self.lambda_lm   = lambda_lm
        self.lambda_lm_init = lambda_lm
        self.lambda_lm_min = lambda_lm_min
        self.lambda_reg  = lambda_reg
        self.lambda_jac  = lambda_jac
        self.lambda_contour = lambda_contour
        self.multiscale  = multiscale

        self.ncc_loss      = LocalNCC(win_size=ncc_win)
        self.mind_loss     = MIND_SSC(delta=mind_delta, sigma=mind_sigma)
        self.dice_loss     = SoftDiceLoss()
        self.landmark_loss = LandmarkConstraintLoss(spacing=spacing)
        self.smooth_loss   = BendingEnergyLoss()
        self.jac_loss      = JacobianRegLoss()
        self.contour_loss  = ContourLoss() if lambda_contour > 0 else None

        # Multi-scale: NCC at 1/2 uses smaller window, MIND reuses same instance
        if multiscale:
            ncc_win_half = max(5, ncc_win // 2 + 1 if (ncc_win // 2) % 2 == 0 else ncc_win // 2)
            self.ncc_loss_half = LocalNCC(win_size=ncc_win_half)
            self.ncc_loss_quarter = LocalNCC(win_size=max(3, ncc_win_half // 2 + 1 if (ncc_win_half // 2) % 2 == 0 else ncc_win_half // 2))
            self.mind_loss_half = MIND_SSC(delta=mind_delta, sigma=mind_sigma)

    def _compute_sim_multiscale(self, moved, fixed, roi_mask, device):
        """Compute NCC+MIND at full, 1/2, and 1/4 resolution."""
        # Full resolution
        l_ncc_full = self.ncc_loss(moved, fixed, mask=roi_mask)
        l_mind_full = self.mind_loss(moved, fixed, mask=roi_mask) if self.lambda_mind > 0 else torch.tensor(0.0, device=device)

        # 1/2 resolution
        moved_half = F.avg_pool3d(moved, 2)
        fixed_half = F.avg_pool3d(fixed, 2)
        mask_half = F.avg_pool3d(roi_mask.float(), 2) > 0.5 if roi_mask is not None else None
        if mask_half is not None:
            mask_half = mask_half.float()

        l_ncc_half = self.ncc_loss_half(moved_half, fixed_half, mask=mask_half)
        l_mind_half = self.mind_loss_half(moved_half, fixed_half, mask=mask_half) if self.lambda_mind > 0 else torch.tensor(0.0, device=device)

        # 1/4 resolution
        moved_quarter = F.avg_pool3d(moved_half, 2)
        fixed_quarter = F.avg_pool3d(fixed_half, 2)
        mask_quarter = F.avg_pool3d(mask_half, 2) > 0.5 if mask_half is not None else None
        if mask_quarter is not None:
            mask_quarter = mask_quarter.float()

        l_ncc_quarter = self.ncc_loss_quarter(moved_quarter, fixed_quarter, mask=mask_quarter)

        # Weighted sum: [quarter=0.25, half=0.5, full=1.0]
        l_ncc = 1.0 * l_ncc_full + 0.5 * l_ncc_half + 0.25 * l_ncc_quarter
        l_mind = 1.0 * l_mind_full + 0.5 * l_mind_half  # No MIND at 1/4 (too coarse)

        return l_ncc, l_mind

    def forward(self,
                moved:          torch.Tensor,
                fixed:          torch.Tensor,
                ddf:            torch.Tensor,
                warped_lm_mri:  Optional[torch.Tensor] = None,
                target_lm_trus: Optional[torch.Tensor] = None,
                valid_mask:     Optional[torch.Tensor] = None,
                roi_mask:       Optional[torch.Tensor] = None,
                moved_mask:     Optional[torch.Tensor] = None,
                fixed_mask:     Optional[torch.Tensor] = None,
                ) -> dict:
        """
        Args:
            moved:          (B, 1, H, W, D)  配准后图像
            fixed:          (B, 1, H, W, D)  固定图像（TRUS）
            ddf:            (B, 3, H, W, D)  形变场（δφ，用于正则化）
            warped_lm_mri:  (B, N, 3)        Warp(P_MRI, φ_final) 体素坐标（可选）
            target_lm_trus: (B, N, 3)        P_TRUS 体素坐标（可选）
            valid_mask:     (B, N)           Bool（可选）
            roi_mask:       (B, 1, H, W, D)  前列腺 ROI mask（可选，用于 NCC）
            moved_mask:     (B, 1, H, W, D)  Warp(moving_mask, φ)（可选，用于 Dice）
            fixed_mask:     (B, 1, H, W, D)  固定 mask（可选，用于 Dice）

        Returns:
            dict with keys: total, ncc, mind, dice, landmark, smooth, jacobian
        """
        # 图像相似度（NCC + MIND）
        if self.multiscale:
            l_ncc, l_mind = self._compute_sim_multiscale(moved, fixed, roi_mask, ddf.device)
        else:
            l_ncc = self.ncc_loss(moved, fixed, mask=roi_mask)
            if self.lambda_mind > 0:
                l_mind = self.mind_loss(moved, fixed, mask=roi_mask)
            else:
                l_mind = torch.tensor(0.0, device=ddf.device)

        # Dice mask 监督（提升 DSC）
        if moved_mask is not None and fixed_mask is not None and self.lambda_dice > 0:
            l_dice = self.dice_loss(moved_mask, fixed_mask)
        else:
            l_dice = torch.tensor(0.0, device=ddf.device)

        # Landmark 约束（Module 2 提供）
        if warped_lm_mri is not None and target_lm_trus is not None:
            l_lm = self.landmark_loss(warped_lm_mri, target_lm_trus, valid_mask)
        else:
            l_lm = torch.tensor(0.0, device=ddf.device)

        # 平滑正则化
        l_smooth = self.smooth_loss(ddf)

        # Jacobian 惩罚
        l_jac = self.jac_loss(ddf) if self.lambda_jac > 0 else \
                torch.tensor(0.0, device=ddf.device)

        # Contour 轮廓感知损失
        if self.contour_loss is not None and moved_mask is not None and fixed_mask is not None:
            l_contour = self.contour_loss(moved_mask, fixed_mask)
        else:
            l_contour = torch.tensor(0.0, device=ddf.device)

        total = (self.lambda_sim  * l_ncc
                 + self.lambda_mind * l_mind
                 + self.lambda_dice * l_dice
                 + self.lambda_lm  * l_lm
                 + self.lambda_reg * l_smooth
                 + self.lambda_jac * l_jac
                 + self.lambda_contour * l_contour)

        return {
            'total':    total,
            'ncc':      l_ncc,
            'mind':     l_mind,
            'dice':     l_dice,
            'landmark': l_lm,
            'smooth':   l_smooth,
            'jacobian': l_jac,
            'contour':  l_contour,
        }

    def update_weights(self, epoch: int, max_epoch: int):
        """
        权重调度：训练初期强制关键点对齐，后期精细像素级配准。
            λ_lm:    初期 lambda_lm_init → 后期 lambda_lm_min
            λ_sim:   初期 1.0 → 后期 2.0
            λ_mind:  保持恒定（已设定的值）
        """
        progress = min(epoch / (max_epoch + 1e-8), 1.0)
        self.lambda_lm = max(self.lambda_lm_min,
                             self.lambda_lm_init * (1.0 - progress))
        # 只调度 NCC，MIND-SSC 保持恒定
        base_sim = 1.0 if self.lambda_sim > 0 else 0.0
        self.lambda_sim = base_sim * (1.0 + progress)
        if epoch > max_epoch * 0.5:
            self.lambda_jac = 0.1  # 后半段开启 Jacobian 惩罚


# ──────────────────────────────────────────────────────────────────
# 逆一致性损失 (Inverse Consistency Loss)
# ──────────────────────────────────────────────────────────────────

class InverseConsistencyLoss(nn.Module):
    """
    逆一致性正则化：compose(ddf_fwd, ddf_bwd) ≈ identity。

    双向 DDF 组合后应接近零位移（前向+反向 = 不动）。
    对称计算：L_IC = (||φ_fwd∘φ_bwd||² + ||φ_bwd∘φ_fwd||²) / 2
    """

    def forward(self, ddf_fwd: torch.Tensor, ddf_bwd: torch.Tensor) -> torch.Tensor:
        from models.module_3_reg.warp import compose_ddfs
        composed_fb = compose_ddfs(ddf_fwd, ddf_bwd)
        composed_bf = compose_ddfs(ddf_bwd, ddf_fwd)
        return ((composed_fb ** 2).mean() + (composed_bf ** 2).mean()) / 2


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B = 2

    moved      = torch.randn(B, 1, 128, 128, 64).to(device)
    fixed      = torch.randn(B, 1, 128, 128, 64).to(device)
    ddf        = torch.randn(B, 3, 128, 128, 64, requires_grad=True).to(device) * 0.1
    wlm_mri    = (torch.rand(B, 4, 3) * torch.tensor([127., 127., 63.])).to(device).requires_grad_(True)
    tgt_trus   = torch.rand(B, 4, 3).to(device) * torch.tensor([127., 127., 63.]).to(device)
    valid      = torch.ones(B, 4, dtype=torch.bool).to(device)
    moved_mask = torch.sigmoid(torch.randn(B, 1, 128, 128, 64)).to(device)
    fixed_mask = (torch.rand(B, 1, 128, 128, 64) > 0.5).float().to(device)

    # 测试 MIND-SSC 单独
    print('=== MIND-SSC 描述子测试 ===')
    mind_fn = MIND_SSC(delta=1, sigma=0.8).to(device)
    desc = mind_fn.compute_descriptor(moved)
    print(f'  MIND-SSC descriptor shape: {desc.shape}')  # (B, 12, H, W, D)
    print(f'  Descriptor range: [{desc.min():.4f}, {desc.max():.4f}]')
    l_mind = mind_fn(moved, fixed)
    print(f'  MIND-SSC loss: {l_mind.item():.4f}')

    # 测试完整损失（含 MIND-SSC）
    print('\n=== Module3Loss 完整测试（含 MIND-SSC）===')
    loss_fn = Module3Loss(lambda_sim=1.0, lambda_mind=1.0, lambda_dice=1.0,
                          lambda_lm=2.0, lambda_reg=0.01).to(device)
    losses  = loss_fn(moved, fixed, ddf, wlm_mri, tgt_trus, valid,
                      roi_mask=fixed_mask, moved_mask=moved_mask, fixed_mask=fixed_mask)

    for k, v in losses.items():
        print(f'  {k}: {v.item():.4f}')

    losses['total'].backward()
    print('反向传播正常')
