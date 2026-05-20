"""
visual_prompting.py
===================
图谱引导视觉提示模块 —— Module 2 的核心创新点。

功能：
  1. VisualPromptExtractor  — 从 Atlas 特征图提取 Landmark 提示向量
  2. CrossCorrelation3D     — 用提示向量在目标特征图上互相关搜索，生成 Heatmap
  3. RigidAligner           — Atlas → Patient 重心对齐（消除 FOV 偏移）

设计细节：
  - 使用 3×3×3 邻域特征（而非单点），提升鲁棒性
  - Cross-Correlation 采用 Grouped Depthwise Conv 实现，O(C·H·W·D) 效率
  - 输出 Heatmap 经 Softmax 归一化，可直接用于 soft-argmax 坐标提取

坐标约定：
  - 所有 landmark 坐标为 voxel 整数坐标 (h, w, d)，范围 [0, 127/63]
  - 特征图坐标：voxel_coord / 4（1/4 scale 下采样）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


# ──────────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────────

FEAT_SCALE   = 4      # backbone 下采样倍数
FEAT_SIZE    = (32, 32, 16)  # 特征图空间尺寸
IMAGE_SIZE   = (128, 128, 64)


# ──────────────────────────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────────────────────────

def voxel_to_feat_coords(voxel_coords: torch.Tensor,
                          scale: int = FEAT_SCALE) -> torch.Tensor:
    """
    将体素坐标（图像空间）转换到特征图坐标。

    Args:
        voxel_coords: (..., 3) 体素坐标 [h, w, d]，范围 [0, 127/63]
        scale:        下采样倍数

    Returns:
        feat_coords: (..., 3) 特征图坐标 [h', w', d']
    """
    return voxel_coords / scale


def feat_to_voxel_coords(feat_coords: torch.Tensor,
                          scale: int = FEAT_SCALE) -> torch.Tensor:
    """特征图坐标 → 体素坐标"""
    return feat_coords * scale


def soft_argmax_3d(heatmap: torch.Tensor) -> torch.Tensor:
    """
    从 3D Heatmap 提取 soft-argmax 坐标（可微）。

    Args:
        heatmap: (B, D_h, D_w, D_d) 概率分布（Softmax 归一化后）

    Returns:
        coords: (B, 3) [h, w, d] 特征图坐标（float）
    """
    B, H, W, D = heatmap.shape
    device = heatmap.device

    # 创建坐标网格
    h_grid = torch.arange(H, dtype=torch.float32, device=device)
    w_grid = torch.arange(W, dtype=torch.float32, device=device)
    d_grid = torch.arange(D, dtype=torch.float32, device=device)

    # h_map: (H, W, D)
    h_map = h_grid.view(H, 1, 1).expand(H, W, D)
    w_map = w_grid.view(1, W, 1).expand(H, W, D)
    d_map = d_grid.view(1, 1, D).expand(H, W, D)

    # soft-argmax：期望坐标
    h_coord = (heatmap * h_map).sum(dim=(1, 2, 3))  # (B,)
    w_coord = (heatmap * w_map).sum(dim=(1, 2, 3))
    d_coord = (heatmap * d_map).sum(dim=(1, 2, 3))

    return torch.stack([h_coord, w_coord, d_coord], dim=-1)  # (B, 3)


# ──────────────────────────────────────────────────────────────────
# 1. 视觉提示提取器
# ──────────────────────────────────────────────────────────────────

class VisualPromptExtractor(nn.Module):
    """
    从 Atlas 特征图 + Atlas Landmark 坐标提取视觉提示向量。

    操作：
        1. 将 Landmark voxel 坐标映射到特征图坐标
        2. 用 grid_sample 提取 3×3×3 邻域特征
        3. 经小型 MLP 压缩为固定维度提示向量

    Args:
        feat_dim:    backbone 输出特征维度（默认 64）
        prompt_dim:  提示向量维度（默认 64，与 feat_dim 相同）
        roi_size:    提取邻域大小（默认 3，即 3×3×3）
    """

    def __init__(self,
                 feat_dim: int = 64,
                 prompt_dim: int = 64,
                 roi_size: int = 3):
        super().__init__()
        self.feat_dim   = feat_dim
        self.prompt_dim = prompt_dim
        self.roi_size   = roi_size

        roi_flat = feat_dim * roi_size ** 3  # 64 * 27 = 1728
        self.mlp = nn.Sequential(
            nn.Linear(roi_flat, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, prompt_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _sample_roi(self,
                    feat_map: torch.Tensor,
                    center_feat: torch.Tensor) -> torch.Tensor:
        """
        从特征图中提取 center 周围 roi_size³ 的特征块。

        Args:
            feat_map:     (B, C, H, W, D) 特征图
            center_feat:  (B, 3) 特征图坐标 [h', w', d']（float）

        Returns:
            roi_feat: (B, C * roi_size³) 展平的邻域特征
        """
        B, C, H, W, D = feat_map.shape
        r = self.roi_size // 2  # half radius = 1

        device = feat_map.device

        # 生成 roi_size³ 的偏移网格
        offsets = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        # (roi_size,) → (roi_size, roi_size, roi_size, 3)
        oh, ow, od = torch.meshgrid(offsets, offsets, offsets, indexing='ij')
        offset_grid = torch.stack([oh, ow, od], dim=-1)  # (R, R, R, 3)
        offset_grid = offset_grid.view(1, -1, 3)         # (1, R³, 3)

        # center_feat: (B, 3) → (B, 1, 3)
        centers = center_feat.unsqueeze(1)  # (B, 1, 3)

        # 采样点（特征图坐标）
        sample_coords = centers + offset_grid  # (B, R³, 3) [h', w', d']

        # 归一化到 [-1, 1]（grid_sample 要求）
        # grid_sample 接受坐标顺序 (x, y, z) = (d, w, h)
        norm_h = sample_coords[..., 0] / (H - 1) * 2 - 1
        norm_w = sample_coords[..., 1] / (W - 1) * 2 - 1
        norm_d = sample_coords[..., 2] / (D - 1) * 2 - 1
        # grid shape: (B, 1, 1, R³, 3) with order (x=d, y=w, z=h)
        grid = torch.stack([norm_d, norm_w, norm_h], dim=-1)
        grid = grid.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, R³, 3)

        # grid_sample: input (B, C, H, W, D) → output (B, C, 1, 1, R³)
        sampled = F.grid_sample(feat_map, grid,
                                mode='bilinear',
                                padding_mode='border',
                                align_corners=True)
        # → (B, C, R³)
        sampled = sampled.squeeze(2).squeeze(2)  # (B, C, R³)
        return sampled.permute(0, 2, 1).reshape(B, -1)  # (B, C*R³)

    def forward(self,
                atlas_feat: torch.Tensor,
                atlas_landmarks_voxel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            atlas_feat:             (B, C, H, W, D) Atlas 特征图
            atlas_landmarks_voxel:  (B, N_lm, 3)   Atlas landmark voxel 坐标

        Returns:
            prompts: (B, N_lm, prompt_dim) 提示向量
        """
        B, N_lm, _ = atlas_landmarks_voxel.shape

        # voxel → 特征图坐标
        lm_feat_coords = voxel_to_feat_coords(atlas_landmarks_voxel)  # (B, N_lm, 3)

        prompts = []
        for i in range(N_lm):
            center = lm_feat_coords[:, i, :]  # (B, 3)
            roi    = self._sample_roi(atlas_feat, center)  # (B, C*R³)
            prompt = self.mlp(roi)  # (B, prompt_dim)
            prompts.append(prompt)

        return torch.stack(prompts, dim=1)  # (B, N_lm, prompt_dim)


# ──────────────────────────────────────────────────────────────────
# 2. 3D 互相关搜索
# ──────────────────────────────────────────────────────────────────

class CrossCorrelation3D(nn.Module):
    """
    用提示向量在目标特征图上做互相关搜索，输出归一化 Heatmap。

    实现：
        对每个 landmark，用 prompt 向量（作为 1×1×1 卷积核）与特征图做点积。
        输出经 Softmax 归一化 → 概率 Heatmap。

    Args:
        feat_dim:   特征维度（需与 prompt_dim 一致）
        temperature: Softmax 温度（越小越尖锐，训练初期建议较高）
    """

    def __init__(self, feat_dim: int = 64, temperature: float = 0.1):
        super().__init__()
        self.feat_dim    = feat_dim
        self.temperature = temperature

        # 可学习的通道压缩（optional，提升表达能力）
        self.proj = nn.Conv3d(feat_dim, feat_dim, kernel_size=1, bias=False)
        nn.init.eye_(self.proj.weight.squeeze(-1).squeeze(-1).squeeze(-1))

    def forward(self,
                query_feat: torch.Tensor,
                prompts:    torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query_feat: (B, C, H, W, D) 目标图像特征图（MRI 或 TRUS）
            prompts:    (B, N_lm, C)    提示向量

        Returns:
            heatmaps:  (B, N_lm, H, W, D) Softmax 归一化 Heatmap
            coarse_coords: (B, N_lm, 3) soft-argmax 特征图坐标
        """
        B, C, H, W, D = query_feat.shape
        N_lm = prompts.shape[1]

        feat_proj = self.proj(query_feat)  # (B, C, H, W, D)

        heatmaps_list = []
        coarse_list   = []

        for i in range(N_lm):
            # 提示向量作为 1×1×1 卷积核：(B, C) → (B, 1, C, 1, 1, 1)
            kernel = prompts[:, i, :]          # (B, C)
            kernel = kernel.view(B, C, 1, 1, 1)  # (B, C, 1, 1, 1)

            # 逐 batch 计算（避免 batch-varying kernel 的实现复杂度）
            scores_list = []
            for b in range(B):
                # (1, C, H, W, D) * (C, 1, 1, 1) sum → (1, H, W, D)
                # 等价于 dot product: sum over C
                score = (feat_proj[b:b+1] * kernel[b:b+1]).sum(dim=1,
                                                                 keepdim=True)
                scores_list.append(score)

            scores = torch.cat(scores_list, dim=0)  # (B, 1, H, W, D)
            scores = scores.squeeze(1)               # (B, H, W, D)

            # Softmax 归一化（flat over H*W*D）
            scores_flat = scores.view(B, -1) / self.temperature
            probs_flat  = torch.softmax(scores_flat, dim=-1)
            heatmap     = probs_flat.view(B, H, W, D)

            # soft-argmax 提取粗略坐标
            coarse = soft_argmax_3d(heatmap)  # (B, 3)

            heatmaps_list.append(heatmap)
            coarse_list.append(coarse)

        heatmaps      = torch.stack(heatmaps_list, dim=1)  # (B, N_lm, H, W, D)
        coarse_coords = torch.stack(coarse_list,   dim=1)  # (B, N_lm, 3)

        return heatmaps, coarse_coords


# ──────────────────────────────────────────────────────────────────
# 2b. Correlation Volume Matcher (M2-9: CorrMLP-style)
# ──────────────────────────────────────────────────────────────────

class CorrelationVolumeMatcher(nn.Module):
    """
    CorrMLP-style correlation volume matcher for landmark detection.

    Instead of simple dot-product cross-correlation, this module:
    1. Computes multi-head correlation volumes between prompts and features
    2. Applies spatial convolutions to capture local context
    3. Uses MLP to fuse multi-head correlations into final heatmap

    This produces sharper, more discriminative heatmaps, especially for
    cross-modal matching (MRI-TRUS) where simple dot-product fails.

    Interface-compatible with CrossCorrelation3D (drop-in replacement).

    Args:
        feat_dim:    Feature dimension (must match prompt_dim)
        n_heads:     Number of correlation heads (default 4)
        temperature: Softmax temperature for final heatmap
    """

    def __init__(self, feat_dim: int = 64, n_heads: int = 4,
                 temperature: float = 0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_heads = n_heads
        self.head_dim = feat_dim // n_heads
        self.temperature = temperature

        assert feat_dim % n_heads == 0, \
            f"feat_dim={feat_dim} must be divisible by n_heads={n_heads}"

        # Learnable projection for query and key (multi-head)
        self.query_proj = nn.Conv3d(feat_dim, feat_dim, kernel_size=1, bias=False)
        self.key_proj = nn.Linear(feat_dim, feat_dim, bias=False)

        # Spatial context convolutions on correlation volume
        # Process each head's correlation map to extract spatial patterns
        self.spatial_conv = nn.Sequential(
            nn.Conv3d(n_heads, n_heads * 2, kernel_size=3, padding=1,
                      groups=n_heads),  # depthwise per head
            nn.GroupNorm(n_heads, n_heads * 2),
            nn.GELU(),
            nn.Conv3d(n_heads * 2, n_heads, kernel_size=3, padding=1,
                      groups=n_heads),
            nn.GroupNorm(n_heads, n_heads),
            nn.GELU(),
        )

        # Head fusion MLP: merge multi-head correlations → single score map
        self.head_fuse = nn.Sequential(
            nn.Conv3d(n_heads, n_heads, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(n_heads, 1, kernel_size=1),
        )

    def forward(self,
                query_feat: torch.Tensor,
                prompts:    torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query_feat: (B, C, H, W, D) target image features
            prompts:    (B, N_lm, C)    prompt vectors from atlas

        Returns:
            heatmaps:      (B, N_lm, H, W, D) Softmax-normalized heatmaps
            coarse_coords: (B, N_lm, 3) soft-argmax feature-space coordinates
        """
        B, C, H, W, D = query_feat.shape
        N_lm = prompts.shape[1]
        K = self.n_heads
        d = self.head_dim

        # Project query features: (B, C, H, W, D)
        q = self.query_proj(query_feat)  # (B, C, H, W, D)
        # Reshape to multi-head: (B, K, d, H, W, D)
        q = q.view(B, K, d, H, W, D)

        # Project prompts (keys): (B, N_lm, C) → (B, N_lm, K, d)
        k = self.key_proj(prompts)  # (B, N_lm, C)
        k = k.view(B, N_lm, K, d)

        heatmaps_list = []
        coarse_list = []

        for i in range(N_lm):
            # Multi-head correlation: dot product per head
            # q: (B, K, d, H, W, D), k_i: (B, K, d)
            k_i = k[:, i, :, :]  # (B, K, d)
            k_i = k_i.view(B, K, d, 1, 1, 1)  # broadcast over spatial dims

            # Correlation per head: sum over d dimension
            corr = (q * k_i).sum(dim=2)  # (B, K, H, W, D)
            corr = corr / (d ** 0.5)  # scale by sqrt(head_dim)

            # Spatial context processing
            corr_ctx = self.spatial_conv(corr) + corr  # residual (B, K, H, W, D)

            # Fuse heads → single score map
            score = self.head_fuse(corr_ctx)  # (B, 1, H, W, D)
            score = score.squeeze(1)  # (B, H, W, D)

            # Softmax → heatmap
            score_flat = score.view(B, -1) / self.temperature
            probs_flat = torch.softmax(score_flat, dim=-1)
            heatmap = probs_flat.view(B, H, W, D)

            # Soft-argmax → coarse coordinates
            coarse = soft_argmax_3d(heatmap)  # (B, 3)

            heatmaps_list.append(heatmap)
            coarse_list.append(coarse)

        heatmaps = torch.stack(heatmaps_list, dim=1)       # (B, N_lm, H, W, D)
        coarse_coords = torch.stack(coarse_list, dim=1)     # (B, N_lm, 3)

        return heatmaps, coarse_coords


# ──────────────────────────────────────────────────────────────────
# 3. 刚性对齐（Atlas → Patient 重心对齐）
# ──────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────
# 2b. 跨模态提示适配器
# ──────────────────────────────────────────────────────────────────

class CrossModalPromptAdapter(nn.Module):
    """
    将 MRI 视觉提示适配为 TRUS 匹配用提示。

    核心问题：MRI 提示捕获的是 MRI 模态外观特征，直接用于 TRUS
    Cross-Correlation 时，跨模态外观差异导致匹配失败（TRUS TRE ~27mm）。

    设计：
        - 2 层 MLP + GELU，学习 MRI prompt → TRUS prompt 映射
        - Gated 残差连接（gate 初始化 ≈ 0.12，训练初期近似恒等，
          逐步学习跨模态转换）
        - 参数量轻量：feat_dim=64 → ~16.5K params

    Args:
        feat_dim:    提示向量维度
        hidden_dim:  MLP 中间层维度（默认 feat_dim * 2）
    """

    def __init__(self, feat_dim: int = 64, hidden_dim: int = None):
        super().__init__()
        hidden_dim = hidden_dim or feat_dim * 2

        self.adapter = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim),
        )
        # gate 初始化 -2 → sigmoid(-2) ≈ 0.12，训练初期近恒等
        self.gate = nn.Parameter(torch.full((1,), -2.0))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, mri_prompts: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mri_prompts: (B, N_lm, C) MRI 视觉提示

        Returns:
            trus_prompts: (B, N_lm, C) 适配后的 TRUS 匹配提示
        """
        adapted = self.adapter(mri_prompts)
        g = torch.sigmoid(self.gate)
        return mri_prompts * (1 - g) + adapted * g


class CrossModalChannelAttention(nn.Module):
    """
    Cross-Modal Channel Attention (CMCA) for feature alignment.

    Inspired by E-CMCA (MDPI Diagnostics 2025): learn which feature channels
    are relevant for cross-modal matching by exchanging channel statistics.

    Lightweight design for small datasets (65 cases):
    - Squeeze-and-Excitation style with cross-modal excitation
    - ~4K additional params per direction (MRI→TRUS, TRUS→MRI)

    Args:
        feat_dim: Feature channel dimension (default 64)
        reduction: Channel reduction ratio for SE bottleneck (default 4)
    """

    def __init__(self, feat_dim: int = 64, reduction: int = 4):
        super().__init__()
        mid = max(feat_dim // reduction, 8)

        # Cross-modal excitation: use other modality's channel stats
        # to reweight this modality's features
        self.excite = nn.Sequential(
            nn.Linear(feat_dim * 2, mid),   # concat both modalities' stats
            nn.ReLU(inplace=True),
            nn.Linear(mid, feat_dim),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Initialize last layer close to identity (all channels pass through)
        nn.init.zeros_(self.excite[-2].weight)
        nn.init.ones_(self.excite[-2].bias)

    def forward(self,
                feat_self: torch.Tensor,
                feat_other: torch.Tensor) -> torch.Tensor:
        """
        Reweight feat_self channels using cross-modal attention from feat_other.

        Args:
            feat_self:  (B, C, H, W, D) features to be reweighted
            feat_other: (B, C, H, W, D) cross-modal features for context

        Returns:
            feat_enhanced: (B, C, H, W, D) channel-reweighted features
        """
        B, C = feat_self.shape[:2]

        # Global average pooling → channel statistics
        stats_self = feat_self.view(B, C, -1).mean(dim=-1)     # (B, C)
        stats_other = feat_other.view(B, C, -1).mean(dim=-1)   # (B, C)

        # Cross-modal excitation
        combined = torch.cat([stats_self, stats_other], dim=-1)  # (B, 2C)
        channel_weights = self.excite(combined)                  # (B, C)

        # Reweight
        return feat_self * channel_weights.view(B, C, 1, 1, 1)


class ModalityProjection(nn.Module):
    """
    Per-modality feature projection to a shared embedding space.

    Uses separate 1x1 convolutions for MRI and TRUS to project
    modality-specific backbone features into a common space where
    cross-correlation is more meaningful.

    ~8K params total (2 × Conv3d(64, 64, 1)).

    Args:
        feat_dim: Feature channel dimension
    """

    def __init__(self, feat_dim: int = 64):
        super().__init__()
        self.proj_mri = nn.Sequential(
            nn.Conv3d(feat_dim, feat_dim, 1, bias=False),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.proj_trus = nn.Sequential(
            nn.Conv3d(feat_dim, feat_dim, 1, bias=False),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='leaky_relu')

    def forward(self, feat_mri: torch.Tensor, feat_trus: torch.Tensor):
        """
        Args:
            feat_mri:  (B, C, H, W, D)
            feat_trus: (B, C, H, W, D)

        Returns:
            proj_mri:  (B, C, H, W, D) projected MRI features
            proj_trus: (B, C, H, W, D) projected TRUS features
        """
        return self.proj_mri(feat_mri), self.proj_trus(feat_trus)


class RigidAligner(nn.Module):
    """
    基于前列腺 Mask 的重心对齐：消除 Atlas 与新病人之间的平移偏差。

    操作：
        1. 计算 Atlas mask 的前景重心 C_atlas
        2. 计算 Patient mask 的前景重心 C_patient
        3. 平移量 Δ = C_patient - C_atlas
        4. 将 Atlas landmark 坐标偏移 Δ → 对齐后坐标

    注意：
        这是简单的平移对齐，不处理旋转/缩放。
        对于 MRI-TRUS 跨模态场景，Mask 重心可能略有偏差，但通常足够。
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def compute_centroid(mask: torch.Tensor) -> torch.Tensor:
        """
        计算二值 Mask 的重心坐标（voxel）。

        Args:
            mask: (B, 1, H, W, D) 或 (B, H, W, D)，二值 0/1

        Returns:
            centroid: (B, 3) [h, w, d]
        """
        if mask.dim() == 5:
            mask = mask.squeeze(1)  # (B, H, W, D)

        B, H, W, D = mask.shape
        device = mask.device

        h_grid = torch.arange(H, dtype=torch.float32, device=device)
        w_grid = torch.arange(W, dtype=torch.float32, device=device)
        d_grid = torch.arange(D, dtype=torch.float32, device=device)

        h_map = h_grid.view(H, 1, 1).expand(H, W, D)
        w_map = w_grid.view(1, W, 1).expand(H, W, D)
        d_map = d_grid.view(1, 1, D).expand(H, W, D)

        # sum over spatial dims
        total = mask.sum(dim=(1, 2, 3)).clamp(min=1.0)  # (B,)
        h_c = (mask * h_map).sum(dim=(1, 2, 3)) / total  # (B,)
        w_c = (mask * w_map).sum(dim=(1, 2, 3)) / total
        d_c = (mask * d_map).sum(dim=(1, 2, 3)) / total

        return torch.stack([h_c, w_c, d_c], dim=-1)  # (B, 3)

    def forward(self,
                atlas_landmarks: torch.Tensor,
                atlas_mask:      torch.Tensor,
                patient_mask:    torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            atlas_landmarks: (B, N_lm, 3) Atlas landmark voxel 坐标
            atlas_mask:      (B, 1, H, W, D) Atlas 前列腺 Mask
            patient_mask:    (B, 1, H, W, D) 新病人前列腺 Mask（可以是粗分割）

        Returns:
            aligned_landmarks: (B, N_lm, 3) 对齐后的 landmark 坐标
            delta: (B, 3) 平移量（h, w, d），便于调试
        """
        c_atlas   = self.compute_centroid(atlas_mask)    # (B, 3)
        c_patient = self.compute_centroid(patient_mask)  # (B, 3)

        delta = c_patient - c_atlas  # (B, 3)

        # 广播偏移到所有 landmark
        aligned = atlas_landmarks + delta.unsqueeze(1)  # (B, N_lm, 3)

        # 裁剪到合法范围
        max_coords = torch.tensor(
            [IMAGE_SIZE[0] - 1, IMAGE_SIZE[1] - 1, IMAGE_SIZE[2] - 1],
            dtype=torch.float32, device=aligned.device
        )
        aligned = aligned.clamp(
            min=torch.zeros(3, device=aligned.device),
            max=max_coords
        )

        return aligned, delta


# ──────────────────────────────────────────────────────────────────
# 4. Heatmap-Based Uncertainty Estimation
# ──────────────────────────────────────────────────────────────────

def compute_heatmap_uncertainty(heatmaps: torch.Tensor,
                                 method: str = 'variance',
                                 feat_scale: int = FEAT_SCALE,
                                 ) -> torch.Tensor:
    """
    Extract per-landmark uncertainty from M2 heatmap outputs.

    No retraining needed — uses the existing softmax probability heatmaps.

    Args:
        heatmaps: (B, N_lm, H, W, D) softmax-normalized probability heatmaps
                  (in feature space, e.g. 32x32x16)
        method:  'variance' | 'entropy' | 'peak_sharpness'
        feat_scale: spatial downsampling factor (for converting variance to voxel²)

    Returns:
        uncertainty: (B, N_lm) per-landmark uncertainty scores
            - 'variance': spatial variance in voxel² units (higher = more uncertain)
            - 'entropy': information entropy (higher = more uncertain)
            - 'peak_sharpness': inverse peak value (higher = more uncertain)
    """
    B, N_lm, H, W, D = heatmaps.shape
    device = heatmaps.device

    if method == 'peak_sharpness':
        # Peak value: confident predictions have sharp, high peaks
        # uncertainty = 1 / peak_value
        peak_vals = heatmaps.view(B, N_lm, -1).max(dim=-1).values  # (B, N_lm)
        return 1.0 / (peak_vals + 1e-8)

    elif method == 'entropy':
        # Shannon entropy: -sum(p * log(p))
        # Uniform distribution → high entropy → high uncertainty
        p = heatmaps.view(B, N_lm, -1).clamp(min=1e-10)
        entropy = -(p * p.log()).sum(dim=-1)  # (B, N_lm)
        return entropy

    elif method == 'variance':
        # Spatial variance: sum(p * (x - mu)^2) across all dims
        # Higher spread → more uncertain about landmark location
        h_grid = torch.arange(H, dtype=torch.float32, device=device)
        w_grid = torch.arange(W, dtype=torch.float32, device=device)
        d_grid = torch.arange(D, dtype=torch.float32, device=device)

        h_map = h_grid.view(1, 1, H, 1, 1).expand(B, N_lm, H, W, D)
        w_map = w_grid.view(1, 1, 1, W, 1).expand(B, N_lm, H, W, D)
        d_map = d_grid.view(1, 1, 1, 1, D).expand(B, N_lm, H, W, D)

        # Expected coordinates (mean)
        mu_h = (heatmaps * h_map).sum(dim=(2, 3, 4))  # (B, N_lm)
        mu_w = (heatmaps * w_map).sum(dim=(2, 3, 4))
        mu_d = (heatmaps * d_map).sum(dim=(2, 3, 4))

        # Variance = E[(x-mu)^2] for each dim, then sum
        var_h = (heatmaps * (h_map - mu_h.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)) ** 2).sum(dim=(2, 3, 4))
        var_w = (heatmaps * (w_map - mu_w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)) ** 2).sum(dim=(2, 3, 4))
        var_d = (heatmaps * (d_map - mu_d.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)) ** 2).sum(dim=(2, 3, 4))

        # Total spatial variance in feature-space voxels², scale to image voxels²
        total_var = (var_h + var_w + var_d) * (feat_scale ** 2)
        return total_var

    else:
        raise ValueError(f"Unknown uncertainty method: {method}")


def uncertainty_to_weights(uncertainty: torch.Tensor,
                            normalize: bool = True,
                            eps: float = 1e-6) -> torch.Tensor:
    """
    Convert per-landmark uncertainty to IO weights.

    weight_i = 1 / (sigma_i^2 + eps), then normalize so mean weight = 1.

    Args:
        uncertainty: (B, N_lm) per-landmark uncertainty scores
        normalize: if True, normalize so weights sum to N_lm (mean=1)
        eps: small constant for numerical stability

    Returns:
        weights: (B, N_lm) per-landmark weights for IO loss
    """
    weights = 1.0 / (uncertainty + eps)
    if normalize:
        n_lm = weights.shape[-1]
        weights = weights * n_lm / weights.sum(dim=-1, keepdim=True).clamp(min=eps)
    return weights


# ──────────────────────────────────────────────────────────────────
# 5. Cross-Landmark Refinement (Pang et al. MIDL 2024 inspired)
# ──────────────────────────────────────────────────────────────────

class CrossLandmarkRefinement(nn.Module):
    """
    Cross-landmark attention: lets landmarks share spatial context so
    confident predictions (apex/base) can guide uncertain ones (urethra).

    Operates on coarse coordinates from the xcorr/CorrVol stage.
    Applied independently to MRI and TRUS streams (shared weights).

    Pipeline position:
        xcorr → coarse_coords → **CrossLandmarkRefinement** → ICL

    Args:
        feat_dim:    Backbone feature dimension (64)
        n_landmarks: Number of landmarks (4)
        n_heads:     Attention heads (4)
        n_layers:    Transformer encoder layers (2)
        max_offset:  Maximum coordinate offset in feature space (4.0)
    """

    def __init__(self,
                 feat_dim: int = 64,
                 n_landmarks: int = 4,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 max_offset: float = 4.0):
        super().__init__()
        self.n_landmarks = n_landmarks
        self.max_offset = max_offset

        self.landmark_embed = nn.Embedding(n_landmarks, feat_dim)
        self.coord_proj = nn.Linear(3, feat_dim)
        self.fusion = nn.Linear(feat_dim * 3, feat_dim)

        self.attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=feat_dim, nhead=n_heads,
                dim_feedforward=feat_dim * 2, dropout=0.1,
                activation='gelu', batch_first=True,
            )
            for _ in range(n_layers)
        ])

        self.offset_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Linear(feat_dim // 2, 3),
        )
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

    @staticmethod
    def _sample_at_coords(feat_map: torch.Tensor,
                          coords_feat: torch.Tensor) -> torch.Tensor:
        """Sample features at landmark locations via grid_sample.

        Args:
            feat_map:     (B, C, H, W, D)
            coords_feat:  (B, N, 3) in feature-space [h', w', d']

        Returns:
            (B, N, C)
        """
        B, C, H, W, D = feat_map.shape
        N = coords_feat.shape[1]

        grid = coords_feat.clone()
        grid[..., 0] = 2.0 * grid[..., 0] / (H - 1) - 1.0
        grid[..., 1] = 2.0 * grid[..., 1] / (W - 1) - 1.0
        grid[..., 2] = 2.0 * grid[..., 2] / (D - 1) - 1.0

        grid_xyz = torch.stack([grid[..., 1], grid[..., 0], grid[..., 2]],
                               dim=-1)
        grid_5d = grid_xyz.view(B, 1, 1, N, 3)

        sampled = F.grid_sample(feat_map, grid_5d, mode='bilinear',
                                padding_mode='border', align_corners=True)
        return sampled.view(B, C, N).permute(0, 2, 1)

    def forward(self,
                feat_map: torch.Tensor,
                coarse_coords_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_map:           (B, C, H, W, D) backbone feature map
            coarse_coords_feat: (B, N_lm, 3) coarse coords in feature space

        Returns:
            refined_coords_feat: (B, N_lm, 3) refined coords in feature space
        """
        B, N_lm, _ = coarse_coords_feat.shape
        device = coarse_coords_feat.device

        lm_feats = self._sample_at_coords(feat_map, coarse_coords_feat)
        coord_enc = self.coord_proj(coarse_coords_feat)

        lm_ids = torch.arange(N_lm, device=device).unsqueeze(0).expand(B, -1)
        type_embed = self.landmark_embed(lm_ids)

        x = self.fusion(torch.cat([lm_feats, coord_enc, type_embed], dim=-1))

        for layer in self.attn_layers:
            x = layer(x)

        offsets = torch.tanh(self.offset_head(x)) * self.max_offset
        return coarse_coords_feat + offsets


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, C, H, W, D = 2, 64, 32, 32, 16
    N_lm = 4

    # 模拟 backbone 输出
    atlas_feat  = torch.randn(B, C, H, W, D).to(device)
    query_feat  = torch.randn(B, C, H, W, D).to(device)
    atlas_lms   = torch.rand(B, N_lm, 3).to(device) * torch.tensor([127, 127, 63]).float().to(device)

    # 1. Visual Prompt Extractor
    vpe = VisualPromptExtractor(feat_dim=C, prompt_dim=C).to(device)
    prompts = vpe(atlas_feat, atlas_lms)
    print(f'Prompts shape: {prompts.shape}')  # (2, 4, 64)

    # 2. Cross Correlation
    xcorr = CrossCorrelation3D(feat_dim=C).to(device)
    heatmaps, coarse_coords = xcorr(query_feat, prompts)
    print(f'Heatmaps: {heatmaps.shape}')       # (2, 4, 32, 32, 16)
    print(f'Coarse coords: {coarse_coords.shape}')  # (2, 4, 3)

    # 3. Rigid Aligner
    atlas_mask   = torch.zeros(B, 1, 128, 128, 64).to(device)
    patient_mask = torch.zeros(B, 1, 128, 128, 64).to(device)
    atlas_mask[:, :, 50:80, 50:80, 25:45]   = 1.0
    patient_mask[:, :, 55:85, 45:75, 20:40] = 1.0

    aligner = RigidAligner().to(device)
    aligned_lms, delta = aligner(atlas_lms, atlas_mask, patient_mask)
    print(f'Delta (平移量): {delta[0].cpu().numpy()}')
    print(f'Aligned lms shape: {aligned_lms.shape}')  # (2, 4, 3)
