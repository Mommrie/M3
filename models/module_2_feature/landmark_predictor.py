"""
landmark_predictor.py
=====================
Module 2 完整模型 —— 整合 Backbone + Visual Prompting + ICL 细化。

输入：
    new_mri:               (B, 1, 128, 128, 64)  新病人 MRI
    new_trus:              (B, 1, 128, 128, 64)  新病人 TRUS
    atlas_mri:             (B, 1, 128, 128, 64)  RAG 检索到的 Atlas MRI
    atlas_lm_mri:          (B, N_lm, 3)          Atlas MR landmark 体素坐标
    atlas_mask:            (B, 1, 128, 128, 64)  Atlas 前列腺 Mask（用于重心对齐）
    patient_mask:          (B, 1, 128, 128, 64)  新病人前列腺 Mask（粗分割即可）
    valid_mask:            (B, N_lm)              Bool，某 landmark 是否有效

输出（字典）：
    'lm_mri':              (B, N_lm, 3)  精细化 MRI landmark 体素坐标
    'lm_trus':             (B, N_lm, 3)  精细化 TRUS landmark 体素坐标
    'heatmaps_mri':        (B, N_lm, 32, 32, 16)  MRI Heatmap（用于中间监督）
    'heatmaps_trus':       (B, N_lm, 32, 32, 16)  TRUS Heatmap
    'coarse_mri':          (B, N_lm, 3)  粗略 MRI 坐标（体素，用于调试）
    'coarse_trus':         (B, N_lm, 3)  粗略 TRUS 坐标（体素）
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

# 支持作为脚本直接运行（相对导入兼容处理）
if __package__ is None or __package__ == '':
    _pkg_root = str(Path(__file__).resolve().parent.parent.parent)
    if _pkg_root not in sys.path:
        sys.path.insert(0, _pkg_root)
    from models.module_2_feature.backbone         import ConvBackbone3D, build_backbone
    from models.module_2_feature.visual_prompting import (VisualPromptExtractor,
                                                           CrossCorrelation3D,
                                                           CorrelationVolumeMatcher,
                                                           CrossModalPromptAdapter,
                                                           CrossModalChannelAttention,
                                                           CrossLandmarkRefinement,
                                                           ModalityProjection,
                                                           RigidAligner,
                                                           feat_to_voxel_coords,
                                                           FEAT_SCALE)
    from models.module_2_feature.icl_i2preg       import ICLRefinement
    from models.module_3_reg.losses               import MIND_SSC
else:
    from .backbone          import ConvBackbone3D, build_backbone
    from .visual_prompting  import (VisualPromptExtractor, CrossCorrelation3D,
                                    CorrelationVolumeMatcher,
                                    CrossModalPromptAdapter,
                                    CrossModalChannelAttention,
                                    CrossLandmarkRefinement,
                                    ModalityProjection,
                                    RigidAligner,
                                    feat_to_voxel_coords, FEAT_SCALE)
    from .icl_i2preg        import ICLRefinement
    from ..module_3_reg.losses import MIND_SSC


# ──────────────────────────────────────────────────────────────────
# Mask Decoder Head (multi-task auxiliary)
# ──────────────────────────────────────────────────────────────────

class MaskDecoder(nn.Module):
    """
    Lightweight mask decoder: backbone features → prostate mask prediction.
    Provides spatial supervision to help backbone learn organ-aware features.

    Input:  (B, feat_dim, 32, 32, 16) backbone features
    Output: (B, 1, 128, 128, 64) binary mask logits
    """

    def __init__(self, feat_dim: int = 64):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv3d(feat_dim, 32, 3, padding=1),
            nn.InstanceNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            nn.Conv3d(32, 16, 3, padding=1),
            nn.InstanceNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            nn.Conv3d(16, 1, 1),  # logits (no sigmoid, use BCEWithLogitsLoss)
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.decoder(feat)  # (B, 1, 128, 128, 64) logits


# ──────────────────────────────────────────────────────────────────
# 主模型
# ──────────────────────────────────────────────────────────────────

class LandmarkPredictor(nn.Module):
    """
    Module 2 完整推理模型。

    设计原则：
        - 三路共享 Backbone（MRI/TRUS/Atlas 使用同一组权重）
        - 可选的刚性对齐（需要 patient/atlas mask 输入）
        - 中间监督：CrossCorrelation Heatmap 与 GT Heatmap 之间计算 Focal Loss

    Args:
        n_landmarks:       Landmark 数量（默认 4: apex/base/lesion/urethra）
        backbone_name:     'conv3d' | 'conv3d_large'
        feat_dim:          特征维度（64 或 128）
        icl_n_layers:      ICL Cross-Attention 层数（默认 2）
        icl_n_heads:       ICL 注意力头数（默认 4）
        use_rigid_align:   是否使用刚性对齐（需要 mask 输入，默认 True）
        heatmap_temp:      CrossCorrelation Softmax 温度
        use_prompt_adapter: 是否使用跨模态提示适配器（TRUS 分支，默认 False）
        trus_init:         TRUS ICL 初始化策略 ('xcorr'=独立互相关,
                           'mri'=使用 MRI 粗略坐标, 默认 'xcorr')
        use_mind:          是否使用 MIND-SSC 预处理（模态无关结构描述子，默认 False）
        mind_delta:        MIND-SSC 邻域偏移（默认 1）
        mind_sigma:        MIND-SSC 高斯核标准差（默认 0.8）
        use_mind_xcorr:    是否使用 MIND-SSC 双通道互相关（TRUS 分支，默认 False）
        dropout:           Dropout 概率（ICL 注意力层，默认 0.0）
    """

    LANDMARK_NAMES = ['apex', 'base', 'lesion', 'urethra']

    def __init__(self,
                 n_landmarks:       int   = 4,
                 backbone_name:     str   = 'conv3d',
                 feat_dim:          int   = 64,
                 icl_n_layers:      int   = 2,
                 icl_n_heads:       int   = 4,
                 use_rigid_align:   bool  = True,
                 heatmap_temp:      float = 0.1,
                 use_prompt_adapter: bool = False,
                 trus_init:         str   = 'xcorr',
                 use_mind:          bool  = False,
                 mind_delta:        int   = 1,
                 mind_sigma:        float = 0.8,
                 use_mind_xcorr:    bool  = False,
                 dropout:           float = 0.0,
                 atlas_residual:    bool  = False,
                 use_cmca:          bool  = False,
                 use_modality_proj: bool  = False,
                 residual_pred:     bool  = False,
                 use_corr_volume:   bool  = False,
                 use_mask_head:     bool  = False,
                 use_dinov2:        bool  = False,
                 use_dinov2_concat: bool  = False,
                 use_cross_landmark: bool = False):
        super().__init__()
        self.n_landmarks     = n_landmarks
        self.use_rigid_align = use_rigid_align
        self.feat_scale      = FEAT_SCALE
        self.trus_init       = trus_init
        self.use_mind        = use_mind
        self.use_mind_xcorr  = use_mind_xcorr
        self.atlas_residual  = atlas_residual
        self.use_mask_head   = use_mask_head
        self.use_dinov2      = use_dinov2
        self.use_dinov2_concat = use_dinov2_concat
        self.use_cross_landmark = use_cross_landmark

        # MIND-SSC 预处理（模态无关结构描述子）
        if use_mind:
            self.mind_ssc = MIND_SSC(delta=mind_delta, sigma=mind_sigma)
            in_channels = 13  # 1 raw + 12 MIND-SSC
        else:
            self.mind_ssc = None
            in_channels = 1

        # 共享 Backbone（三路共享权重）
        if use_dinov2_concat:
            # DINOv2 concat mode: Conv3d + DINOv2 fused
            self.backbone = build_backbone('dinov2_concat', feat_dim=feat_dim,
                                           in_channels=in_channels)
        elif use_dinov2:
            # DINOv2 mode: use precomputed features + lightweight 3D refiner
            self.backbone = build_backbone('dinov2', feat_dim=feat_dim)
        else:
            self.backbone = build_backbone(backbone_name, feat_dim=feat_dim,
                                           in_channels=in_channels)

        # Visual Prompting
        self.vp_extractor = VisualPromptExtractor(
            feat_dim=feat_dim, prompt_dim=feat_dim
        )
        # Cross-Correlation / Correlation Volume
        self.use_corr_volume = use_corr_volume
        if use_corr_volume:
            self.xcorr_mri  = CorrelationVolumeMatcher(feat_dim, n_heads=4,
                                                       temperature=heatmap_temp)
            self.xcorr_trus = CorrelationVolumeMatcher(feat_dim, n_heads=4,
                                                       temperature=heatmap_temp)
        else:
            self.xcorr_mri  = CrossCorrelation3D(feat_dim, temperature=heatmap_temp)
            self.xcorr_trus = CrossCorrelation3D(feat_dim, temperature=heatmap_temp)

        # 跨模态提示适配器（可选，P2 改进）
        self.prompt_adapter = CrossModalPromptAdapter(feat_dim) if use_prompt_adapter else None

        # Cross-Modal Channel Attention（可选，E-CMCA inspired）
        self.use_cmca = use_cmca
        if use_cmca:
            self.cmca_mri = CrossModalChannelAttention(feat_dim)
            self.cmca_trus = CrossModalChannelAttention(feat_dim)

        # Per-modality feature projection（可选）
        self.use_modality_proj = use_modality_proj
        self.modality_proj = ModalityProjection(feat_dim) if use_modality_proj else None

        # MIND-SSC 双通道互相关（可选，专用于 TRUS 分支）
        # 原理：MIND-SSC 是模态无关描述子(12ch)，可直接在 TRUS 上做互相关
        # 绕过 backbone 特征的模态外观差异问题
        if use_mind_xcorr:
            mind_dim = 12  # MIND-SSC 固定输出 12 通道
            self.mind_ssc_xcorr = MIND_SSC(delta=mind_delta, sigma=mind_sigma)
            self.mind_vp = VisualPromptExtractor(
                feat_dim=mind_dim, prompt_dim=mind_dim, roi_size=3
            )
            self.mind_xcorr = CrossCorrelation3D(mind_dim, temperature=heatmap_temp)
            # 每 landmark 学习融合权重, sigmoid(0.0)=0.5 → 初始 50/50 融合
            self.mind_fusion_w = nn.Parameter(torch.zeros(n_landmarks))

        # 刚性对齐（可选）
        self.rigid_aligner = RigidAligner() if use_rigid_align else None

        # ICL 细化
        self.icl = ICLRefinement(
            feat_dim=feat_dim,
            d_query=feat_dim,
            n_heads=icl_n_heads,
            n_layers=icl_n_layers,
            dropout=dropout,
        )

        # ── Cross-Landmark Refinement (Pang et al. MIDL 2024 inspired) ────
        if use_cross_landmark:
            self.cross_lm = CrossLandmarkRefinement(
                feat_dim=feat_dim,
                n_landmarks=n_landmarks,
                n_heads=4,
                n_layers=2,
                max_offset=4.0,
            )

        # Atlas residual connection for MRI landmarks
        # Learned gate: sigmoid(init) controls blend between atlas prior and model output
        # init=1.0 → sigmoid(1.0)=0.73 → 73% atlas, 27% model (strong atlas bias)
        if atlas_residual:
            self.atlas_gate = nn.Parameter(torch.ones(n_landmarks) * 1.0)

        # ── Residual prediction mode (M2-8) ────────────────────────────
        # Instead of predicting absolute coordinates, predict offsets from
        # atlas landmarks. The model output = atlas_lm + predicted_offset.
        # This lowers learning difficulty since offsets are small (~±10-20 vox).
        self.residual_pred = residual_pred
        if residual_pred:
            # Offset refinement MLP: takes concatenated features from
            # new image and atlas at landmark positions → predicts offset
            self.offset_mlp = nn.Sequential(
                nn.Linear(feat_dim * 3, feat_dim * 2),  # atlas_feat + new_mri_feat + diff
                nn.GELU(),
                nn.Linear(feat_dim * 2, feat_dim),
                nn.GELU(),
                nn.Linear(feat_dim, 3),  # predict (dh, dw, dd) offset in feat space
            )
            # Initialize last layer near zero → initial prediction = atlas
            nn.init.zeros_(self.offset_mlp[-1].weight)
            nn.init.zeros_(self.offset_mlp[-1].bias)

        # ── Multi-task mask head (M2-11) ─────────────────────────────
        if use_mask_head:
            self.mask_decoder = MaskDecoder(feat_dim=feat_dim)

    def forward(self,
                new_mri:      torch.Tensor,
                new_trus:     torch.Tensor,
                atlas_mri:    torch.Tensor,
                atlas_lm_mri: torch.Tensor,
                atlas_mask:   Optional[torch.Tensor] = None,
                patient_mask: Optional[torch.Tensor] = None,
                dino_mri:     Optional[torch.Tensor] = None,
                dino_trus:    Optional[torch.Tensor] = None,
                dino_atlas_mri: Optional[torch.Tensor] = None,
                ) -> Dict[str, torch.Tensor]:
        """
        Args:
            new_mri:      (B, 1, 128, 128, 64)
            new_trus:     (B, 1, 128, 128, 64)
            atlas_mri:    (B, 1, 128, 128, 64)
            atlas_lm_mri: (B, N_lm, 3) Atlas MR landmark 体素坐标
            atlas_mask:   (B, 1, 128, 128, 64) Atlas 前列腺 Mask（可选）
            patient_mask: (B, 1, 128, 128, 64) 新病人 Mask（可选）
            dino_mri:     (B, 64, 32, 32, 64) precomputed DINOv2 features（可选）
            dino_trus:    (B, 64, 32, 32, 64) precomputed DINOv2 features（可选）
            dino_atlas_mri: (B, 64, 32, 32, 64) precomputed DINOv2 features（可选）

        Returns:
            dict with keys: lm_mri, lm_trus, heatmaps_mri, heatmaps_trus,
                            coarse_mri, coarse_trus
        """
        # ── 1. 刚性对齐（可选）────────────────────────────────────
        if (self.use_rigid_align and
                self.rigid_aligner is not None and
                atlas_mask is not None and
                patient_mask is not None):
            atlas_lm_mri, _ = self.rigid_aligner(
                atlas_lm_mri, atlas_mask, patient_mask
            )

        # ── 1b. MIND-SSC 预处理（可选）──────────────────────────────
        # 保存原始 1ch 输入（MIND-SSC xcorr 需要用原始图像计算描述子）
        if self.use_mind_xcorr:
            new_mri_raw  = new_mri
            new_trus_raw = new_trus

        if self.use_mind and self.mind_ssc is not None:
            with torch.no_grad():
                mind_mri   = self.mind_ssc.compute_descriptor(new_mri)
                mind_trus  = self.mind_ssc.compute_descriptor(new_trus)
                mind_atlas = self.mind_ssc.compute_descriptor(atlas_mri)
            # 拼接：[raw_image, MIND-SSC] → (B, 13, H, W, D)
            new_mri   = torch.cat([new_mri,   mind_mri],   dim=1)
            new_trus  = torch.cat([new_trus,  mind_trus],  dim=1)
            atlas_mri = torch.cat([atlas_mri, mind_atlas], dim=1)

        # ── 2. 特征提取（共享 Backbone）────────────────────────────
        if self.use_dinov2_concat and dino_mri is not None:
            # DINOv2 concat mode: Conv3d features + DINOv2 features fused
            feat_mri    = self.backbone(new_mri, dino_mri)           # (B, C, 32, 32, 16)
            feat_trus   = self.backbone(new_trus, dino_trus)         # (B, C, 32, 32, 16)
            feat_atlas  = self.backbone(atlas_mri, dino_atlas_mri)   # (B, C, 32, 32, 16)
        elif self.use_dinov2 and dino_mri is not None:
            # DINOv2 mode: precomputed features → lightweight 3D refiner
            feat_mri    = self.backbone(dino_mri)       # (B, C, 32, 32, 16)
            feat_trus   = self.backbone(dino_trus)      # (B, C, 32, 32, 16)
            feat_atlas  = self.backbone(dino_atlas_mri) # (B, C, 32, 32, 16)
        else:
            feat_mri    = self.backbone(new_mri)    # (B, C, 32, 32, 16)
            feat_trus   = self.backbone(new_trus)   # (B, C, 32, 32, 16)
            feat_atlas  = self.backbone(atlas_mri)  # (B, C, 32, 32, 16)

        # ── 2b. Cross-Modal Channel Attention（可选）─────────────────
        if self.use_cmca:
            feat_mri  = self.cmca_mri(feat_mri, feat_trus)
            feat_trus = self.cmca_trus(feat_trus, feat_mri)

        # ── 2c. Per-modality projection（可选）──────────────────────
        if self.use_modality_proj and self.modality_proj is not None:
            feat_mri_proj, feat_trus_proj = self.modality_proj(feat_mri, feat_trus)
        else:
            feat_mri_proj, feat_trus_proj = feat_mri, feat_trus

        # ── 3. 提取视觉提示向量────────────────────────────────────
        prompts = self.vp_extractor(feat_atlas, atlas_lm_mri)  # (B, N, C)

        # ── 4. Cross-Correlation → Heatmap + 粗略坐标 ───────────
        # 使用 projected features（如果启用了 modality_proj）
        heatmaps_mri,  coarse_mri_feat  = self.xcorr_mri (feat_mri_proj,  prompts)

        if self.trus_init == 'mri':
            # MRI 坐标转移：使用 MRI 粗略坐标作为 TRUS ICL 初始化
            coarse_trus_feat = coarse_mri_feat.detach().clone()
            # 生成占位 heatmap（用于 loss 兼容，不参与反向传播）
            heatmaps_trus = heatmaps_mri.detach().clone()
        else:
            # 标准 TRUS 互相关（backbone 特征空间）
            trus_prompts = self.prompt_adapter(prompts) if self.prompt_adapter else prompts
            heatmaps_trus, coarse_trus_feat = self.xcorr_trus(feat_trus_proj, trus_prompts)

        # ── 4b. MIND-SSC 双通道互相关（可选，TRUS 分支）─────────────
        # 在 MIND-SSC 模态无关空间直接做互相关，绕过 backbone 模态外观差异
        if self.use_mind_xcorr and self.trus_init != 'mri':
            with torch.no_grad():
                # 取原始 1ch 图像（如果 use_mind=True，此处 inputs 已被拼接，
                # 但 forward 开头的变量已被覆盖，需要保存原始输入）
                # 注意：MIND-SSC xcorr 使用独立的 MIND_SSC 实例，
                # 输入始终是原始 1ch 图像（在 MIND 拼接之前）
                mind_atlas_desc = self.mind_ssc_xcorr.compute_descriptor(
                    new_mri_raw)   # (B, 12, 128, 128, 64)
                mind_trus_desc = self.mind_ssc_xcorr.compute_descriptor(
                    new_trus_raw)  # (B, 12, 128, 128, 64)
            # 下采样到特征图分辨率 (32, 32, 16)
            mind_atlas_feat = F.avg_pool3d(
                mind_atlas_desc, kernel_size=self.feat_scale)  # (B, 12, 32, 32, 16)
            mind_trus_feat = F.avg_pool3d(
                mind_trus_desc, kernel_size=self.feat_scale)   # (B, 12, 32, 32, 16)

            # MIND 空间提取 prompts + 互相关
            mind_prompts = self.mind_vp(mind_atlas_feat, atlas_lm_mri)  # (B, N, 12)
            _, coarse_trus_mind = self.mind_xcorr(mind_trus_feat, mind_prompts)
            # coarse_trus_mind: (B, N, 3) 特征图坐标

            # 融合 backbone 和 MIND-SSC 两路粗略坐标
            w = torch.sigmoid(self.mind_fusion_w)  # (N_lm,)
            w = w.view(1, -1, 1)  # (1, N_lm, 1)
            coarse_trus_feat = (1 - w) * coarse_trus_feat + w * coarse_trus_mind

        # heatmaps: (B, N, H, W, D); coarse_*_feat: (B, N, 3) 特征图坐标

        # ── 4c. Cross-Landmark Refinement（可选）──────────────────────
        if self.use_cross_landmark and hasattr(self, 'cross_lm'):
            coarse_mri_feat = self.cross_lm(feat_mri, coarse_mri_feat)
            if self.trus_init != 'mri':
                coarse_trus_feat = self.cross_lm(feat_trus, coarse_trus_feat)

        # ── 5. ICL 细化────────────────────────────────────────────
        refined_mri_feat, refined_trus_feat = self.icl(
            feat_mri, feat_trus, coarse_mri_feat, coarse_trus_feat
        )
        # refined_*_feat: (B, N, 3) 特征图坐标

        # ── 6. 特征图坐标 → 体素坐标────────────────────────────────
        lm_mri  = feat_to_voxel_coords(refined_mri_feat)   # (B, N, 3)
        lm_trus = feat_to_voxel_coords(refined_trus_feat)  # (B, N, 3)
        coarse_mri_vox  = feat_to_voxel_coords(coarse_mri_feat)
        coarse_trus_vox = feat_to_voxel_coords(coarse_trus_feat)

        # ── 7. Residual prediction from atlas (M2-8, optional) ────────
        if self.residual_pred and hasattr(self, 'offset_mlp'):
            # Sample features at atlas landmark positions (in feat space)
            atlas_lm_feat = atlas_lm_mri / self.feat_scale  # vox → feat coords
            atlas_feats = self._sample_features(feat_atlas, atlas_lm_feat)   # (B, N, C)
            mri_feats   = self._sample_features(feat_mri,   atlas_lm_feat)   # (B, N, C)
            feat_diff   = mri_feats - atlas_feats                            # (B, N, C)

            # MLP predicts atlas → MRI offset in feature space
            combined = torch.cat([atlas_feats, mri_feats, feat_diff], dim=-1)  # (B, N, 3C)
            offset_feat = self.offset_mlp(combined)                            # (B, N, 3)
            offset_vox = feat_to_voxel_coords(offset_feat)

            # Residual MRI prediction: atlas anchor + learned offset
            lm_mri_residual = atlas_lm_mri + offset_vox

            # Preserve the raw MRI→TRUS relative geometry predicted by the
            # original ICL pipeline, but shift the pair together by the
            # residual MRI correction instead of using a hard-coded blend.
            trus_delta = lm_trus - lm_mri
            lm_trus_residual = lm_mri_residual + trus_delta

            return {
                'lm_mri':        lm_mri_residual,
                'lm_trus':       lm_trus_residual,
                'lm_mri_raw':    lm_mri,
                'lm_trus_raw':   lm_trus,
                'heatmaps_mri':  heatmaps_mri,
                'heatmaps_trus': heatmaps_trus,
                'coarse_mri':    coarse_mri_vox,
                'coarse_trus':   coarse_trus_vox,
                'offset_mri':    offset_vox,
                'residual_pred': True,
            }

        # ── 7b. Atlas residual for MRI（旧方案，可选）──────────────────
        # Blend model prediction with atlas landmarks to avoid degrading
        # the strong atlas prior (copy-atlas MRI TRE ≈ 5mm).
        #
        # Gradient-stopped design:
        #   - lm_mri_raw: raw backbone output → full gradient to backbone
        #   - lm_mri: gated blend with DETACHED backbone → gradient only to gate
        #   This preserves backbone gradient flow for TRUS learning.
        result = {
            'lm_trus':       lm_trus,          # (B, N_lm, 3)
            'heatmaps_mri':  heatmaps_mri,     # (B, N_lm, 32, 32, 16)
            'heatmaps_trus': heatmaps_trus,    # (B, N_lm, 32, 32, 16)
            'coarse_mri':    coarse_mri_vox,   # (B, N_lm, 3)
            'coarse_trus':   coarse_trus_vox,  # (B, N_lm, 3)
        }

        # ── Multi-task mask prediction (M2-11) ──────────────────────
        if self.use_mask_head and hasattr(self, 'mask_decoder'):
            result['mask_mri_logits'] = self.mask_decoder(feat_mri)    # (B, 1, 128, 128, 64)
            result['mask_trus_logits'] = self.mask_decoder(feat_trus)  # (B, 1, 128, 128, 64)

        if self.atlas_residual and hasattr(self, 'atlas_gate'):
            gate = torch.sigmoid(self.atlas_gate)  # (N_lm,)
            gate = gate.view(1, -1, 1)  # (1, N_lm, 1)
            # Detach raw output: gate gradient doesn't flow to backbone
            lm_mri_gated = gate * atlas_lm_mri + (1 - gate) * lm_mri.detach()
            result['lm_mri'] = lm_mri_gated     # gated (eval output)
            result['lm_mri_raw'] = lm_mri        # raw (backbone gradient)
        else:
            result['lm_mri'] = lm_mri            # (B, N_lm, 3)

        return result

    def get_n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _sample_features(feat_map: torch.Tensor,
                         coords: torch.Tensor) -> torch.Tensor:
        """
        Sample features from a 3D feature map at given coordinates using
        trilinear interpolation.

        Args:
            feat_map: (B, C, H, W, D) feature map
            coords:   (B, N, 3) coordinates in feature space [h, w, d]

        Returns:
            features: (B, N, C) sampled features
        """
        B, C, H, W, D = feat_map.shape
        N = coords.shape[1]

        # Normalize coords to [-1, 1] for grid_sample
        # coords are in [0, H-1] × [0, W-1] × [0, D-1]
        grid = coords.clone()
        grid[..., 0] = 2.0 * grid[..., 0] / (H - 1) - 1.0  # h → [-1, 1]
        grid[..., 1] = 2.0 * grid[..., 1] / (W - 1) - 1.0  # w → [-1, 1]
        grid[..., 2] = 2.0 * grid[..., 2] / (D - 1) - 1.0  # d → [-1, 1]

        # grid_sample expects (B, D_out, H_out, W_out, 3) with (x, y, z) order
        # Our coords are (h, w, d) = (y, x, z) in grid_sample convention
        # grid_sample uses (x=w, y=h, z=d) ordering
        grid_xyz = torch.stack([grid[..., 1],   # x = w
                                grid[..., 0],   # y = h
                                grid[..., 2]],  # z = d
                               dim=-1)  # (B, N, 3)

        # Reshape to 5D: (B, 1, 1, N, 3)
        grid_5d = grid_xyz.view(B, 1, 1, N, 3)

        # Sample: output is (B, C, 1, 1, N)
        sampled = F.grid_sample(feat_map, grid_5d, mode='bilinear',
                                padding_mode='border', align_corners=True)

        # Reshape to (B, N, C)
        return sampled.view(B, C, N).permute(0, 2, 1)


# ──────────────────────────────────────────────────────────────────
# 工厂函数
# ──────────────────────────────────────────────────────────────────

def build_landmark_predictor(config: dict = None) -> LandmarkPredictor:
    """
    从配置字典构建 LandmarkPredictor。

    默认配置（适合 μ-RegPro 65-case 小样本训练）：
        backbone:    conv3d  (feat_dim=64, ~450K params)
        icl_layers:  2
        icl_heads:   4
        rigid_align: True
    """
    config = config or {}
    return LandmarkPredictor(
        n_landmarks       = config.get('n_landmarks',       4),
        backbone_name     = config.get('backbone',          'conv3d'),
        feat_dim          = config.get('feat_dim',          64),
        icl_n_layers      = config.get('icl_n_layers',      2),
        icl_n_heads       = config.get('icl_n_heads',       4),
        use_rigid_align   = config.get('use_rigid_align',   True),
        heatmap_temp      = config.get('heatmap_temp',      0.1),
        use_prompt_adapter = config.get('use_prompt_adapter', False),
        trus_init         = config.get('trus_init',         'xcorr'),
        use_mind          = config.get('use_mind',          False),
        mind_delta        = config.get('mind_delta',        1),
        mind_sigma        = config.get('mind_sigma',        0.8),
        use_mind_xcorr    = config.get('use_mind_xcorr',    False),
        dropout           = config.get('dropout',           0.0),
        atlas_residual    = config.get('atlas_residual',    False),
        use_cmca          = config.get('use_cmca',          False),
        use_modality_proj = config.get('use_modality_proj', False),
        residual_pred     = config.get('residual_pred',     False),
        use_corr_volume   = config.get('use_corr_volume',   False),
        use_mask_head     = config.get('use_mask_head',     False),
        use_dinov2        = config.get('use_dinov2',        False),
        use_dinov2_concat = config.get('use_dinov2_concat', False),
        use_cross_landmark = config.get('use_cross_landmark', False),
    )


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, N_lm = 2, 4

    model = build_landmark_predictor().to(device)
    print(f'Module 2 总参数量: {model.get_n_params() / 1e6:.2f}M')

    # 构造测试输入
    new_mri      = torch.randn(B, 1, 128, 128, 64).to(device)
    new_trus     = torch.randn(B, 1, 128, 128, 64).to(device)
    atlas_mri    = torch.randn(B, 1, 128, 128, 64).to(device)
    atlas_lm_mri = torch.rand(B, N_lm, 3).to(device) * \
                   torch.tensor([127., 127., 63.]).to(device)
    atlas_mask   = torch.zeros(B, 1, 128, 128, 64).to(device)
    patient_mask = torch.zeros(B, 1, 128, 128, 64).to(device)
    atlas_mask[:, :, 50:80, 50:80, 25:45]   = 1.0
    patient_mask[:, :, 45:75, 55:85, 20:42] = 1.0

    out = model(new_mri, new_trus, atlas_mri, atlas_lm_mri,
                atlas_mask, patient_mask)

    for k, v in out.items():
        print(f'  {k}: {v.shape}')

    # 梯度测试
    loss = out['lm_mri'].sum() + out['lm_trus'].sum()
    loss.backward()
    print('反向传播正常')

    # MIND-SSC 模式测试
    print('\n=== MIND-SSC 模式 ===')
    model_mind = build_landmark_predictor({'use_mind': True}).to(device)
    print(f'Module 2 (MIND-SSC) 参数量: {model_mind.get_n_params() / 1e6:.2f}M')

    out_mind = model_mind(new_mri, new_trus, atlas_mri, atlas_lm_mri,
                          atlas_mask, patient_mask)
    for k, v in out_mind.items():
        print(f'  {k}: {v.shape}')

    loss_mind = out_mind['lm_mri'].sum() + out_mind['lm_trus'].sum()
    loss_mind.backward()
    print('MIND-SSC 模式反向传播正常')

    # MIND-SSC 双通道互相关模式测试
    print('\n=== MIND-SSC XCorr 双通道模式 ===')
    model_xcorr = build_landmark_predictor({'use_mind_xcorr': True}).to(device)
    print(f'Module 2 (MIND-XCorr) 参数量: {model_xcorr.get_n_params() / 1e6:.2f}M')

    new_mri2      = torch.randn(B, 1, 128, 128, 64).to(device)
    new_trus2     = torch.randn(B, 1, 128, 128, 64).to(device)
    atlas_mri2    = torch.randn(B, 1, 128, 128, 64).to(device)
    atlas_lm_mri2 = torch.rand(B, N_lm, 3).to(device) * \
                    torch.tensor([127., 127., 63.]).to(device)
    atlas_mask2   = torch.zeros(B, 1, 128, 128, 64).to(device)
    patient_mask2 = torch.zeros(B, 1, 128, 128, 64).to(device)
    atlas_mask2[:, :, 50:80, 50:80, 25:45]   = 1.0
    patient_mask2[:, :, 45:75, 55:85, 20:42] = 1.0

    out_xcorr = model_xcorr(new_mri2, new_trus2, atlas_mri2, atlas_lm_mri2,
                             atlas_mask2, patient_mask2)
    for k, v in out_xcorr.items():
        print(f'  {k}: {v.shape}')

    loss_xcorr = out_xcorr['lm_mri'].sum() + out_xcorr['lm_trus'].sum()
    loss_xcorr.backward()
    print('MIND-SSC XCorr 模式反向传播正常')

    # MIND + MIND-XCorr 组合模式测试
    print('\n=== MIND + MIND-XCorr 组合模式 ===')
    model_combo = build_landmark_predictor({
        'use_mind': True, 'use_mind_xcorr': True
    }).to(device)
    print(f'Module 2 (MIND+XCorr) 参数量: {model_combo.get_n_params() / 1e6:.2f}M')

    out_combo = model_combo(new_mri2, new_trus2, atlas_mri2, atlas_lm_mri2,
                            atlas_mask2, patient_mask2)
    for k, v in out_combo.items():
        print(f'  {k}: {v.shape}')

    loss_combo = out_combo['lm_mri'].sum() + out_combo['lm_trus'].sum()
    loss_combo.backward()
    print('MIND+XCorr 组合模式反向传播正常')
