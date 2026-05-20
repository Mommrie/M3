"""
models/module_2_feature
=======================
Module 2：图谱引导视觉提示 + ICL-I2PReg Landmark 预测器

主要组件：
    backbone.py          - 3D CNN 特征提取器（轻量级，支持后续替换为 SAM-Med3D）
    visual_prompting.py  - VisualPromptExtractor + CrossCorrelation3D + RigidAligner
    icl_i2preg.py        - ICLRefinement（Cross-Attention Query 细化）
    landmark_predictor.py - 完整模型（LandmarkPredictor）
    losses.py            - LandmarkL2Loss + HeatmapFocalLoss + Module2Loss
    dataset.py           - URegProModule2Dataset（μ-RegPro 65+8 cases）

快速使用：
    from models.module_2_feature import LandmarkPredictor, build_landmark_predictor
    model = build_landmark_predictor()
    out   = model(new_mri, new_trus, atlas_mri, atlas_lm_mri)
"""

from .backbone           import ConvBackbone3D, build_backbone
from .visual_prompting   import (VisualPromptExtractor, CrossCorrelation3D,
                                  CrossModalPromptAdapter, RigidAligner,
                                  soft_argmax_3d,
                                  voxel_to_feat_coords, feat_to_voxel_coords)
from .icl_i2preg         import (ICLRefinement, PositionEncoding3D,
                                  QueryInitializer, CrossAttentionLayer,
                                  CoordRegressor)
from .landmark_predictor import LandmarkPredictor, build_landmark_predictor
from .losses             import (LandmarkL2Loss, WingLoss, AdaptiveWingLoss,
                                  HeatmapFocalLoss, Module2Loss,
                                  generate_gaussian_heatmap)
from .dataset            import (URegProModule2Dataset, build_dataloaders,
                                  LANDMARK_TYPES, N_LANDMARKS)

__version__ = '1.0.0'

__all__ = [
    # Backbone
    'ConvBackbone3D', 'build_backbone',
    # Visual Prompting
    'VisualPromptExtractor', 'CrossCorrelation3D', 'CrossModalPromptAdapter',
    'RigidAligner',
    'soft_argmax_3d', 'voxel_to_feat_coords', 'feat_to_voxel_coords',
    # ICL
    'ICLRefinement', 'PositionEncoding3D', 'QueryInitializer',
    'CrossAttentionLayer', 'CoordRegressor',
    # Main Model
    'LandmarkPredictor', 'build_landmark_predictor',
    # Losses
    'LandmarkL2Loss', 'WingLoss', 'AdaptiveWingLoss',
    'HeatmapFocalLoss', 'Module2Loss',
    'generate_gaussian_heatmap',
    # Dataset
    'URegProModule2Dataset', 'build_dataloaders',
    'LANDMARK_TYPES', 'N_LANDMARKS',
]
