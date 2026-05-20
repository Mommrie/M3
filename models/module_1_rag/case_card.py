"""
case_card.py
============
病例卡片数据结构
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.utils import setup_logger, save_json, load_json

from .shape_encoder import ShapeEncoder
from .geometric_features import GeometricFeatureExtractor
from .landmark_extractor import LandmarkExtractor
from .pseudo_gt_generator import PseudoGTGenerator

logger = setup_logger('CaseCard')


@dataclass
class CaseCard:
    """
    全息病例卡片

    存储一个病例的所有 RAG 相关信息
    """
    # 基础信息
    case_id: str
    organ_type: str = "prostate"
    dataset_source: str = "TCIA"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # 文件路径
    mri_path: str = ""
    trus_path: str = ""
    mri_mask_path: str = ""
    trus_mask_path: str = ""

    # 几何特征
    volume_mm3: float = 0.0
    sphericity: float = 0.0
    elongation: float = 0.0
    bbox_dims: List[float] = field(default_factory=list)

    # 形状 Embedding
    shape_embedding: List[float] = field(default_factory=list)

    # Landmarks
    landmarks_mri: Dict = field(default_factory=dict)
    landmarks_trus: Dict = field(default_factory=dict)

    # 仿射变换
    affine_matrix: List[List[float]] = field(default_factory=list)

    # 元数据
    voxel_spacing_mri: List[float] = field(default_factory=list)
    voxel_spacing_trus: List[float] = field(default_factory=list)

    # 病灶信息（可选）
    has_lesion: bool = False
    lesion_info: Dict = field(default_factory=dict)

    # 临床信息（可选）
    clinical_info: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)

    def save(self, path: str):
        """保存到 JSON 文件"""
        save_json(self.to_dict(), path)
        logger.info(f"💾 保存 CaseCard: {path}")

    @classmethod
    def load(cls, path: str) -> 'CaseCard':
        """从 JSON 文件加载"""
        data = load_json(path)
        return cls(**data)

    def get_search_features(self) -> np.ndarray:
        """
        获取用于检索的综合特征向量

        组合: shape_embedding + 几何特征
        """
        # 形状 embedding
        shape_emb = np.array(self.shape_embedding)

        # 几何特征（归一化）
        geo_features = np.array([
            self.volume_mm3 / 100000,  # 归一化体积
            self.sphericity,
            self.elongation / 5,
            self.bbox_dims[0] / 100 if self.bbox_dims else 0,
            self.bbox_dims[1] / 100 if len(self.bbox_dims) > 1 else 0,
            self.bbox_dims[2] / 100 if len(self.bbox_dims) > 2 else 0,
        ])

        # 拼接
        combined = np.concatenate([shape_emb, geo_features])
        return combined


class CaseCardBuilder:
    """
    病例卡片构建器

    自动从 MRI/TRUS mask 构建完整的 CaseCard
    """

    def __init__(self,
                 shape_encoder: Optional[ShapeEncoder] = None,
                 feature_extractor: Optional[GeometricFeatureExtractor] = None,
                 landmark_extractor: Optional[LandmarkExtractor] = None,
                 pseudo_gt_generator: Optional[PseudoGTGenerator] = None):

        self.shape_encoder = shape_encoder or ShapeEncoder()
        self.feature_extractor = feature_extractor or GeometricFeatureExtractor()
        self.landmark_extractor = landmark_extractor or LandmarkExtractor()
        self.pseudo_gt_generator = pseudo_gt_generator or PseudoGTGenerator()

        logger.info("✅ CaseCardBuilder 初始化完成")

    def build(self,
              case_id: str,
              mri_mask_path: str,
              trus_mask_path: str,
              mri_path: str = "",
              trus_path: str = "",
              organ_type: str = "prostate",
              dataset_source: str = "TCIA",
              clinical_info: Dict = None,
              lesion_info: Dict = None) -> CaseCard:
        """
        构建完整的病例卡片

        Args:
            case_id: 病例 ID
            mri_mask_path: MRI mask 路径
            trus_mask_path: TRUS mask 路径
            mri_path: MRI 图像路径（可选）
            trus_path: TRUS 图像路径（可选）
            organ_type: 器官类型
            dataset_source: 数据集来源
            clinical_info: 临床信息（可选）
            lesion_info: 病灶信息（可选）

        Returns:
            CaseCard: 完整的病例卡片
        """
        logger.info(f"🔨 构建 CaseCard: {case_id}")

        # 1. 提取形状 embedding
        logger.info("   提取形状特征...")
        shape_embedding = self.shape_encoder.encode(mri_mask_path)

        # 2. 提取几何特征
        logger.info("   提取几何特征...")
        geo_features = self.feature_extractor.extract(mri_mask_path)

        # 3. 生成伪真值
        logger.info("   生成伪真值...")
        pseudo_gt = self.pseudo_gt_generator.generate(mri_mask_path, trus_mask_path)

        # 4. 构建 CaseCard
        card = CaseCard(
            case_id=case_id,
            organ_type=organ_type,
            dataset_source=dataset_source,

            mri_path=str(mri_path),
            trus_path=str(trus_path),
            mri_mask_path=str(mri_mask_path),
            trus_mask_path=str(trus_mask_path),

            volume_mm3=geo_features.volume,
            sphericity=geo_features.sphericity,
            elongation=geo_features.elongation,
            bbox_dims=list(geo_features.axis_lengths),

            shape_embedding=shape_embedding.tolist(),

            landmarks_mri=pseudo_gt['landmarks_mri'],
            landmarks_trus=pseudo_gt['landmarks_trus'],

            affine_matrix=pseudo_gt['affine_matrix'].tolist(),

            voxel_spacing_mri=list(pseudo_gt['mri_spacing']),
            voxel_spacing_trus=list(pseudo_gt['trus_spacing']),

            has_lesion=lesion_info is not None,
            lesion_info=lesion_info or {},
            clinical_info=clinical_info or {}
        )

        logger.info(f"✅ CaseCard 构建完成: {case_id}")
        return card


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    import tempfile
    import nibabel as nib

    logger.info("🧪 开始测试 CaseCard...")

    # 创建临时测试数据
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建测试 mask
        def create_ellipsoid(shape, center, radii):
            mask = np.zeros(shape, dtype=np.float32)
            for i in range(shape[0]):
                for j in range(shape[1]):
                    for k in range(shape[2]):
                        if ((i-center[0])/radii[0])**2 + \
                           ((j-center[1])/radii[1])**2 + \
                           ((k-center[2])/radii[2])**2 <= 1:
                            mask[i, j, k] = 1.0
            return mask

        mri_mask = create_ellipsoid((80, 80, 80), (40, 40, 40), (20, 18, 15))
        trus_mask = create_ellipsoid((80, 80, 80), (42, 38, 41), (18, 16, 14))

        # 保存为 NIfTI
        mri_mask_path = f"{tmpdir}/mri_mask.nii.gz"
        trus_mask_path = f"{tmpdir}/trus_mask.nii.gz"

        affine = np.diag([0.5, 0.5, 0.5, 1.0])
        nib.save(nib.Nifti1Image(mri_mask, affine), mri_mask_path)
        nib.save(nib.Nifti1Image(trus_mask, affine), trus_mask_path)

        # 构建 CaseCard
        builder = CaseCardBuilder()
        card = builder.build(
            case_id="TEST-001",
            mri_mask_path=mri_mask_path,
            trus_mask_path=trus_mask_path,
            clinical_info={"psa": 4.5, "gleason": "3+4"}
        )

        # 保存和加载测试
        card_path = f"{tmpdir}/test_card.json"
        card.save(card_path)

        loaded_card = CaseCard.load(card_path)

        logger.info("📊 CaseCard 内容:")
        logger.info(f"   case_id: {loaded_card.case_id}")
        logger.info(f"   volume: {loaded_card.volume_mm3:.2f} mm³")
        logger.info(f"   sphericity: {loaded_card.sphericity:.4f}")
        logger.info(f"   shape_embedding dim: {len(loaded_card.shape_embedding)}")
        logger.info(f"   landmarks: {list(loaded_card.landmarks_mri.keys())}")

        # 测试检索特征
        search_features = loaded_card.get_search_features()
        logger.info(f"   search_features shape: {search_features.shape}")
