"""
data/process/config.py
======================
数据处理配置 - 针对实际数据集结构
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
import os

# ============================================
# 路径配置
# ============================================

def get_project_root() -> Path:
    """获取项目根目录"""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / 'models').exists() and (parent / 'data').exists():
            return parent
    return current.parent.parent.parent

PROJECT_ROOT = get_project_root()
DATA_ROOT = PROJECT_ROOT / 'data'

@dataclass
class PathConfig:
    """路径配置"""
    # 原始压缩包目录
    raw_dataset_dir: Path = DATA_ROOT / 'raw_images_dataset'

    # 解压后的原始数据
    raw_images_dir: Path = DATA_ROOT / 'raw_images'

    # TCIA 数据集
    tcia_zip_name: str = 'prostate-mri-us-biopsy-TCIA.zip'
    tcia_output_dir: Path = raw_images_dir / 'TCIA'

    # μ-RegPro 数据集
    uregpro_zip_name: str = 'μ-RegPro.zip'  # 或 'uRegPro.zip'
    uregpro_output_dir: Path = raw_images_dir / 'uRegPro'

    # RAG 知识库
    rag_db_dir: Path = DATA_ROOT / 'processed_rag_db'
    embeddings_dir: Path = rag_db_dir / 'embeddings'
    metadata_dir: Path = rag_db_dir / 'meta_data'
    deformation_dir: Path = rag_db_dir / 'deformation_gt'
    atlas_masks_dir: Path = rag_db_dir / 'atlas_masks'

    @property
    def tcia_zip_path(self) -> Path:
        # 尝试多种可能的文件名
        candidates = [
            self.raw_dataset_dir / self.tcia_zip_name,
            self.raw_dataset_dir / 'prostate-mri-us-biopsy-TCIA.zip',
            self.raw_dataset_dir / 'TCIA.zip',
        ]
        for p in candidates:
            if p.exists():
                return p
        return self.raw_dataset_dir / self.tcia_zip_name

    @property
    def uregpro_zip_path(self) -> Path:
        candidates = [
            self.raw_dataset_dir / self.uregpro_zip_name,
            self.raw_dataset_dir / 'μ-RegPro.zip',
            self.raw_dataset_dir / 'uRegPro.zip',
            self.raw_dataset_dir / 'u-RegPro.zip',
        ]
        for p in candidates:
            if p.exists():
                return p
        return self.raw_dataset_dir / self.uregpro_zip_name

    def create_all_dirs(self):
        """创建所有必要的目录"""
        dirs = [
            self.raw_images_dir,
            self.tcia_output_dir,
            self.uregpro_output_dir,
            self.embeddings_dir,
            self.metadata_dir,
            self.deformation_dir,
            self.atlas_masks_dir,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        print(f"✅ 已创建所有目录")


# ============================================
# TCIA 数据集结构配置
# ============================================

@dataclass
class TCIAStructure:
    """
    TCIA 数据集结构

    prostate-mri-us-biopsy-TCIA.zip
    └── dataset/
        ├── train/
        │   ├── fixed_images/      # TRUS (固定图像)
        │   ├── fixed_labels/      # TRUS mask
        │   ├── fixed_lesion/      # TRUS 病灶
        │   ├── moving_images/     # MRI (移动图像)
        │   ├── moving_labels/     # MRI mask
        │   └── moving_lesion/     # MRI 病灶
        ├── valid/
        └── test/
    """
    # 内部结构
    inner_root: str = 'dataset'
    splits: List[str] = field(default_factory=lambda: ['train', 'valid', 'test'])

    # 文件夹命名
    fixed_images: str = 'fixed_images'    # TRUS
    fixed_labels: str = 'fixed_labels'
    fixed_lesion: str = 'fixed_lesion'
    moving_images: str = 'moving_images'  # MRI
    moving_labels: str = 'moving_labels'
    moving_lesion: str = 'moving_lesion'

    # 模态映射 (fixed=TRUS, moving=MRI 是配准的惯例)
    # 但需要根据实际数据确认
    fixed_modality: str = 'trus'  # 或 'us'
    moving_modality: str = 'mri'


# ============================================
# μ-RegPro 数据集结构配置
# ============================================

@dataclass
class URegProStructure:
    """
    μ-RegPro 数据集结构

    μ-RegPro.zip
    └── RegPro/
        ├── train.zip
        │   └── train/
        │       ├── mr_images/
        │       ├── mr_labels/
        │       ├── us_images/
        │       └── us_labels/
        └── val.zip
            └── val/
                └── ...
    """
    # 内部结构
    inner_root: str = 'RegPro'
    inner_zips: List[str] = field(default_factory=lambda: ['train.zip', 'val.zip'])
    splits: List[str] = field(default_factory=lambda: ['train', 'val'])

    # 文件夹命名
    mr_images: str = 'mr_images'
    mr_labels: str = 'mr_labels'
    us_images: str = 'us_images'
    us_labels: str = 'us_labels'

    # 真实物理间距（NIfTI 头文件中记录为 1.0，但官方文档确认为 0.8mm isotropic）
    # 参考：μ-RegPro 官方页面 + Zenodo (zenodo.org/records/7861715)
    true_spacing: float = 0.8  # mm，各向同性


# ============================================
# 预处理配置
# ============================================

@dataclass
class PreprocessConfig:
    """预处理配置"""
    # 重采样目标
    target_spacing: tuple = (0.5, 0.5, 0.5)  # mm

    # 裁剪尺寸
    crop_size: tuple = (128, 128, 128)
    crop_margin: int = 10

    # 强度归一化
    normalize_range: tuple = (0.0, 1.0)
    mri_clip_percentile: tuple = (1, 99)
    trus_clip_percentile: tuple = (0.5, 99.5)

    # 是否应用预处理
    apply_resampling: bool = True
    apply_cropping: bool = True
    apply_normalization: bool = True


# ============================================
# RAG 配置
# ============================================

@dataclass
class RAGBuildConfig:
    """RAG 构建配置"""
    # 形状编码
    shape_feature_dim: int = 512
    geo_feature_dim: int = 6
    total_feature_dim: int = 518

    # Faiss 索引
    index_type: str = 'Flat'  # 小数据集用 Flat

    # 使用哪个数据集构建 RAG
    source_dataset: str = 'TCIA'  # TCIA 有病灶信息，更适合
    source_splits: List[str] = field(default_factory=lambda: ['train', 'valid'])


# ============================================
# 全局配置实例
# ============================================

PATHS = PathConfig()
TCIA = TCIAStructure()
UREGPRO = URegProStructure()
PREPROCESS = PreprocessConfig()
RAG_BUILD = RAGBuildConfig()


# ============================================
# 工具函数
# ============================================

def print_config():
    """打印配置信息"""
    print("=" * 60)
    print("📋 数据处理配置")
    print("=" * 60)

    print(f"\n📁 项目根目录: {PROJECT_ROOT}")
    print(f"📁 数据目录: {DATA_ROOT}")

    print(f"\n📦 TCIA 压缩包: {PATHS.tcia_zip_path}")
    print(f"   存在: {'✅' if PATHS.tcia_zip_path.exists() else '❌'}")

    print(f"\n📦 μ-RegPro 压缩包: {PATHS.uregpro_zip_path}")
    print(f"   存在: {'✅' if PATHS.uregpro_zip_path.exists() else '❌'}")

    print(f"\n📂 TCIA 输出目录: {PATHS.tcia_output_dir}")
    print(f"📂 μ-RegPro 输出目录: {PATHS.uregpro_output_dir}")
    print(f"📂 RAG 知识库: {PATHS.rag_db_dir}")

    print("=" * 60)


if __name__ == '__main__':
    print_config()
