"""
landmark_extractor.py
=====================
从 3D Mask 自动提取解剖 Landmark
"""

import sys
from pathlib import Path
from typing import Union, Dict, List, Optional
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.utils import setup_logger, load_nifti

logger = setup_logger('LandmarkExtractor')


@dataclass
class Landmarks:
    """Landmark 数据类"""
    centroid: np.ndarray      # 质心 (3,)
    apex: np.ndarray          # 尖部 (3,)
    base: np.ndarray          # 底部 (3,)
    left: np.ndarray          # 左侧极点 (3,)
    right: np.ndarray         # 右侧极点 (3,)
    anterior: np.ndarray      # 前部极点 (3,)
    posterior: np.ndarray     # 后部极点 (3,)

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'centroid': self.centroid.tolist(),
            'apex': self.apex.tolist(),
            'base': self.base.tolist(),
            'left': self.left.tolist(),
            'right': self.right.tolist(),
            'anterior': self.anterior.tolist(),
            'posterior': self.posterior.tolist()
        }

    def to_array(self) -> np.ndarray:
        """转换为 (7, 3) 数组"""
        return np.stack([
            self.centroid,
            self.apex,
            self.base,
            self.left,
            self.right,
            self.anterior,
            self.posterior
        ], axis=0)

    @classmethod
    def from_dict(cls, d: Dict) -> 'Landmarks':
        """从字典创建"""
        return cls(
            centroid=np.array(d['centroid']),
            apex=np.array(d['apex']),
            base=np.array(d['base']),
            left=np.array(d['left']),
            right=np.array(d['right']),
            anterior=np.array(d['anterior']),
            posterior=np.array(d['posterior'])
        )

    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'Landmarks':
        """从 (7, 3) 数组创建"""
        return cls(
            centroid=arr[0],
            apex=arr[1],
            base=arr[2],
            left=arr[3],
            right=arr[4],
            anterior=arr[5],
            posterior=arr[6]
        )


class LandmarkExtractor:
    """
    Landmark 提取器

    使用 PCA 主轴和极值点自动提取解剖 Landmark
    """

    def __init__(self):
        logger.info("✅ LandmarkExtractor 初始化完成")

    def extract(self,
                mask_or_path: Union[str, Path, np.ndarray],
                voxel_spacing: tuple = (1.0, 1.0, 1.0)) -> Landmarks:
        """
        从 3D Mask 提取 Landmarks

        Args:
            mask_or_path: NIfTI 文件路径或 numpy 数组
            voxel_spacing: 体素间距

        Returns:
            Landmarks: 提取的 landmark 坐标
        """
        # 加载 mask
        if isinstance(mask_or_path, (str, Path)):
            logger.info(f"📂 加载 Mask: {mask_or_path}")
            mask, affine, _ = load_nifti(mask_or_path)
            voxel_spacing = tuple(np.abs(np.diag(affine)[:3]))
        else:
            mask = mask_or_path

        # 二值化
        mask = (mask > 0).astype(np.uint8)

        if mask.sum() == 0:
            raise ValueError("Mask 为空")

        # 获取前景点坐标
        points = np.argwhere(mask > 0)

        # 1. 质心
        centroid = points.mean(axis=0)
        logger.info(f"📍 质心: {centroid}")

        # 2. PCA 分析
        pca = PCA(n_components=3)
        points_centered = points - centroid
        pca.fit(points_centered)

        # 主轴方向
        axes = pca.components_  # (3, 3), 每行是一个主轴方向

        # 3. 沿各主轴投影，找极值点
        # 第一主轴 -> Apex/Base
        proj1 = points_centered @ axes[0]
        apex_idx = np.argmin(proj1)
        base_idx = np.argmax(proj1)
        apex = points[apex_idx]
        base = points[base_idx]
        logger.info(f"📍 Apex: {apex}, Base: {base}")

        # 第二主轴 -> Left/Right
        proj2 = points_centered @ axes[1]
        left_idx = np.argmin(proj2)
        right_idx = np.argmax(proj2)
        left = points[left_idx]
        right = points[right_idx]
        logger.info(f"📍 Left: {left}, Right: {right}")

        # 第三主轴 -> Anterior/Posterior
        proj3 = points_centered @ axes[2]
        anterior_idx = np.argmin(proj3)
        posterior_idx = np.argmax(proj3)
        anterior = points[anterior_idx]
        posterior = points[posterior_idx]
        logger.info(f"📍 Anterior: {anterior}, Posterior: {posterior}")

        landmarks = Landmarks(
            centroid=centroid,
            apex=apex.astype(float),
            base=base.astype(float),
            left=left.astype(float),
            right=right.astype(float),
            anterior=anterior.astype(float),
            posterior=posterior.astype(float)
        )

        logger.info(f"✅ Landmark 提取完成: 共 7 个点")
        return landmarks

    def extract_surface_samples(self,
                                 mask: np.ndarray,
                                 n_samples: int = 100) -> np.ndarray:
        """
        从 Mask 表面采样点

        Args:
            mask: 3D mask
            n_samples: 采样点数

        Returns:
            points: (n_samples, 3) 表面点坐标
        """
        # 提取表面
        eroded = ndimage.binary_erosion(mask)
        surface = mask.astype(bool) & ~eroded

        surface_points = np.argwhere(surface)

        if len(surface_points) <= n_samples:
            return surface_points.astype(float)

        # 均匀采样
        indices = np.linspace(0, len(surface_points)-1, n_samples, dtype=int)
        sampled = surface_points[indices]

        logger.info(f"📊 表面采样: {len(surface_points)} -> {n_samples} 点")
        return sampled.astype(float)


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    logger.info("🧪 开始测试 LandmarkExtractor...")

    # 创建测试椭球体
    mask = np.zeros((100, 100, 100), dtype=np.float32)
    center = (50, 50, 50)
    for i in range(100):
        for j in range(100):
            for k in range(100):
                if ((i-center[0])/25)**2 + ((j-center[1])/20)**2 + ((k-center[2])/15)**2 <= 1:
                    mask[i, j, k] = 1.0

    # 提取 landmarks
    extractor = LandmarkExtractor()
    landmarks = extractor.extract(mask)

    logger.info("📊 提取的 Landmarks:")
    for key, value in landmarks.to_dict().items():
        logger.info(f"   {key}: {value}")

    # 测试表面采样
    surface_pts = extractor.extract_surface_samples(mask, n_samples=50)
    logger.info(f"📊 表面采样点: {surface_pts.shape}")
