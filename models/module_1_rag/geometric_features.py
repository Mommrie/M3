"""
geometric_features.py
=====================
计算 3D Mask 的几何特征（体积、球形度、包围盒等）
"""

import sys
from pathlib import Path
from typing import Union, Dict, Optional
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from skimage.measure import regionprops

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.utils import setup_logger, load_nifti

logger = setup_logger('GeometricFeatures')


@dataclass
class GeometricFeatures:
    """几何特征数据类"""
    volume: float                    # 体积 (mm³)
    surface_area: float              # 表面积 (mm²)
    sphericity: float                # 球形度 (0-1)
    compactness: float               # 紧凑度
    bbox: tuple                      # 包围盒 (min_d, min_h, min_w, max_d, max_h, max_w)
    bbox_volume: float               # 包围盒体积
    extent: float                    # 填充度 = volume / bbox_volume
    centroid: tuple                  # 质心坐标 (d, h, w)
    principal_axes: np.ndarray       # PCA 主轴方向 (3, 3)
    axis_lengths: tuple              # 主轴长度 (长轴, 中轴, 短轴)
    elongation: float                # 伸长比 = 长轴/短轴
    flatness: float                  # 扁平度 = 中轴/短轴

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'volume': self.volume,
            'surface_area': self.surface_area,
            'sphericity': self.sphericity,
            'compactness': self.compactness,
            'bbox': list(self.bbox),
            'bbox_volume': self.bbox_volume,
            'extent': self.extent,
            'centroid': list(self.centroid),
            'principal_axes': self.principal_axes.tolist(),
            'axis_lengths': list(self.axis_lengths),
            'elongation': self.elongation,
            'flatness': self.flatness
        }

    def to_vector(self) -> np.ndarray:
        """
        转换为用于检索的特征向量

        返回归一化的特征向量 (12,)
        """
        features = np.array([
            self.volume / 100000,          # 归一化体积
            self.sphericity,               # 已在 0-1
            self.compactness,              # 已在 0-1
            self.extent,                   # 已在 0-1
            self.elongation / 5,           # 归一化
            self.flatness / 3,             # 归一化
            self.axis_lengths[0] / 100,    # 归一化长轴
            self.axis_lengths[1] / 100,    # 归一化中轴
            self.axis_lengths[2] / 100,    # 归一化短轴
            self.centroid[0] / 200,        # 归一化质心
            self.centroid[1] / 200,
            self.centroid[2] / 200,
        ])
        return features


class GeometricFeatureExtractor:
    """
    几何特征提取器

    使用方法:
        extractor = GeometricFeatureExtractor()
        features = extractor.extract(mask_path, voxel_spacing=(0.5, 0.5, 0.5))
    """

    def __init__(self):
        logger.info("✅ GeometricFeatureExtractor 初始化完成")

    def extract(self,
                mask_or_path: Union[str, Path, np.ndarray],
                voxel_spacing: tuple = (1.0, 1.0, 1.0),
                affine: Optional[np.ndarray] = None) -> GeometricFeatures:
        """
        提取 3D Mask 的几何特征

        Args:
            mask_or_path: NIfTI 文件路径或 numpy 数组
            voxel_spacing: 体素间距 (d, h, w) in mm
            affine: NIfTI 仿射矩阵（用于自动获取 spacing）

        Returns:
            GeometricFeatures: 几何特征对象
        """
        # 加载 mask
        if isinstance(mask_or_path, (str, Path)):
            logger.info(f"📂 加载 Mask: {mask_or_path}")
            mask, file_affine, header = load_nifti(mask_or_path)
            if affine is None:
                affine = file_affine
                # 从 affine 提取 spacing
                voxel_spacing = tuple(np.abs(np.diag(affine)[:3]))
                logger.info(f"📐 从 NIfTI 提取 spacing: {voxel_spacing}")
        else:
            mask = mask_or_path

        # 二值化
        mask = (mask > 0).astype(np.uint8)

        # 检查是否有前景
        if mask.sum() == 0:
            raise ValueError("Mask 为空，无法提取特征")

        logger.info(f"📊 Mask 统计: shape={mask.shape}, voxels={mask.sum()}")

        # 获取前景点坐标
        points = np.argwhere(mask > 0)

        # 1. 体积
        voxel_volume = np.prod(voxel_spacing)
        volume = mask.sum() * voxel_volume
        logger.info(f"   体积: {volume:.2f} mm³")

        # 2. 表面积（使用梯度近似）
        surface_area = self._compute_surface_area(mask, voxel_spacing)
        logger.info(f"   表面积: {surface_area:.2f} mm²")

        # 3. 球形度
        sphericity = self._compute_sphericity(volume, surface_area)
        logger.info(f"   球形度: {sphericity:.4f}")

        # 4. 紧凑度
        compactness = self._compute_compactness(volume, surface_area)

        # 5. 包围盒
        bbox = (points[:, 0].min(), points[:, 1].min(), points[:, 2].min(),
                points[:, 0].max(), points[:, 1].max(), points[:, 2].max())
        bbox_dims = np.array([
            (bbox[3] - bbox[0]) * voxel_spacing[0],
            (bbox[4] - bbox[1]) * voxel_spacing[1],
            (bbox[5] - bbox[2]) * voxel_spacing[2]
        ])
        bbox_volume = np.prod(bbox_dims)
        extent = volume / bbox_volume if bbox_volume > 0 else 0
        logger.info(f"   包围盒尺寸: {bbox_dims}")

        # 6. 质心
        centroid = tuple(points.mean(axis=0))

        # 7. PCA 主轴
        principal_axes, axis_lengths = self._compute_pca(points, voxel_spacing)

        # 8. 伸长比和扁平度
        elongation = axis_lengths[0] / axis_lengths[2] if axis_lengths[2] > 0 else 1.0
        flatness = axis_lengths[1] / axis_lengths[2] if axis_lengths[2] > 0 else 1.0

        features = GeometricFeatures(
            volume=volume,
            surface_area=surface_area,
            sphericity=sphericity,
            compactness=compactness,
            bbox=bbox,
            bbox_volume=bbox_volume,
            extent=extent,
            centroid=centroid,
            principal_axes=principal_axes,
            axis_lengths=tuple(axis_lengths),
            elongation=elongation,
            flatness=flatness
        )

        logger.info(f"✅ 几何特征提取完成")
        return features

    def _compute_surface_area(self, mask: np.ndarray, spacing: tuple) -> float:
        """使用梯度法估算表面积"""
        # 计算梯度
        gx = np.abs(np.diff(mask, axis=0, prepend=0))
        gy = np.abs(np.diff(mask, axis=1, prepend=0))
        gz = np.abs(np.diff(mask, axis=2, prepend=0))

        # 每个面的面积
        area_xy = spacing[0] * spacing[1]
        area_xz = spacing[0] * spacing[2]
        area_yz = spacing[1] * spacing[2]

        surface = gx.sum() * area_yz + gy.sum() * area_xz + gz.sum() * area_xy
        return surface

    def _compute_sphericity(self, volume: float, surface_area: float) -> float:
        """
        计算球形度
        Sphericity = (π^(1/3) * (6V)^(2/3)) / A
        完美球体 = 1.0
        """
        if surface_area == 0:
            return 0.0
        sphericity = (np.pi ** (1/3) * (6 * volume) ** (2/3)) / surface_area
        return min(sphericity, 1.0)  # 限制在 0-1

    def _compute_compactness(self, volume: float, surface_area: float) -> float:
        """
        计算紧凑度
        Compactness = 36π * V² / A³
        """
        if surface_area == 0:
            return 0.0
        compactness = (36 * np.pi * volume**2) / (surface_area**3)
        return min(compactness, 1.0)

    def _compute_pca(self, points: np.ndarray, spacing: tuple) -> tuple:
        """
        PCA 分析获取主轴方向和长度

        Returns:
            principal_axes: (3, 3) 主轴方向矩阵
            axis_lengths: (3,) 主轴长度（降序）
        """
        # 转换为物理坐标
        points_phys = points * np.array(spacing)

        # 中心化
        center = points_phys.mean(axis=0)
        points_centered = points_phys - center

        # 协方差矩阵
        cov = np.cov(points_centered.T)

        # 特征分解
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # 降序排列
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # 主轴长度（用标准差的2倍近似）
        axis_lengths = 2 * np.sqrt(eigenvalues + 1e-6)

        return eigenvectors.T, axis_lengths


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    logger.info("🧪 开始测试 GeometricFeatureExtractor...")

    # 创建测试椭球体
    mask = np.zeros((100, 100, 100), dtype=np.float32)
    center = (50, 50, 50)
    for i in range(100):
        for j in range(100):
            for k in range(100):
                if ((i-center[0])/25)**2 + ((j-center[1])/20)**2 + ((k-center[2])/15)**2 <= 1:
                    mask[i, j, k] = 1.0

    # 提取特征
    extractor = GeometricFeatureExtractor()
    features = extractor.extract(mask, voxel_spacing=(0.5, 0.5, 0.5))

    logger.info("📊 提取的特征:")
    for key, value in features.to_dict().items():
        if isinstance(value, float):
            logger.info(f"   {key}: {value:.4f}")
        else:
            logger.info(f"   {key}: {value}")

    # 测试转换为向量
    vec = features.to_vector()
    logger.info(f"📊 特征向量: shape={vec.shape}")
