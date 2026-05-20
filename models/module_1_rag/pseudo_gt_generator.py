"""
pseudo_gt_generator.py
======================
伪真值形变场生成器
方案 C: Mask-Based 仿射 + Landmark TPS
"""

import sys
from pathlib import Path
from typing import Union, Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.utils import setup_logger, load_nifti, save_nifti

from .landmark_extractor import LandmarkExtractor, Landmarks

logger = setup_logger('PseudoGTGenerator')


class PseudoGTGenerator:
    """
    伪真值形变场生成器

    Pipeline:
    1. Phase 1: 基于 Mask 几何的仿射对齐（质心 + PCA 主轴）
    2. Phase 2: 基于 Landmark 的 TPS 形变场

    使用方法:
        generator = PseudoGTGenerator()
        result = generator.generate(mri_mask_path, trus_mask_path)
        # result['affine_matrix']: 4x4 仿射矩阵
        # result['landmarks_mri']: MRI 上的 landmarks
        # result['landmarks_trus']: TRUS 上的 landmarks
        # result['tps_field']: TPS 形变场 (可选，在线计算)
    """

    def __init__(self,
                 compute_dense_field: bool = False,
                 field_resolution: tuple = (64, 64, 64)):
        """
        Args:
            compute_dense_field: 是否预计算稠密形变场（耗内存）
            field_resolution: 形变场分辨率
        """
        self.compute_dense_field = compute_dense_field
        self.field_resolution = field_resolution
        self.landmark_extractor = LandmarkExtractor()

        logger.info(f"✅ PseudoGTGenerator 初始化: compute_dense={compute_dense_field}")

    def generate(self,
                 mri_mask_or_path: Union[str, Path, np.ndarray],
                 trus_mask_or_path: Union[str, Path, np.ndarray],
                 mri_spacing: tuple = (1.0, 1.0, 1.0),
                 trus_spacing: tuple = (1.0, 1.0, 1.0)) -> Dict:
        """
        生成伪真值

        Args:
            mri_mask_or_path: MRI mask
            trus_mask_or_path: TRUS mask
            mri_spacing: MRI 体素间距
            trus_spacing: TRUS 体素间距

        Returns:
            Dict: 包含仿射矩阵、landmarks、可选的形变场
        """
        logger.info("🚀 开始生成伪真值形变场...")

        # 加载 masks
        if isinstance(mri_mask_or_path, (str, Path)):
            mri_mask, mri_affine, _ = load_nifti(mri_mask_or_path)
            mri_spacing = tuple(np.abs(np.diag(mri_affine)[:3]))
        else:
            mri_mask = mri_mask_or_path

        if isinstance(trus_mask_or_path, (str, Path)):
            trus_mask, trus_affine, _ = load_nifti(trus_mask_or_path)
            trus_spacing = tuple(np.abs(np.diag(trus_affine)[:3]))
        else:
            trus_mask = trus_mask_or_path

        # Phase 1: 仿射对齐
        logger.info("📐 Phase 1: 计算仿射变换...")
        affine_matrix = self._compute_affine_from_masks(
            mri_mask, trus_mask, mri_spacing, trus_spacing
        )

        # Phase 2: 提取 Landmarks
        logger.info("📍 Phase 2: 提取 Landmarks...")
        landmarks_mri = self.landmark_extractor.extract(mri_mask, mri_spacing)
        landmarks_trus = self.landmark_extractor.extract(trus_mask, trus_spacing)

        result = {
            'affine_matrix': affine_matrix,
            'landmarks_mri': landmarks_mri.to_dict(),
            'landmarks_trus': landmarks_trus.to_dict(),
            'mri_spacing': mri_spacing,
            'trus_spacing': trus_spacing
        }

        # Phase 3 (可选): 预计算稠密形变场
        if self.compute_dense_field:
            logger.info("🔄 Phase 3: 计算稠密 TPS 形变场...")
            tps_field = self._compute_tps_field(
                landmarks_mri.to_array(),
                landmarks_trus.to_array(),
                mri_mask.shape
            )
            result['tps_field'] = tps_field

        logger.info("✅ 伪真值生成完成")
        return result

    def _compute_affine_from_masks(self,
                                    mri_mask: np.ndarray,
                                    trus_mask: np.ndarray,
                                    mri_spacing: tuple,
                                    trus_spacing: tuple) -> np.ndarray:
        """
        基于 Mask 几何计算仿射变换矩阵

        步骤:
        1. 计算两个 mask 的质心
        2. PCA 主轴对齐
        3. 可选: 缩放对齐

        Returns:
            affine: 4x4 变换矩阵 (MRI -> TRUS)
        """
        # 获取前景点
        pts_mri = np.argwhere(mri_mask > 0).astype(float)
        pts_trus = np.argwhere(trus_mask > 0).astype(float)

        # 转换为物理坐标
        pts_mri_phys = pts_mri * np.array(mri_spacing)
        pts_trus_phys = pts_trus * np.array(trus_spacing)

        # 1. 质心
        center_mri = pts_mri_phys.mean(axis=0)
        center_trus = pts_trus_phys.mean(axis=0)
        logger.info(f"   MRI 质心: {center_mri}")
        logger.info(f"   TRUS 质心: {center_trus}")

        # 2. PCA 主轴
        pca_mri = PCA(n_components=3)
        pca_trus = PCA(n_components=3)

        pca_mri.fit(pts_mri_phys - center_mri)
        pca_trus.fit(pts_trus_phys - center_trus)

        axes_mri = pca_mri.components_  # (3, 3)
        axes_trus = pca_trus.components_

        # 3. 计算旋转矩阵 (MRI axes -> TRUS axes)
        # R = axes_trus.T @ axes_mri
        R = axes_trus.T @ axes_mri

        # 确保是合法的旋转矩阵 (det = 1)
        if np.linalg.det(R) < 0:
            # 翻转一个轴
            R[:, 2] *= -1

        # 4. 计算平移
        t = center_trus - R @ center_mri

        # 5. 构建 4x4 仿射矩阵
        affine = np.eye(4)
        affine[:3, :3] = R
        affine[:3, 3] = t

        logger.info(f"   旋转矩阵 det: {np.linalg.det(R):.4f}")
        logger.info(f"   平移向量: {t}")

        return affine

    def _compute_tps_field(self, landmarks_mri: np.ndarray, landmarks_trus: np.ndarray, grid_shape: tuple) -> np.ndarray:
        """使用 TPS 插值计算稠密形变场"""
        # 计算位移
        displacements = landmarks_trus - landmarks_mri
    
        n_points = len(landmarks_mri)
        logger.info(f"   创建 TPS 插值器: {n_points} 个控制点")
    
        if n_points >= 4:
            degree = 1
        elif n_points >= 1:
            degree = 0
            logger.warning(f"⚠️ 控制点不足 ({n_points}<4)，使用 degree=0")
        else:
            raise ValueError("至少需要 1 个控制点")
    
        # 分别对 x, y, z 方向插值
        interp_x = RBFInterpolator(landmarks_mri, displacements[:, 0], kernel='thin_plate_spline', smoothing=0.1, degree=degree)
        interp_y = RBFInterpolator(landmarks_mri, displacements[:, 1], kernel='thin_plate_spline', smoothing=0.1, degree=degree)
        interp_z = RBFInterpolator(landmarks_mri, displacements[:, 2], kernel='thin_plate_spline', smoothing=0.1, degree=degree)

        # 生成采样网格
        D, H, W = grid_shape
        d_coords = np.linspace(0, D-1, self.field_resolution[0])
        h_coords = np.linspace(0, H-1, self.field_resolution[1])
        w_coords = np.linspace(0, W-1, self.field_resolution[2])

        grid = np.stack(np.meshgrid(d_coords, h_coords, w_coords, indexing='ij'), axis=-1)
        grid_flat = grid.reshape(-1, 3)

        logger.info(f"   插值网格: {grid_flat.shape}")

        # 插值
        dx = interp_x(grid_flat)
        dy = interp_y(grid_flat)
        dz = interp_z(grid_flat)

        # 重塑
        field = np.stack([dx, dy, dz], axis=-1)
        field = field.reshape(*self.field_resolution, 3)

        logger.info(f"   形变场: shape={field.shape}, max_disp={np.abs(field).max():.2f}")

        return field

    def compute_tps_at_points(self, query_points: np.ndarray, landmarks_mri: np.ndarray, landmarks_trus: np.ndarray) -> np.ndarray:
        """
        在指定点处计算 TPS 位移（在线计算，节省内存）

        Args:
            query_points: (M, 3) 查询点坐标
            landmarks_mri: (N, 3) MRI landmarks
            landmarks_trus: (N, 3) TRUS landmarks

        Returns:
            displacements: (M, 3) 位移向量
        """
        # 计算 landmark 位移
        landmark_disps = landmarks_trus - landmarks_mri

        n_points = len(landmarks_mri)

        # 根据控制点数量选择合适的 degree
        # 3D TPS 要求: degree=1 需要至少 4 个点, degree=0 需要 1 个点
        if n_points >= 4:
            degree = 1  # 标准 TPS（含线性多项式项）
        elif n_points >= 1:
            degree = 0  # 仅常数项
            logger.warning(f"⚠️ 控制点不足 ({n_points}<4)，使用 degree=0")
        else:
            raise ValueError("至少需要 1 个控制点")

        # 创建插值器
        interp_x = RBFInterpolator(landmarks_mri, landmark_disps[:, 0], kernel='thin_plate_spline', smoothing=0.1, degree=degree)
        interp_y = RBFInterpolator(landmarks_mri, landmark_disps[:, 1], kernel='thin_plate_spline', smoothing=0.1, degree=degree)
        interp_z = RBFInterpolator(landmarks_mri, landmark_disps[:, 2], kernel='thin_plate_spline', smoothing=0.1, degree=degree)

        # 插值
        dx = interp_x(query_points)
        dy = interp_y(query_points)
        dz = interp_z(query_points)

        return np.stack([dx, dy, dz], axis=-1)


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    logger.info("🧪 开始测试 PseudoGTGenerator...")

    # 创建两个不同的椭球体模拟 MRI 和 TRUS mask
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

    # MRI mask: 较大的椭球
    mri_mask = create_ellipsoid((100, 100, 100), (50, 50, 50), (25, 20, 15))

    # TRUS mask: 稍微变形和位移的椭球
    trus_mask = create_ellipsoid((100, 100, 100), (55, 48, 52), (22, 18, 16))

    logger.info(f"📊 MRI mask volume: {mri_mask.sum()}")
    logger.info(f"📊 TRUS mask volume: {trus_mask.sum()}")

    # 生成伪真值
    generator = PseudoGTGenerator(compute_dense_field=True, field_resolution=(32, 32, 32))
    result = generator.generate(mri_mask, trus_mask)

    logger.info("📊 生成结果:")
    logger.info(f"   仿射矩阵:\n{result['affine_matrix']}")
    logger.info(f"   MRI Landmarks: {list(result['landmarks_mri'].keys())}")
    logger.info(f"   TRUS Landmarks: {list(result['landmarks_trus'].keys())}")

    if 'tps_field' in result:
        field = result['tps_field']
        logger.info(f"   TPS 形变场: shape={field.shape}")
        logger.info(f"   最大位移: {np.abs(field).max():.2f} voxels")
