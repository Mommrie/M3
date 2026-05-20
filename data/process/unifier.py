"""
data/process/unifier.py
=======================
数据集统一格式化工具 (v2.0)

新增功能：
1. μ-RegPro 质心对齐 (Centroid Alignment)
2. Landmarks 提取与保存
3. 坐标变换记录
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from tqdm import tqdm
import json

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data.process.config import PATHS, TCIA, UREGPRO
from core.utils import setup_logger, load_nifti, save_nifti

logger = setup_logger('DataUnifier')

# 依赖
try:
    from scipy.ndimage import zoom, shift, center_of_mass, label as scipy_label
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    logger.warning("scipy 未安装，请运行: pip install scipy")


# ============================================
# Landmark 提取器
# ============================================

class LandmarkExtractor:
    """从 μ-RegPro label 通道中提取 landmarks"""
    
    # 通道含义（经原始数据体素数量统计确认，见 TODO-D1）
    # 覆盖率：Ch0=100%, Ch1=100%, Ch2=98.6%, Ch3=71.2%, Ch4=23.3%, Ch5=2.7%
    CHANNEL_NAMES = {
        0: "prostate",           # 前列腺整体 (100%)
        1: "lesion",             # 病灶 (100%)
        2: "zonal",              # 区域分界/Zonal boundary (98.6%)
        3: "urethra",            # 尿道 (71.2%) — 与 uregpro_landmarks.json 52/73 完全吻合
        4: "anatomical_points",  # 额外解剖标志点，部分 case 有 (23.3%)
        5: "patient_specific"    # 患者特异性（囊肿/钙化）(2.7%)
    }
    
    @staticmethod
    def extract_centroid(mask: np.ndarray, threshold: float = 0.5) -> Optional[np.ndarray]:
        """
        从 mask 中提取质心（体素坐标）
        
        Returns:
            质心坐标 (3,) 或 None
        """
        binary = (mask > threshold).astype(np.float32)
        if binary.sum() < 10:  # 太小的区域忽略
            return None
        
        com = center_of_mass(binary)
        return np.array(com)
    
    @staticmethod
    def extract_apex_base_from_prostate(
        prostate_mask: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, Optional[np.ndarray]]:
        """
        从前列腺 mask 中提取 apex（尖部）和 base（基底）
        
        假设：Z 轴方向，低 Z = apex, 高 Z = base
        
        Returns:
            {'apex': array or None, 'base': array or None}
        """
        binary = (prostate_mask > threshold).astype(np.float32)
        
        if binary.sum() < 100:
            return {'apex': None, 'base': None}
        
        # 找到 Z 轴范围
        z_profile = binary.sum(axis=(0, 1))
        z_indices = np.where(z_profile > 0)[0]
        
        if len(z_indices) < 2:
            return {'apex': None, 'base': None}
        
        z_min, z_max = z_indices[0], z_indices[-1]
        
        result = {'apex': None, 'base': None}
        
        # Apex: Z 最小切片的质心
        apex_slice = binary[:, :, z_min]
        if apex_slice.sum() > 0:
            com_2d = center_of_mass(apex_slice)
            result['apex'] = np.array([com_2d[0], com_2d[1], z_min])
        
        # Base: Z 最大切片的质心
        base_slice = binary[:, :, z_max]
        if base_slice.sum() > 0:
            com_2d = center_of_mass(base_slice)
            result['base'] = np.array([com_2d[0], com_2d[1], z_max])
        
        return result
    
    @classmethod
    def extract_all_landmarks(
        cls,
        label_data: np.ndarray,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> Dict:
        """
        从多通道 label 中提取所有 landmarks
        
        Args:
            label_data: 4D array (H, W, D, C) 或 3D array
            spacing: 体素间距 (mm)
        
        Returns:
            {
                'apex': [x, y, z] 或 None,  # 物理坐标 (mm)
                'base': [x, y, z] 或 None,
                'lesion': [x, y, z] 或 None,
                'urethra': [x, y, z] 或 None,
                ...
            }
        """
        spacing = np.array(spacing)
        landmarks = {}
        
        # 确保是 4D
        if label_data.ndim == 3:
            label_data = label_data[..., np.newaxis]
        
        n_channels = label_data.shape[-1]
        
        # Ch0: 前列腺 -> apex/base
        if n_channels > 0:
            prostate = label_data[..., 0]
            # 二值化（μ-RegPro label 值域是 0-255）
            if prostate.max() > 1:
                prostate = (prostate > 127).astype(np.float32)
            
            apex_base = cls.extract_apex_base_from_prostate(prostate)
            if apex_base['apex'] is not None:
                landmarks['apex'] = (apex_base['apex'] * spacing).tolist()
            if apex_base['base'] is not None:
                landmarks['base'] = (apex_base['base'] * spacing).tolist()
        
        # Ch1: 病灶
        if n_channels > 1:
            lesion = label_data[..., 1]
            if lesion.max() > 1:
                lesion = (lesion > 127).astype(np.float32)
            
            centroid = cls.extract_centroid(lesion)
            if centroid is not None:
                landmarks['lesion'] = (centroid * spacing).tolist()
        
        # Ch2: Zonal 区域（作为 apex 的几何后备，仅在 Ch0 提取失败时使用）
        if n_channels > 2 and 'apex' not in landmarks:
            zonal_ch = label_data[..., 2]
            if zonal_ch.max() > 1:
                zonal_ch = (zonal_ch > 127).astype(np.float32)

            centroid = cls.extract_centroid(zonal_ch)
            if centroid is not None:
                landmarks['apex'] = (centroid * spacing).tolist()

        # Ch3: 尿道（覆盖率 71.2% = 52/73 cases，已通过体素统计确认）
        if n_channels > 3:
            urethra = label_data[..., 3]
            if urethra.max() > 1:
                urethra = (urethra > 127).astype(np.float32)

            centroid = cls.extract_centroid(urethra)
            if centroid is not None:
                landmarks['urethra'] = (centroid * spacing).tolist()
        
        return landmarks


# ============================================
# 数据集统一器
# ============================================

class DatasetUnifier:
    """
    数据集统一格式化器 (v2.0)
    
    目标：将 TCIA 和 μ-RegPro 统一到相同格式
    - 形状: (128, 128, 64)
    - 强度: [0, 1]
    - 结构: fixed/moving/masks/lesions/landmarks
    
    新增：
    - μ-RegPro 质心对齐
    - Landmarks 自动提取
    """
    
    # ============================================
    # 统一规范
    # ============================================
    TARGET_SHAPE = (128, 128, 64)
    INTENSITY_RANGE = (0.0, 1.0)
    
    # 强度归一化参数
    MRI_PERCENTILE = (1, 99)
    US_PERCENTILE = (0.5, 99.5)
    
    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or (PATHS.raw_images_dir.parent / 'unified')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.stats = {
            'total': 0,
            'success': 0,
            'failed': 0,
            'centroid_aligned': 0,
            'landmarks_extracted': 0,
        }
        
        self.landmark_extractor = LandmarkExtractor()
    
    # ============================================
    # 核心预处理函数
    # ============================================
    
    def resize_volume(
        self,
        data: np.ndarray,
        target_shape: Tuple[int, int, int],
        order: int = 1,
        is_label: bool = False
    ) -> np.ndarray:
        """重采样体积到目标形状"""
        if not HAS_SCIPY:
            raise ImportError("需要 scipy")
        
        if data.shape == target_shape:
            return data
        
        zoom_factors = [t / c for t, c in zip(target_shape, data.shape)]
        interp_order = 0 if is_label else order
        
        resized = zoom(data, zoom_factors, order=interp_order)
        
        # 确保精确匹配
        if resized.shape != target_shape:
            result = np.zeros(target_shape, dtype=resized.dtype)
            slices = [slice(0, min(r, t)) for r, t in zip(resized.shape, target_shape)]
            result[tuple(slices)] = resized[tuple(slices)]
            resized = result
        
        return resized
    
    def normalize_intensity(
        self,
        data: np.ndarray,
        percentile_low: float,
        percentile_high: float
    ) -> np.ndarray:
        """强度归一化到 [0, 1]"""
        data = data.astype(np.float32)
        
        p_low = np.percentile(data, percentile_low)
        p_high = np.percentile(data, percentile_high)
        
        data = np.clip(data, p_low, p_high)
        
        if p_high > p_low:
            data = (data - p_low) / (p_high - p_low)
        else:
            data = np.zeros_like(data)
        
        return data
    
    def squeeze_4d(self, data: np.ndarray) -> np.ndarray:
        """将 4D 数据转换为 3D（图像）"""
        if data.ndim == 4:
            if data.shape[-1] == 1:
                return data.squeeze(axis=-1)
            elif data.shape[0] == 1:
                return data.squeeze(axis=0)
            else:
                return data[..., 0]
        return data
    
    def extract_channel(self, label: np.ndarray, channel: int) -> np.ndarray:
        """从多通道标签中提取指定通道"""
        if label.ndim == 4 and label.shape[-1] > channel:
            ch_data = label[..., channel].astype(np.float32)
            if ch_data.max() > 1:
                ch_data = (ch_data > 127).astype(np.float32)
            return ch_data
        elif label.ndim == 3:
            return (label > 0.5).astype(np.float32)
        return label
    
    # ============================================
    # 质心对齐（新增）
    # ============================================
    
    def compute_centroid(self, mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        计算 mask 的质心（体素坐标）
        
        Returns:
            质心坐标 (3,)
        """
        binary = (mask > threshold).astype(np.float32)
        
        if binary.sum() == 0:
            # 如果 mask 为空，返回中心点
            return np.array(mask.shape) / 2
        
        com = center_of_mass(binary)
        return np.array(com)
    
    def shift_volume(
        self,
        data: np.ndarray,
        shift_vector: np.ndarray,
        order: int = 1,
        is_label: bool = False
    ) -> np.ndarray:
        """
        平移体积
        
        Args:
            data: 3D 体积
            shift_vector: 平移向量 (3,)，体素单位
            order: 插值阶数
            is_label: 是否是标签
        
        Returns:
            平移后的体积
        """
        interp_order = 0 if is_label else order
        return shift(data, shift_vector, order=interp_order, mode='constant', cval=0)
    
    def align_centroids(
        self,
        moving_img: np.ndarray,
        moving_mask: np.ndarray,
        fixed_mask: np.ndarray,
        moving_label_full: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
        """
        将 moving 的质心对齐到 fixed 的质心
        
        Args:
            moving_img: moving 图像
            moving_mask: moving 前列腺 mask
            fixed_mask: fixed 前列腺 mask
            moving_label_full: moving 完整多通道 label（可选）
        
        Returns:
            aligned_img: 对齐后的 moving 图像
            aligned_mask: 对齐后的 moving mask
            aligned_label_full: 对齐后的完整 label（如果提供）
            shift_vector: 平移向量（体素单位）
        """
        # 计算质心
        fixed_centroid = self.compute_centroid(fixed_mask)
        moving_centroid = self.compute_centroid(moving_mask)
        
        # 计算需要的平移（让 moving 移动到 fixed 的位置）
        shift_vector = fixed_centroid - moving_centroid
        
        # 平移 moving 图像和 mask
        aligned_img = self.shift_volume(moving_img, shift_vector, order=1, is_label=False)
        aligned_mask = self.shift_volume(moving_mask, shift_vector, order=0, is_label=True)
        
        # 平移完整 label（如果提供）
        aligned_label_full = None
        if moving_label_full is not None:
            if moving_label_full.ndim == 4:
                aligned_label_full = np.zeros_like(moving_label_full)
                for ch in range(moving_label_full.shape[-1]):
                    aligned_label_full[..., ch] = self.shift_volume(
                        moving_label_full[..., ch], shift_vector, order=0, is_label=True
                    )
            else:
                aligned_label_full = self.shift_volume(
                    moving_label_full, shift_vector, order=0, is_label=True
                )
        
        return aligned_img, aligned_mask, aligned_label_full, shift_vector
    
    # ============================================
    # TCIA 处理（保持不变，增加元数据）
    # ============================================
    
    def process_tcia(self, splits: Optional[List[str]] = None, max_cases: Optional[int] = None):
        """处理 TCIA 数据集"""
        splits = splits or ['train', 'valid', 'test']
        
        logger.info("=" * 60)
        logger.info("🔄 处理 TCIA 数据集")
        logger.info("=" * 60)
        
        for split in splits:
            src_split = split
            dst_split = 'val' if split == 'valid' else split
            
            src_dir = PATHS.tcia_output_dir / src_split
            dst_dir = self.output_dir / 'TCIA' / dst_split
            
            if not src_dir.exists():
                logger.warning(f"⚠️ {src_dir} 不存在，跳过")
                continue
            
            dst_dir.mkdir(parents=True, exist_ok=True)
            
            fixed_images_dir = src_dir / TCIA.fixed_images
            if not fixed_images_dir.exists():
                continue
            
            cases = sorted(fixed_images_dir.glob('*.nii.gz'))
            if max_cases:
                cases = cases[:max_cases]
            
            logger.info(f"\n📂 处理 {split}: {len(cases)} 个病例")
            
            for case_path in tqdm(cases, desc=f"TCIA {split}"):
                self._process_tcia_case(case_path, src_dir, dst_dir)
    
    def _process_tcia_case(self, case_path: Path, src_dir: Path, dst_dir: Path):
        """处理单个 TCIA 病例"""
        case_name = case_path.stem.replace('.nii', '')
        case_out_dir = dst_dir / case_name
        
        if (case_out_dir / 'fixed.nii.gz').exists():
            return
        
        case_out_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 加载数据
            fixed_img, fixed_affine, _ = load_nifti(src_dir / TCIA.fixed_images / f"{case_name}.nii.gz")
            moving_img, moving_affine, _ = load_nifti(src_dir / TCIA.moving_images / f"{case_name}.nii.gz")
            fixed_mask, _, _ = load_nifti(src_dir / TCIA.fixed_labels / f"{case_name}.nii.gz")
            moving_mask, _, _ = load_nifti(src_dir / TCIA.moving_labels / f"{case_name}.nii.gz")
            
            # 记录原始信息
            original_shape_fixed = fixed_img.shape
            original_shape_moving = moving_img.shape
            original_spacing_fixed = tuple(np.abs(np.diag(fixed_affine)[:3]))
            original_spacing_moving = tuple(np.abs(np.diag(moving_affine)[:3]))
            
            # 重采样
            fixed_img = self.resize_volume(fixed_img, self.TARGET_SHAPE, order=1)
            moving_img = self.resize_volume(moving_img, self.TARGET_SHAPE, order=1)
            fixed_mask = self.resize_volume(fixed_mask, self.TARGET_SHAPE, order=0, is_label=True)
            moving_mask = self.resize_volume(moving_mask, self.TARGET_SHAPE, order=0, is_label=True)
            
            # 强度归一化
            fixed_img = self.normalize_intensity(fixed_img, *self.US_PERCENTILE)
            moving_img = self.normalize_intensity(moving_img, *self.MRI_PERCENTILE)
            
            # 二值化 mask
            fixed_mask = (fixed_mask > 0.5).astype(np.float32)
            moving_mask = (moving_mask > 0.5).astype(np.float32)
            
            # 计算 spacing
            physical_size_fixed = [s * sp for s, sp in zip(original_shape_fixed, original_spacing_fixed)]
            new_spacing = [ps / ts for ps, ts in zip(physical_size_fixed, self.TARGET_SHAPE)]
            new_affine = np.diag([*new_spacing, 1.0])
            
            # 保存
            save_nifti(fixed_img, new_affine, case_out_dir / 'fixed.nii.gz')
            save_nifti(moving_img, new_affine, case_out_dir / 'moving.nii.gz')
            save_nifti(fixed_mask, new_affine, case_out_dir / 'fixed_mask.nii.gz')
            save_nifti(moving_mask, new_affine, case_out_dir / 'moving_mask.nii.gz')
            
            # 处理病灶
            has_lesion = False
            fixed_lesion_path = src_dir / TCIA.fixed_lesion / f"{case_name}.nii.gz"
            moving_lesion_path = src_dir / TCIA.moving_lesion / f"{case_name}.nii.gz"
            
            if fixed_lesion_path.exists():
                fixed_lesion, _, _ = load_nifti(fixed_lesion_path)
                fixed_lesion = self.resize_volume(fixed_lesion, self.TARGET_SHAPE, order=0, is_label=True)
                fixed_lesion = (fixed_lesion > 0.5).astype(np.float32)
                save_nifti(fixed_lesion, new_affine, case_out_dir / 'fixed_lesion.nii.gz')
                has_lesion = True
            
            if moving_lesion_path.exists():
                moving_lesion, _, _ = load_nifti(moving_lesion_path)
                moving_lesion = self.resize_volume(moving_lesion, self.TARGET_SHAPE, order=0, is_label=True)
                moving_lesion = (moving_lesion > 0.5).astype(np.float32)
                save_nifti(moving_lesion, new_affine, case_out_dir / 'moving_lesion.nii.gz')
                has_lesion = True
            
            # 体积计算
            voxel_volume = np.prod(new_spacing)
            prostate_volume = float((fixed_mask > 0.5).sum() * voxel_volume)
            
            # 元数据
            meta = {
                "case_id": case_name,
                "source_dataset": "TCIA",
                "original_shape": {
                    "fixed": list(original_shape_fixed),
                    "moving": list(original_shape_moving)
                },
                "unified_shape": list(self.TARGET_SHAPE),
                "original_spacing": {
                    "fixed": [round(s, 4) for s in original_spacing_fixed],
                    "moving": [round(s, 4) for s in original_spacing_moving]
                },
                "unified_spacing": [round(s, 4) for s in new_spacing],
                "has_lesion": has_lesion,
                "has_landmarks": False,
                "centroid_alignment": None,  # TCIA 不需要质心对齐
                "prostate_volume_mm3": round(prostate_volume, 2),
            }
            
            with open(case_out_dir / 'meta.json', 'w') as f:
                json.dump(meta, f, indent=2)
            
            self.stats['success'] += 1
            
        except Exception as e:
            logger.error(f"❌ {case_name} 处理失败: {e}")
            self.stats['failed'] += 1
        
        self.stats['total'] += 1
    
    # ============================================
    # μ-RegPro 处理（新增质心对齐和 landmarks）
    # ============================================
    
    def process_uregpro(self, splits: Optional[List[str]] = None, max_cases: Optional[int] = None):
        """处理 μ-RegPro 数据集"""
        splits = splits or ['train', 'val']
        
        logger.info("=" * 60)
        logger.info("🔄 处理 μ-RegPro 数据集 (含质心对齐)")
        logger.info("=" * 60)
        
        for split in splits:
            src_dir = PATHS.uregpro_output_dir / split
            dst_dir = self.output_dir / 'uRegPro' / split
            
            if not src_dir.exists():
                logger.warning(f"⚠️ {src_dir} 不存在，跳过")
                continue
            
            dst_dir.mkdir(parents=True, exist_ok=True)
            
            mr_images_dir = src_dir / UREGPRO.mr_images
            if not mr_images_dir.exists():
                continue
            
            cases = sorted(mr_images_dir.glob('*.nii.gz'))
            if max_cases:
                cases = cases[:max_cases]
            
            logger.info(f"\n📂 处理 {split}: {len(cases)} 个病例")
            
            for case_path in tqdm(cases, desc=f"uRegPro {split}"):
                self._process_uregpro_case(case_path, src_dir, dst_dir)
    
    def _process_uregpro_case(self, case_path: Path, src_dir: Path, dst_dir: Path):
        """
        处理单个 μ-RegPro 病例
        
        流程：
        1. 加载原始数据
        2. Resize 到目标形状
        3. 质心对齐（移动 MR 到 US 质心位置）
        4. 强度归一化
        5. 提取 landmarks（从对齐后的 label）
        6. 保存所有数据
        """
        case_name = case_path.stem.replace('.nii', '')
        case_out_dir = dst_dir / case_name
        
        # 检查是否已处理
        if (case_out_dir / 'fixed.nii.gz').exists():
            return
        
        case_out_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # ========== 1. 加载原始数据 ==========
            # μ-RegPro: fixed=US, moving=MR
            moving_img, moving_affine, _ = load_nifti(src_dir / UREGPRO.mr_images / f"{case_name}.nii.gz")
            
            us_path = src_dir / UREGPRO.us_images / f"{case_name}.nii.gz"
            if not us_path.exists():
                logger.warning(f"⚠️ 缺少 US 图像: {case_name}")
                return
            fixed_img, fixed_affine, _ = load_nifti(us_path)
            
            # 加载多通道 labels
            moving_label_full, _, _ = load_nifti(src_dir / UREGPRO.mr_labels / f"{case_name}.nii.gz")
            fixed_label_full, _, _ = load_nifti(src_dir / UREGPRO.us_labels / f"{case_name}.nii.gz")
            
            # 记录原始信息
            original_shape_fixed = fixed_img.shape[:3] if fixed_img.ndim == 4 else fixed_img.shape
            original_shape_moving = moving_img.shape[:3] if moving_img.ndim == 4 else moving_img.shape
            original_spacing_fixed = tuple(np.abs(np.diag(fixed_affine)[:3]))
            original_spacing_moving = tuple(np.abs(np.diag(moving_affine)[:3]))

            # TODO-D2 fix: μ-RegPro NIfTI 头文件中 spacing 错误记录为 (1,1,1)，
            # 实际为 0.8mm isotropic（官方文档确认：官方页面 + Zenodo）。
            # 直接覆盖，使 unified_spacing 和 prostate_volume_mm3 物理量纲正确。
            TRUE_UREGPRO_SPACING = (UREGPRO.true_spacing,) * 3
            original_spacing_fixed = TRUE_UREGPRO_SPACING
            original_spacing_moving = TRUE_UREGPRO_SPACING

            # ========== 2. Squeeze 图像 4D -> 3D ==========
            fixed_img = self.squeeze_4d(fixed_img)
            moving_img = self.squeeze_4d(moving_img)
            
            # ========== 3. Resize 到目标形状 ==========
            fixed_img = self.resize_volume(fixed_img, self.TARGET_SHAPE, order=1)
            moving_img = self.resize_volume(moving_img, self.TARGET_SHAPE, order=1)
            
            # 提取并 resize mask (Ch0)
            fixed_mask = self.extract_channel(fixed_label_full, 0)
            moving_mask = self.extract_channel(moving_label_full, 0)
            
            # resize mask 到原始图像形状（如果需要）
            if fixed_mask.shape != original_shape_fixed:
                fixed_mask = self.resize_volume(fixed_mask, original_shape_fixed, order=0, is_label=True)
            if moving_mask.shape != original_shape_moving:
                moving_mask = self.resize_volume(moving_mask, original_shape_moving, order=0, is_label=True)
            
            # resize mask 到目标形状
            fixed_mask = self.resize_volume(fixed_mask, self.TARGET_SHAPE, order=0, is_label=True)
            moving_mask = self.resize_volume(moving_mask, self.TARGET_SHAPE, order=0, is_label=True)
            
            # Resize 完整 label（用于 landmarks 提取）
            moving_label_resized = np.zeros((*self.TARGET_SHAPE, moving_label_full.shape[-1]), dtype=np.float32)
            fixed_label_resized = np.zeros((*self.TARGET_SHAPE, fixed_label_full.shape[-1]), dtype=np.float32)
            
            for ch in range(moving_label_full.shape[-1]):
                ch_data = moving_label_full[..., ch]
                if ch_data.max() > 1:
                    ch_data = (ch_data > 127).astype(np.float32)
                moving_label_resized[..., ch] = self.resize_volume(ch_data, self.TARGET_SHAPE, order=0, is_label=True)
            
            for ch in range(fixed_label_full.shape[-1]):
                ch_data = fixed_label_full[..., ch]
                if ch_data.max() > 1:
                    ch_data = (ch_data > 127).astype(np.float32)
                fixed_label_resized[..., ch] = self.resize_volume(ch_data, self.TARGET_SHAPE, order=0, is_label=True)
            
            # ========== 4. 质心对齐 ==========
            moving_img_aligned, moving_mask_aligned, moving_label_aligned, shift_vector = self.align_centroids(
                moving_img, moving_mask, fixed_mask, moving_label_resized
            )
            
            self.stats['centroid_aligned'] += 1
            
            # ========== 5. 强度归一化 ==========
            fixed_img = self.normalize_intensity(fixed_img, *self.US_PERCENTILE)
            moving_img_aligned = self.normalize_intensity(moving_img_aligned, *self.MRI_PERCENTILE)
            
            # 二值化 mask
            fixed_mask = (fixed_mask > 0.5).astype(np.float32)
            moving_mask_aligned = (moving_mask_aligned > 0.5).astype(np.float32)
            
            # ========== 6. 计算 spacing ==========
            physical_size_fixed = [s * sp for s, sp in zip(original_shape_fixed[:3], original_spacing_fixed)]
            new_spacing = [ps / ts for ps, ts in zip(physical_size_fixed, self.TARGET_SHAPE)]
            new_affine = np.diag([*new_spacing, 1.0])
            
            # ========== 7. 提取 Landmarks ==========
            # 从对齐后的 label 中提取 MR landmarks
            mr_landmarks = self.landmark_extractor.extract_all_landmarks(
                moving_label_aligned, spacing=tuple(new_spacing)
            )
            
            # 从 US label 中提取 US landmarks
            us_landmarks = self.landmark_extractor.extract_all_landmarks(
                fixed_label_resized, spacing=tuple(new_spacing)
            )
            
            # 构建配对 landmarks
            paired_landmarks = {}
            for lm_name in ['apex', 'base', 'lesion', 'urethra']:
                if lm_name in mr_landmarks and lm_name in us_landmarks:
                    paired_landmarks[lm_name] = {
                        'mr': mr_landmarks[lm_name],
                        'us': us_landmarks[lm_name]
                    }
            
            # 保存 landmarks.json
            landmarks_data = {
                "case_id": case_name,
                "split": dst_dir.parent.name,
                "mr": mr_landmarks,
                "us": us_landmarks,
                "paired_landmarks": paired_landmarks,
                "n_paired_points": len(paired_landmarks),
                "coordinate_system": "physical_mm",
                "note": "Landmarks extracted from aligned labels. MR has been centroid-aligned to US."
            }
            
            with open(case_out_dir / 'landmarks.json', 'w') as f:
                json.dump(landmarks_data, f, indent=2)
            
            if len(paired_landmarks) > 0:
                self.stats['landmarks_extracted'] += 1
            
            # ========== 8. 保存图像和 mask ==========
            save_nifti(fixed_img, new_affine, case_out_dir / 'fixed.nii.gz')
            save_nifti(moving_img_aligned, new_affine, case_out_dir / 'moving.nii.gz')
            save_nifti(fixed_mask, new_affine, case_out_dir / 'fixed_mask.nii.gz')
            save_nifti(moving_mask_aligned, new_affine, case_out_dir / 'moving_mask.nii.gz')
            
            # ========== 9. 保存病灶（如果有）==========
            has_lesion = False
            if moving_label_aligned is not None and moving_label_aligned.shape[-1] > 1:
                moving_lesion = moving_label_aligned[..., 1]
                fixed_lesion = fixed_label_resized[..., 1]
                
                if moving_lesion.sum() > 0 or fixed_lesion.sum() > 0:
                    save_nifti(fixed_lesion, new_affine, case_out_dir / 'fixed_lesion.nii.gz')
                    save_nifti(moving_lesion, new_affine, case_out_dir / 'moving_lesion.nii.gz')
                    has_lesion = True
            
            # ========== 10. 保存元数据 ==========
            voxel_volume = np.prod(new_spacing)
            prostate_volume = float((fixed_mask > 0.5).sum() * voxel_volume)
            
            # 计算对齐后的质心距离
            fixed_centroid = self.compute_centroid(fixed_mask)
            moving_centroid = self.compute_centroid(moving_mask_aligned)
            centroid_distance_after = float(np.linalg.norm(fixed_centroid - moving_centroid) * np.mean(new_spacing))
            
            meta = {
                "case_id": case_name,
                "source_dataset": "uRegPro",
                "original_shape": {
                    "fixed": list(original_shape_fixed),
                    "moving": list(original_shape_moving)
                },
                "unified_shape": list(self.TARGET_SHAPE),
                "original_spacing": {
                    "fixed": [round(s, 4) for s in original_spacing_fixed],
                    "moving": [round(s, 4) for s in original_spacing_moving]
                },
                "unified_spacing": [round(s, 4) for s in new_spacing],
                "has_lesion": has_lesion,
                "has_landmarks": len(paired_landmarks) > 0,
                "n_landmarks": len(paired_landmarks),
                "landmark_types": list(paired_landmarks.keys()),
                "centroid_alignment": {
                    "applied": True,
                    "shift_voxels": shift_vector.tolist(),
                    "shift_mm": (shift_vector * np.array(new_spacing)).tolist(),
                    "centroid_distance_after_mm": round(centroid_distance_after, 4)
                },
                "prostate_volume_mm3": round(prostate_volume, 2),
                "original_label_channels": moving_label_full.shape[-1] if moving_label_full.ndim == 4 else 1,
            }
            
            with open(case_out_dir / 'meta.json', 'w') as f:
                json.dump(meta, f, indent=2)
            
            self.stats['success'] += 1
            
        except Exception as e:
            logger.error(f"❌ {case_name} 处理失败: {e}")
            import traceback
            traceback.print_exc()
            self.stats['failed'] += 1
        
        self.stats['total'] += 1
    
    # ============================================
    # 主入口
    # ============================================
    
    def unify_all(self, max_cases: Optional[int] = None):
        """统一处理所有数据集"""
        logger.info("🚀 开始统一数据集格式 (v2.0 - 含质心对齐)")
        logger.info(f"   目标形状: {self.TARGET_SHAPE}")
        logger.info(f"   输出目录: {self.output_dir}")
        
        # 处理 TCIA
        self.process_tcia(max_cases=max_cases)
        
        # 处理 μ-RegPro（含质心对齐）
        self.process_uregpro(max_cases=max_cases)
        
        # 打印统计
        self.print_stats()
        
        return self.stats
    
    def print_stats(self):
        """打印统计信息"""
        logger.info("")
        logger.info("=" * 60)
        logger.info("📊 统一处理完成")
        logger.info("=" * 60)
        logger.info(f"   总计: {self.stats['total']}")
        logger.info(f"   成功: {self.stats['success']}")
        logger.info(f"   失败: {self.stats['failed']}")
        logger.info(f"   质心对齐: {self.stats['centroid_aligned']}")
        logger.info(f"   提取landmarks: {self.stats['landmarks_extracted']}")
        logger.info("=" * 60)


# ============================================
# 便捷函数
# ============================================

def unify_datasets(max_cases: Optional[int] = None, output_dir: Optional[Path] = None) -> Dict:
    """一键统一所有数据集"""
    unifier = DatasetUnifier(output_dir=output_dir)
    return unifier.unify_all(max_cases=max_cases)


def unify_uregpro_only(max_cases: Optional[int] = None, output_dir: Optional[Path] = None) -> Dict:
    """仅处理 μ-RegPro（用于重新生成）"""
    unifier = DatasetUnifier(output_dir=output_dir)
    unifier.process_uregpro(max_cases=max_cases)
    unifier.print_stats()
    return unifier.stats


# ============================================
# 测试
# ============================================

if __name__ == '__main__':
    print("🧪 数据集统一测试 (v2.0)")
    print("=" * 60)
    print("选项:")
    print("  1. 完整处理 (TCIA + μ-RegPro)")
    print("  2. 仅处理 μ-RegPro (重新生成)")
    print("  3. 测试模式 (每个数据集处理 2 个)")
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    if choice == '1':
        response = input("处理数量 (数字或 'all'): ").strip()
        max_cases = None if response.lower() == 'all' else int(response)
        unify_datasets(max_cases=max_cases)
    
    elif choice == '2':
        response = input("处理数量 (数字或 'all'): ").strip()
        max_cases = None if response.lower() == 'all' else int(response)
        unify_uregpro_only(max_cases=max_cases)
    
    elif choice == '3':
        unify_datasets(max_cases=2)
    
    else:
        print("无效选择")