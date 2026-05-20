"""
data/process/preprocessing.py
=============================
医学图像预处理工具（简化版，针对已有 NIfTI 数据）
"""

import sys
from pathlib import Path
from typing import Union, Tuple, Optional, Dict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data.process.config import PREPROCESS
from core.utils import setup_logger, load_nifti, save_nifti

logger = setup_logger('Preprocessing')

# 依赖检查
try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False

try:
    from scipy.ndimage import zoom
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class NIfTIAnalyzer:
    """NIfTI 文件分析器"""

    @staticmethod
    def analyze(path: Union[str, Path]) -> Dict:
        """分析 NIfTI 文件的基本信息"""
        path = Path(path)

        if not path.exists():
            return {'error': f'文件不存在: {path}'}

        try:
            data, affine, header = load_nifti(path)

            # 提取 spacing
            spacing = tuple(np.abs(np.diag(affine)[:3]))

            # 基本统计
            info = {
                'path': str(path),
                'shape': data.shape,
                'spacing': spacing,
                'dtype': str(data.dtype),
                'min': float(data.min()),
                'max': float(data.max()),
                'mean': float(data.mean()),
                'nonzero_ratio': float((data > 0).sum() / data.size),
            }

            # 对于 mask，计算体积
            if info['max'] <= 1 and info['nonzero_ratio'] < 0.5:
                voxel_volume = np.prod(spacing)
                info['volume_mm3'] = float((data > 0.5).sum() * voxel_volume)
                info['is_mask'] = True
            else:
                info['is_mask'] = False

            return info

        except Exception as e:
            return {'error': str(e)}

    @staticmethod
    def analyze_dataset_split(split_dir: Path, structure_type: str = 'tcia') -> Dict:
        """分析一个数据集 split 的所有文件"""
        results = {
            'path': str(split_dir),
            'cases': [],
            'summary': {}
        }

        if structure_type == 'tcia':
            # TCIA 结构
            fixed_images = split_dir / 'fixed_images'
            moving_images = split_dir / 'moving_images'

            if fixed_images.exists():
                for nii in sorted(fixed_images.glob('*.nii.gz'))[:3]:  # 只分析前3个
                    info = NIfTIAnalyzer.analyze(nii)
                    info['type'] = 'fixed_image'
                    results['cases'].append(info)

            if moving_images.exists():
                for nii in sorted(moving_images.glob('*.nii.gz'))[:3]:
                    info = NIfTIAnalyzer.analyze(nii)
                    info['type'] = 'moving_image'
                    results['cases'].append(info)

        elif structure_type == 'uregpro':
            # μ-RegPro 结构
            mr_images = split_dir / 'mr_images'
            us_images = split_dir / 'us_images'

            if mr_images.exists():
                for nii in sorted(mr_images.glob('*.nii.gz'))[:3]:
                    info = NIfTIAnalyzer.analyze(nii)
                    info['type'] = 'mr_image'
                    results['cases'].append(info)

            if us_images.exists():
                for nii in sorted(us_images.glob('*.nii.gz'))[:3]:
                    info = NIfTIAnalyzer.analyze(nii)
                    info['type'] = 'us_image'
                    results['cases'].append(info)

        # 统计摘要
        if results['cases']:
            shapes = [c['shape'] for c in results['cases'] if 'shape' in c]
            spacings = [c['spacing'] for c in results['cases'] if 'spacing' in c]

            results['summary'] = {
                'n_samples': len(results['cases']),
                'shapes': list(set(str(s) for s in shapes)),
                'spacings': list(set(str(s) for s in spacings)),
            }

        return results


class ImagePreprocessor:
    """图像预处理器"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.target_spacing = self.config.get('target_spacing', PREPROCESS.target_spacing)
        self.crop_size = self.config.get('crop_size', PREPROCESS.crop_size)
        self.normalize_range = self.config.get('normalize_range', PREPROCESS.normalize_range)

    def resample_to_spacing(
        self,
        image: np.ndarray,
        current_spacing: Tuple[float, ...],
        target_spacing: Tuple[float, ...] = None,
        order: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """重采样到目标间距"""
        if not HAS_SCIPY:
            raise ImportError("需要 scipy")

        target_spacing = target_spacing or self.target_spacing

        zoom_factors = [c / t for c, t in zip(current_spacing, target_spacing)]
        resampled = zoom(image, zoom_factors, order=order)
        new_affine = np.diag([*target_spacing, 1.0])

        return resampled, new_affine

    def crop_to_mask(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        margin: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, tuple]:
        """基于 mask 裁剪图像"""
        coords = np.argwhere(mask > 0)

        if len(coords) == 0:
            return image, mask, tuple(slice(0, s) for s in image.shape)

        mins = coords.min(axis=0) - margin
        maxs = coords.max(axis=0) + margin + 1

        mins = np.maximum(mins, 0)
        maxs = np.minimum(maxs, image.shape)

        slices = tuple(slice(int(mn), int(mx)) for mn, mx in zip(mins, maxs))

        return image[slices], mask[slices], slices

    def normalize_intensity(
        self,
        image: np.ndarray,
        percentile_low: float = 1,
        percentile_high: float = 99
    ) -> np.ndarray:
        """强度归一化"""
        p_low = np.percentile(image, percentile_low)
        p_high = np.percentile(image, percentile_high)

        clipped = np.clip(image, p_low, p_high)

        if p_high > p_low:
            normalized = (clipped - p_low) / (p_high - p_low)
        else:
            normalized = np.zeros_like(clipped)

        return normalized.astype(np.float32)

    def pad_or_crop_to_size(
        self,
        image: np.ndarray,
        target_size: Tuple[int, ...] = None
    ) -> np.ndarray:
        """填充或裁剪到目标尺寸"""
        target_size = target_size or self.crop_size
        result = np.zeros(target_size, dtype=image.dtype)

        # 计算放置位置（居中）
        src_slices = []
        dst_slices = []

        for dim in range(3):
            src_size = image.shape[dim]
            dst_size = target_size[dim]

            if src_size >= dst_size:
                # 裁剪
                start = (src_size - dst_size) // 2
                src_slices.append(slice(start, start + dst_size))
                dst_slices.append(slice(0, dst_size))
            else:
                # 填充
                start = (dst_size - src_size) // 2
                src_slices.append(slice(0, src_size))
                dst_slices.append(slice(start, start + src_size))

        result[tuple(dst_slices)] = image[tuple(src_slices)]

        return result

    def preprocess_pair(
        self,
        mri_path: Union[str, Path],
        trus_path: Union[str, Path],
        mri_mask_path: Optional[Union[str, Path]] = None,
        trus_mask_path: Optional[Union[str, Path]] = None,
        output_dir: Optional[Path] = None
    ) -> Dict:
        """预处理 MRI-TRUS 配对"""
        logger.info(f"🔄 预处理配对...")

        # 加载 MRI
        mri, mri_affine, _ = load_nifti(mri_path)
        mri_spacing = tuple(np.abs(np.diag(mri_affine)[:3]))

        # 加载 TRUS
        trus, trus_affine, _ = load_nifti(trus_path)
        trus_spacing = tuple(np.abs(np.diag(trus_affine)[:3]))

        # 加载 masks
        mri_mask = None
        trus_mask = None
        if mri_mask_path and Path(mri_mask_path).exists():
            mri_mask, _, _ = load_nifti(mri_mask_path)
        if trus_mask_path and Path(trus_mask_path).exists():
            trus_mask, _, _ = load_nifti(trus_mask_path)

        # 强度归一化
        mri = self.normalize_intensity(mri, *PREPROCESS.mri_clip_percentile)
        trus = self.normalize_intensity(trus, *PREPROCESS.trus_clip_percentile)

        result = {
            'mri': mri,
            'mri_spacing': mri_spacing,
            'trus': trus,
            'trus_spacing': trus_spacing,
            'mri_mask': mri_mask,
            'trus_mask': trus_mask,
        }

        # 保存（如果指定了输出目录）
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            new_affine = np.diag([*mri_spacing, 1.0])
            save_nifti(mri, new_affine, output_dir / 'mri.nii.gz')
            save_nifti(trus, np.diag([*trus_spacing, 1.0]), output_dir / 'trus.nii.gz')

            if mri_mask is not None:
                save_nifti(mri_mask, new_affine, output_dir / 'mri_mask.nii.gz')
            if trus_mask is not None:
                save_nifti(trus_mask, np.diag([*trus_spacing, 1.0]), output_dir / 'trus_mask.nii.gz')

        logger.info(f"  ✅ 预处理完成")
        return result


# ============================================
# 测试
# ============================================

if __name__ == '__main__':
    from data.process.config import PATHS

    print("🧪 测试预处理模块...")

    # 分析已解压的数据
    if PATHS.tcia_output_dir.exists():
        train_dir = PATHS.tcia_output_dir / 'train'
        if train_dir.exists():
            print("\n📊 分析 TCIA train 数据:")
            result = NIfTIAnalyzer.analyze_dataset_split(train_dir, 'tcia')
            print(f"  摘要: {result['summary']}")

            for case in result['cases'][:2]:
                print(f"  - {case.get('type', 'unknown')}: shape={case.get('shape')}, spacing={case.get('spacing')}")
    else:
        print("⚠️ TCIA 数据未解压")

    if PATHS.uregpro_output_dir.exists():
        train_dir = PATHS.uregpro_output_dir / 'train'
        if train_dir.exists():
            print("\n📊 分析 μ-RegPro train 数据:")
            result = NIfTIAnalyzer.analyze_dataset_split(train_dir, 'uregpro')
            print(f"  摘要: {result['summary']}")
    else:
        print("⚠️ μ-RegPro 数据未解压")
