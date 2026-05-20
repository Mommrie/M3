"""
data/process/uregpro_preprocessor.py
====================================
μ-RegPro 数据集专用预处理器

功能：
1. 形状统一 (MR/US 配对)
2. 维度修正 (squeeze)
3. 重采样到统一尺寸
4. 强度归一化
5. 生成训练就绪的数据
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from tqdm import tqdm
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data.process.config import PATHS, UREGPRO, PREPROCESS
from core.utils import setup_logger, load_nifti, save_nifti

logger = setup_logger('URegProPreprocessor')

# 依赖检查
try:
    from scipy.ndimage import zoom
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    logger.warning("scipy 未安装，重采样功能将不可用")


class URegProPreprocessor:
    """
    μ-RegPro 数据集预处理器
    
    解决的问题：
    1. MR/US 形状不一致
    2. 可能存在的多余维度 (4D -> 3D)
    3. 不同分辨率的图像统一
    """
    
    def __init__(
        self,
        target_shape: Tuple[int, int, int] = (128, 128, 64),
        target_spacing: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        normalize: bool = True,
        output_dir: Optional[Path] = None
    ):
        """
        Args:
            target_shape: 目标输出形状 (H, W, D)
            target_spacing: 目标体素间距 (mm)
            normalize: 是否进行强度归一化
            output_dir: 处理后数据的输出目录
        """
        self.target_shape = target_shape
        self.target_spacing = target_spacing
        self.normalize = normalize
        self.output_dir = output_dir or (PATHS.raw_images_dir / 'uRegPro_processed')
        
        # 统计信息
        self.stats = {
            'total_pairs': 0,
            'success': 0,
            'failed': 0,
            'shape_mismatches': 0,
            'squeezed': 0,
            'resized': 0,
        }
    
    # ============================================
    # 核心预处理函数
    # ============================================
    
    def fix_dimensions(self, data: np.ndarray, name: str = "") -> np.ndarray:
        """
        修正数组维度，确保是 3D
        
        处理情况：
        - (H, W, D, 1) -> (H, W, D)  # 多余的通道维度
        - (1, H, W, D) -> (H, W, D)  # 多余的批次维度
        - (H, W, D, T) -> (H, W, D)  # 时间序列，取第一帧
        """
        original_shape = data.shape
        
        # 4D -> 3D
        if data.ndim == 4:
            if data.shape[-1] == 1:
                data = data.squeeze(axis=-1)
                logger.debug(f"  {name}: 移除末尾维度 {original_shape} -> {data.shape}")
            elif data.shape[0] == 1:
                data = data.squeeze(axis=0)
                logger.debug(f"  {name}: 移除首位维度 {original_shape} -> {data.shape}")
            else:
                # 可能是时间序列，取第一帧
                data = data[..., 0]
                logger.warning(f"  {name}: 4D数据取第一帧 {original_shape} -> {data.shape}")
            self.stats['squeezed'] += 1
        
        # 5D+ -> 3D (极端情况)
        while data.ndim > 3:
            data = np.squeeze(data)
            self.stats['squeezed'] += 1
        
        # 2D -> 3D (添加维度)
        if data.ndim == 2:
            data = data[:, :, np.newaxis]
            logger.warning(f"  {name}: 2D数据扩展为3D {original_shape} -> {data.shape}")
        
        if data.ndim != 3:
            raise ValueError(f"{name}: 无法转换为3D，当前维度 {data.ndim}")
        
        return data
    
    def resize_volume(
        self, 
        data: np.ndarray, 
        target_shape: Tuple[int, int, int],
        order: int = 1,
        is_label: bool = False
    ) -> np.ndarray:
        """
        重采样体积到目标形状
        
        Args:
            data: 输入体积 (H, W, D)
            target_shape: 目标形状
            order: 插值阶数 (0=最近邻, 1=线性, 3=三次)
            is_label: 是否是标签图像 (使用最近邻插值)
        """
        if not HAS_SCIPY:
            raise ImportError("需要安装 scipy: pip install scipy")
        
        current_shape = data.shape
        
        # 如果形状已经匹配，直接返回
        if current_shape == target_shape:
            return data
        
        # 计算缩放因子
        zoom_factors = [t / c for t, c in zip(target_shape, current_shape)]
        
        # 标签图像用最近邻插值保持离散值
        interp_order = 0 if is_label else order
        
        resized = zoom(data, zoom_factors, order=interp_order)
        
        # 确保输出形状精确匹配（处理浮点误差）
        if resized.shape != target_shape:
            # 裁剪或填充
            result = np.zeros(target_shape, dtype=resized.dtype)
            slices_src = []
            slices_dst = []
            for i in range(3):
                size = min(resized.shape[i], target_shape[i])
                slices_src.append(slice(0, size))
                slices_dst.append(slice(0, size))
            result[tuple(slices_dst)] = resized[tuple(slices_src)]
            resized = result
        
        self.stats['resized'] += 1
        return resized
    
    def normalize_intensity(
        self,
        data: np.ndarray,
        percentile_low: float = 1,
        percentile_high: float = 99,
        clip: bool = True
    ) -> np.ndarray:
        """
        强度归一化到 [0, 1]
        """
        data = data.astype(np.float32)
        
        p_low = np.percentile(data, percentile_low)
        p_high = np.percentile(data, percentile_high)
        
        if clip:
            data = np.clip(data, p_low, p_high)
        
        if p_high > p_low:
            data = (data - p_low) / (p_high - p_low)
        else:
            data = np.zeros_like(data)
        
        return data
    
    def match_pair_shapes(
        self,
        mr_data: np.ndarray,
        us_data: np.ndarray,
        mr_label: Optional[np.ndarray] = None,
        us_label: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        确保 MR/US 配对具有相同形状
        
        策略：
        1. 如果形状相同，直接返回
        2. 如果指定了 target_shape，两者都 resize 到目标
        3. 否则，以 US (fixed) 的形状为准
        """
        mr_shape = mr_data.shape
        us_shape = us_data.shape
        
        if mr_shape != us_shape:
            self.stats['shape_mismatches'] += 1
            logger.info(f"  形状不匹配: MR={mr_shape}, US={us_shape}")
            
            if self.target_shape:
                # 都 resize 到目标形状
                target = self.target_shape
            else:
                # 以 US 为准（US 是 fixed image）
                target = us_shape
            
            logger.info(f"  -> 统一到: {target}")
            
            mr_data = self.resize_volume(mr_data, target, is_label=False)
            us_data = self.resize_volume(us_data, target, is_label=False)
            
            if mr_label is not None:
                mr_label = self.resize_volume(mr_label, target, is_label=True)
            if us_label is not None:
                us_label = self.resize_volume(us_label, target, is_label=True)
        
        return mr_data, us_data, mr_label, us_label
    
    # ============================================
    # 配对处理
    # ============================================
    
    def process_pair(
        self,
        mr_image_path: Union[str, Path],
        us_image_path: Union[str, Path],
        mr_label_path: Optional[Union[str, Path]] = None,
        us_label_path: Optional[Union[str, Path]] = None,
        case_id: Optional[str] = None
    ) -> Dict:
        """
        处理单个 MR-US 配对
        
        Returns:
            包含处理后数据的字典，或错误信息
        """
        mr_image_path = Path(mr_image_path)
        us_image_path = Path(us_image_path)
        case_id = case_id or mr_image_path.stem.replace('.nii', '')
        
        logger.info(f"处理配对: {case_id}")
        
        try:
            # 1. 加载数据
            mr_data, mr_affine, _ = load_nifti(mr_image_path)
            us_data, us_affine, _ = load_nifti(us_image_path)
            
            logger.debug(f"  原始 MR: shape={mr_data.shape}, dtype={mr_data.dtype}")
            logger.debug(f"  原始 US: shape={us_data.shape}, dtype={us_data.dtype}")
            
            # 2. 修正维度
            mr_data = self.fix_dimensions(mr_data, "MR")
            us_data = self.fix_dimensions(us_data, "US")
            
            # 3. 加载并处理标签（如果有）
            mr_label = None
            us_label = None
            
            if mr_label_path and Path(mr_label_path).exists():
                mr_label, _, _ = load_nifti(mr_label_path)
                mr_label = self.fix_dimensions(mr_label, "MR_label")
            
            if us_label_path and Path(us_label_path).exists():
                us_label, _, _ = load_nifti(us_label_path)
                us_label = self.fix_dimensions(us_label, "US_label")
            
            # 4. 统一形状
            mr_data, us_data, mr_label, us_label = self.match_pair_shapes(
                mr_data, us_data, mr_label, us_label
            )
            
            # 5. 强度归一化
            if self.normalize:
                mr_data = self.normalize_intensity(mr_data, percentile_low=1, percentile_high=99)
                us_data = self.normalize_intensity(us_data, percentile_low=0.5, percentile_high=99.5)
            
            # 6. 确保标签是二值的
            if mr_label is not None:
                mr_label = (mr_label > 0.5).astype(np.float32)
            if us_label is not None:
                us_label = (us_label > 0.5).astype(np.float32)
            
            self.stats['success'] += 1
            
            logger.info(f"  ✅ 完成: 输出形状 = {mr_data.shape}")
            
            return {
                'case_id': case_id,
                'mr_image': mr_data,
                'us_image': us_data,
                'mr_label': mr_label,
                'us_label': us_label,
                'mr_affine': mr_affine,
                'us_affine': us_affine,
                'shape': mr_data.shape,
                'success': True
            }
            
        except Exception as e:
            self.stats['failed'] += 1
            logger.error(f"  ❌ 失败: {e}")
            return {
                'case_id': case_id,
                'success': False,
                'error': str(e)
            }
    
    # ============================================
    # 批量处理
    # ============================================
    
    def process_split(
        self,
        split: str = 'train',
        save_output: bool = True,
        max_cases: Optional[int] = None
    ) -> List[Dict]:
        """
        处理整个 split 的数据
        
        Args:
            split: 'train' 或 'val'
            save_output: 是否保存处理后的数据
            max_cases: 最大处理数量（用于测试）
        """
        split_dir = PATHS.uregpro_output_dir / split
        
        if not split_dir.exists():
            logger.error(f"❌ 目录不存在: {split_dir}")
            return []
        
        # 获取文件列表
        mr_images_dir = split_dir / UREGPRO.mr_images
        us_images_dir = split_dir / UREGPRO.us_images
        mr_labels_dir = split_dir / UREGPRO.mr_labels
        us_labels_dir = split_dir / UREGPRO.us_labels
        
        if not mr_images_dir.exists() or not us_images_dir.exists():
            logger.error(f"❌ 图像目录不存在")
            return []
        
        mr_files = sorted(mr_images_dir.glob('*.nii.gz'))
        
        if max_cases:
            mr_files = mr_files[:max_cases]
        
        logger.info(f"{'='*60}")
        logger.info(f"🚀 处理 μ-RegPro {split}: {len(mr_files)} 个病例")
        logger.info(f"{'='*60}")
        
        # 创建输出目录
        if save_output:
            output_split_dir = self.output_dir / split
            output_split_dir.mkdir(parents=True, exist_ok=True)
        
        results = []
        
        for mr_path in tqdm(mr_files, desc=f"处理 {split}"):
            case_name = mr_path.stem.replace('.nii', '')
            
            # 构建对应的文件路径
            us_path = us_images_dir / mr_path.name
            mr_label_path = mr_labels_dir / mr_path.name
            us_label_path = us_labels_dir / mr_path.name
            
            # 检查 US 图像是否存在
            if not us_path.exists():
                logger.warning(f"⚠️ 缺少 US 图像: {us_path.name}")
                continue
            
            self.stats['total_pairs'] += 1
            
            # 处理配对
            result = self.process_pair(
                mr_image_path=mr_path,
                us_image_path=us_path,
                mr_label_path=mr_label_path if mr_label_path.exists() else None,
                us_label_path=us_label_path if us_label_path.exists() else None,
                case_id=case_name
            )
            
            results.append(result)
            
            # 保存处理后的数据
            if save_output and result['success']:
                self._save_processed_pair(result, output_split_dir)
        
        return results
    
    def _save_processed_pair(self, result: Dict, output_dir: Path):
        """保存处理后的配对数据"""
        case_dir = output_dir / result['case_id']
        case_dir.mkdir(parents=True, exist_ok=True)
        
        # 使用统一的 affine (单位矩阵 + spacing)
        affine = np.diag([*self.target_spacing, 1.0])
        
        # 保存为标准格式 (与 TCIA 兼容)
        # moving = MR, fixed = US (配准惯例)
        save_nifti(result['mr_image'], affine, case_dir / 'moving.nii.gz')
        save_nifti(result['us_image'], affine, case_dir / 'fixed.nii.gz')
        
        if result['mr_label'] is not None:
            save_nifti(result['mr_label'], affine, case_dir / 'moving_label.nii.gz')
        if result['us_label'] is not None:
            save_nifti(result['us_label'], affine, case_dir / 'fixed_label.nii.gz')
    
    def process_all(self, save_output: bool = True, max_cases: Optional[int] = None) -> Dict:
        """
        处理所有 splits
        """
        all_results = {}
        
        for split in UREGPRO.splits:
            results = self.process_split(split, save_output, max_cases)
            all_results[split] = results
        
        # 打印统计
        self.print_stats()
        
        return all_results
    
    def print_stats(self):
        """打印处理统计信息"""
        logger.info("")
        logger.info("=" * 60)
        logger.info("📊 μ-RegPro 预处理统计")
        logger.info("=" * 60)
        logger.info(f"  总配对数: {self.stats['total_pairs']}")
        logger.info(f"  成功: {self.stats['success']}")
        logger.info(f"  失败: {self.stats['failed']}")
        logger.info(f"  形状不匹配: {self.stats['shape_mismatches']}")
        logger.info(f"  维度修正: {self.stats['squeezed']}")
        logger.info(f"  重采样: {self.stats['resized']}")
        logger.info("=" * 60)


# ============================================
# 数据分析工具
# ============================================

class URegProAnalyzer:
    """分析 μ-RegPro 数据集的形状和统计信息"""
    
    @staticmethod
    def analyze_split(split: str = 'train') -> Dict:
        """分析指定 split 的数据"""
        split_dir = PATHS.uregpro_output_dir / split
        
        if not split_dir.exists():
            return {'error': f'目录不存在: {split_dir}'}
        
        results = {
            'split': split,
            'mr_shapes': [],
            'us_shapes': [],
            'mr_dtypes': [],
            'us_dtypes': [],
            'shape_mismatches': [],
            'dimension_issues': [],
        }
        
        mr_dir = split_dir / UREGPRO.mr_images
        us_dir = split_dir / UREGPRO.us_images
        
        if not mr_dir.exists():
            return {'error': f'MR目录不存在: {mr_dir}'}
        
        mr_files = sorted(mr_dir.glob('*.nii.gz'))
        
        print(f"\n📊 分析 μ-RegPro {split}: {len(mr_files)} 个文件")
        print("-" * 50)
        
        for mr_path in tqdm(mr_files, desc="分析中"):
            case_name = mr_path.stem.replace('.nii', '')
            us_path = us_dir / mr_path.name
            
            try:
                mr_data, _, _ = load_nifti(mr_path)
                results['mr_shapes'].append(mr_data.shape)
                results['mr_dtypes'].append(str(mr_data.dtype))
                
                if mr_data.ndim != 3:
                    results['dimension_issues'].append({
                        'case': case_name,
                        'type': 'mr',
                        'ndim': mr_data.ndim,
                        'shape': mr_data.shape
                    })
                
                if us_path.exists():
                    us_data, _, _ = load_nifti(us_path)
                    results['us_shapes'].append(us_data.shape)
                    results['us_dtypes'].append(str(us_data.dtype))
                    
                    if us_data.ndim != 3:
                        results['dimension_issues'].append({
                            'case': case_name,
                            'type': 'us',
                            'ndim': us_data.ndim,
                            'shape': us_data.shape
                        })
                    
                    # 检查形状匹配（只比较前3个维度）
                    mr_3d = mr_data.shape[:3] if mr_data.ndim >= 3 else mr_data.shape
                    us_3d = us_data.shape[:3] if us_data.ndim >= 3 else us_data.shape
                    
                    if mr_3d != us_3d:
                        results['shape_mismatches'].append({
                            'case': case_name,
                            'mr_shape': mr_data.shape,
                            'us_shape': us_data.shape
                        })
                        
            except Exception as e:
                print(f"  ⚠️ {case_name}: {e}")
        
        # 统计
        unique_mr_shapes = list(set(results['mr_shapes']))
        unique_us_shapes = list(set(results['us_shapes']))
        
        print(f"\n📋 分析结果:")
        print(f"  MR 独特形状: {len(unique_mr_shapes)}")
        for s in unique_mr_shapes[:5]:
            count = results['mr_shapes'].count(s)
            print(f"    {s}: {count} 个")
        
        print(f"  US 独特形状: {len(unique_us_shapes)}")
        for s in unique_us_shapes[:5]:
            count = results['us_shapes'].count(s)
            print(f"    {s}: {count} 个")
        
        print(f"  形状不匹配: {len(results['shape_mismatches'])} 对")
        print(f"  维度问题: {len(results['dimension_issues'])} 个")
        
        if results['dimension_issues']:
            print(f"\n  ⚠️ 维度问题详情:")
            for issue in results['dimension_issues'][:5]:
                print(f"    {issue['case']} ({issue['type']}): ndim={issue['ndim']}, shape={issue['shape']}")
        
        return results


# ============================================
# 便捷函数
# ============================================

def analyze_uregpro():
    """分析 μ-RegPro 数据集"""
    analyzer = URegProAnalyzer()
    
    for split in UREGPRO.splits:
        analyzer.analyze_split(split)


def preprocess_uregpro(
    target_shape: Tuple[int, int, int] = (128, 128, 64),
    max_cases: Optional[int] = None,
    save_output: bool = True
) -> Dict:
    """
    预处理 μ-RegPro 数据集
    
    Args:
        target_shape: 目标输出形状
        max_cases: 最大处理数量（用于测试）
        save_output: 是否保存处理后的数据
    
    Returns:
        处理结果统计
    """
    preprocessor = URegProPreprocessor(target_shape=target_shape)
    results = preprocessor.process_all(save_output=save_output, max_cases=max_cases)
    
    return {
        'stats': preprocessor.stats,
        'results': results
    }


# ============================================
# 测试
# ============================================

if __name__ == '__main__':
    print("🧪 μ-RegPro 预处理测试")
    print("=" * 60)
    
    # 1. 先分析数据
    print("\n📊 步骤1: 分析原始数据...")
    analyze_uregpro()
    
    # 2. 询问是否预处理
    response = input("\n是否开始预处理? (输入数量或 'all'): ")
    
    if response:
        max_cases = None if response.lower() == 'all' else int(response)
        
        print(f"\n🚀 步骤2: 开始预处理...")
        results = preprocess_uregpro(
            target_shape=(128, 128, 64),
            max_cases=max_cases,
            save_output=True
        )
        
        print("\n✅ 预处理完成!")
        print(f"处理后数据保存在: {PATHS.raw_images_dir / 'uRegPro_processed'}")