"""
data/process/extractor.py
=========================
数据集解压工具
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path
from typing import Optional, List, Callable
import logging

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data.process.config import PATHS, TCIA, UREGPRO

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


class DatasetExtractor:
    """数据集解压器"""

    @staticmethod
    def extract_zip(
        zip_path: Path,
        output_dir: Path,
        strip_root: Optional[str] = None,
        file_filter: Optional[Callable[[str], bool]] = None
    ) -> bool:
        """
        解压 ZIP 文件

        Args:
            zip_path: ZIP 文件路径
            output_dir: 输出目录
            strip_root: 要去除的根目录名（如 'dataset/'）
            file_filter: 文件过滤函数

        Returns:
            是否成功
        """
        if not zip_path.exists():
            logger.error(f"ZIP 文件不存在: {zip_path}")
            return False

        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                members = zf.namelist()
                logger.info(f"📦 解压 {zip_path.name}: {len(members)} 个文件")

                for member in members:
                    # 跳过目录条目
                    if member.endswith('/'):
                        continue

                    # 应用过滤器
                    if file_filter and not file_filter(member):
                        continue

                    # 处理路径
                    if strip_root and member.startswith(strip_root):
                        target_path = member[len(strip_root):]
                    else:
                        target_path = member

                    # 跳过空路径
                    if not target_path or target_path == '/':
                        continue

                    # 解压
                    target_full = output_dir / target_path
                    target_full.parent.mkdir(parents=True, exist_ok=True)

                    with zf.open(member) as src, open(target_full, 'wb') as dst:
                        shutil.copyfileobj(src, dst)

                logger.info(f"✅ 解压完成: {output_dir}")
                return True

        except Exception as e:
            logger.error(f"解压失败: {e}")
            return False

    @staticmethod
    def extract_nested_zip(
        outer_zip: Path,
        inner_zip_name: str,
        output_dir: Path,
        inner_root: Optional[str] = None
    ) -> bool:
        """
        解压嵌套的 ZIP（主 ZIP 内的子 ZIP）

        Args:
            outer_zip: 外层 ZIP 路径
            inner_zip_name: 内层 ZIP 名称（如 'train.zip'）
            output_dir: 输出目录
            inner_root: 内层 ZIP 的根目录
        """
        import tempfile

        try:
            with zipfile.ZipFile(outer_zip, 'r') as outer_zf:
                # 查找内层 ZIP
                inner_path = None
                for name in outer_zf.namelist():
                    if name.endswith(inner_zip_name):
                        inner_path = name
                        break

                if not inner_path:
                    logger.error(f"未找到内层 ZIP: {inner_zip_name}")
                    return False

                logger.info(f"📦 提取内层 ZIP: {inner_path}")

                # 解压内层 ZIP 到临时目录
                with tempfile.TemporaryDirectory() as tmpdir:
                    inner_zip_file = Path(tmpdir) / inner_zip_name

                    with outer_zf.open(inner_path) as src, open(inner_zip_file, 'wb') as dst:
                        shutil.copyfileobj(src, dst)

                    # 解压内层 ZIP
                    return DatasetExtractor.extract_zip(
                        inner_zip_file,
                        output_dir,
                        strip_root=inner_root
                    )

        except Exception as e:
            logger.error(f"解压嵌套 ZIP 失败: {e}")
            return False


class TCIAExtractor:
    """TCIA 数据集解压器"""

    def __init__(self, zip_path: Optional[Path] = None, output_dir: Optional[Path] = None):
        self.zip_path = zip_path or PATHS.tcia_zip_path
        self.output_dir = output_dir or PATHS.tcia_output_dir

    def extract(self, force: bool = False) -> bool:
        """
        解压 TCIA 数据集

        结构:
        prostate-mri-us-biopsy-TCIA.zip
        └── dataset/
            ├── train/
            ├── valid/
            └── test/
        """
        # 检查是否已解压
        marker = self.output_dir / '.extracted'
        if marker.exists() and not force:
            logger.info(f"⏭️ TCIA 已解压，跳过 (使用 force=True 强制重新解压)")
            return True

        if not self.zip_path.exists():
            logger.error(f"❌ TCIA ZIP 不存在: {self.zip_path}")
            return False

        logger.info("=" * 50)
        logger.info("📦 解压 TCIA 数据集")
        logger.info("=" * 50)

        # 解压，去除 'dataset/' 前缀
        success = DatasetExtractor.extract_zip(
            self.zip_path,
            self.output_dir,
            strip_root='dataset/'
        )

        if success:
            marker.touch()
            self._print_summary()

        return success

    def _print_summary(self):
        """打印解压后的数据摘要"""
        logger.info("\n📊 TCIA 数据摘要:")

        for split in TCIA.splits:
            split_dir = self.output_dir / split
            if split_dir.exists():
                # 统计文件数
                fixed_images = list((split_dir / TCIA.fixed_images).glob('*.nii.gz'))
                moving_images = list((split_dir / TCIA.moving_images).glob('*.nii.gz'))
                lesions = list((split_dir / TCIA.fixed_lesion).glob('*.nii.gz'))

                logger.info(f"  {split}:")
                logger.info(f"    Fixed (TRUS): {len(fixed_images)} 例")
                logger.info(f"    Moving (MRI): {len(moving_images)} 例")
                logger.info(f"    Lesions: {len(lesions)} 例")


class URegProExtractor:
    """μ-RegPro 数据集解压器"""

    def __init__(self, zip_path: Optional[Path] = None, output_dir: Optional[Path] = None):
        self.zip_path = zip_path or PATHS.uregpro_zip_path
        self.output_dir = output_dir or PATHS.uregpro_output_dir

    def extract(self, force: bool = False) -> bool:
        """
        解压 μ-RegPro 数据集
    
        结构（嵌套 ZIP）:
        μ-RegPro.zip
        └── RegPro/
            ├── train.zip → train/
            └── val.zip   → val/
        """
        marker = self.output_dir / '.extracted'
        if marker.exists() and not force:
            logger.info(f"⏭️ μ-RegPro 已解压，跳过")
            return True
    
        if not self.zip_path.exists():
            logger.error(f"❌ μ-RegPro ZIP 不存在: {self.zip_path}")
            return False
    
        logger.info("=" * 50)
        logger.info("📦 解压 μ-RegPro 数据集")
        logger.info("=" * 50)
    
        success = True
        for inner_zip, split in zip(UREGPRO.inner_zips, UREGPRO.splits):
            logger.info(f"\n📂 处理 {split}...")
        
            # ✅ 修复：输出到 split 子目录
            split_output_dir = self.output_dir / split
            split_output_dir.mkdir(parents=True, exist_ok=True)
        
            # 解压内层 ZIP 到对应的 split 目录
            result = DatasetExtractor.extract_nested_zip(
                self.zip_path,
                inner_zip,
                split_output_dir,      # ✅ 改为 split 子目录
                inner_root=f"{split}/" # 去除内部的 train/ 或 val/ 前缀
            )
        
            if not result:
                logger.info(f"  尝试替代解压方式...")
                result = self._extract_alternative(split)
        
            success = success and result
    
        if success:
            marker.touch()
            self._print_summary()
    
        return success

    def _extract_alternative(self, split: str) -> bool:
        """替代解压方式：先完全解压外层"""
        import tempfile
    
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir = Path(tmpdir)
            
                # 解压外层
                DatasetExtractor.extract_zip(self.zip_path, tmpdir)
            
                # 找到内层 ZIP
                inner_zip = tmpdir / UREGPRO.inner_root / f"{split}.zip"
                if not inner_zip.exists():
                    inner_zip = tmpdir / f"{split}.zip"
            
                if inner_zip.exists():
                    # ✅ 修复：输出到 split 子目录
                    split_output_dir = self.output_dir / split
                    return DatasetExtractor.extract_zip(
                        inner_zip,
                        split_output_dir,      # ✅ 改为 split 子目录
                        strip_root=f"{split}/" # 去除内部前缀
                    )
                else:
                    logger.error(f"未找到内层 ZIP: {split}.zip")
                    return False
                
        except Exception as e:
            logger.error(f"替代解压失败: {e}")
            return False

    def _print_summary(self):
        """打印解压后的数据摘要"""
        logger.info("\n📊 μ-RegPro 数据摘要:")

        for split in UREGPRO.splits:
            split_dir = self.output_dir / split
            if split_dir.exists():
                mr_images = list((split_dir / UREGPRO.mr_images).glob('*.nii.gz'))
                us_images = list((split_dir / UREGPRO.us_images).glob('*.nii.gz'))

                logger.info(f"  {split}:")
                logger.info(f"    MR images: {len(mr_images)} 例")
                logger.info(f"    US images: {len(us_images)} 例")


# ============================================
# 便捷函数
# ============================================

def extract_all_datasets(force: bool = False) -> dict:
    """解压所有数据集"""
    results = {}

    # 创建目录
    PATHS.create_all_dirs()

    # TCIA
    tcia = TCIAExtractor()
    results['TCIA'] = tcia.extract(force=force)

    # μ-RegPro
    uregpro = URegProExtractor()
    results['uRegPro'] = uregpro.extract(force=force)

    # 打印结果
    print("\n" + "=" * 50)
    print("📊 解压结果汇总")
    print("=" * 50)
    for name, success in results.items():
        status = "✅ 成功" if success else "❌ 失败"
        print(f"  {name}: {status}")

    return results


# ============================================
# 测试
# ============================================

if __name__ == '__main__':
    from data.process.config import print_config

    print_config()
    print()

    # 检查压缩包
    print("检查压缩包...")
    if PATHS.tcia_zip_path.exists():
        print(f"  ✅ TCIA: {PATHS.tcia_zip_path}")
    else:
        print(f"  ❌ TCIA: {PATHS.tcia_zip_path}")

    if PATHS.uregpro_zip_path.exists():
        print(f"  ✅ μ-RegPro: {PATHS.uregpro_zip_path}")
    else:
        print(f"  ❌ μ-RegPro: {PATHS.uregpro_zip_path}")

    # 询问是否解压
    response = input("\n是否开始解压? (y/n): ")
    if response.lower() == 'y':
        extract_all_datasets()
