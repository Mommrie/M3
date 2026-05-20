"""
data/process
============
数据处理模块

功能：
1. 数据集解压 (extractor)
2. 预处理 (preprocessing)
3. RAG 知识库构建 (rag_builder)

使用示例：
---------
# 解压数据集
from data.process import extract_all_datasets
extract_all_datasets()

# 构建 RAG 知识库
from data.process import build_rag_from_tcia
build_rag_from_tcia(max_cases=10)

# 或者分步操作
from data.process import scan_tcia_cases, RAGKnowledgeBaseBuilder
cases = scan_tcia_cases(splits=['train'])
builder = RAGKnowledgeBaseBuilder()
builder.build(cases)
"""

# ============================================
# 配置
# ============================================
from .config import (
    # 路径配置
    PROJECT_ROOT,
    DATA_ROOT,
    PATHS,
    PathConfig,
    
    # 数据集结构
    TCIA,
    UREGPRO,
    TCIAStructure,
    URegProStructure,
    
    # 处理配置
    PREPROCESS,
    RAG_BUILD,
    PreprocessConfig,
    RAGBuildConfig,
    
    # 工具函数
    print_config,
)

# ============================================
# 解压工具
# ============================================
from .extractor import (
    DatasetExtractor,
    TCIAExtractor,
    URegProExtractor,
    extract_all_datasets,
)

# ============================================
# 预处理
# ============================================
from .preprocessing import (
    NIfTIAnalyzer,
    ImagePreprocessor,
)

from .uregpro_preprocessor import (
    URegProPreprocessor,
    URegProAnalyzer,
    analyze_uregpro,
    preprocess_uregpro,
)
# ============================================
# RAG 构建
# ============================================
from .rag_builder import (
    scan_tcia_cases,
    RAGKnowledgeBaseBuilder,
    build_rag_from_tcia,
)

# ============================================
# 版本和元信息
# ============================================
__version__ = '1.0.0'
__author__ = 'Your Name'

__all__ = [
    # 配置
    'PROJECT_ROOT',
    'DATA_ROOT',
    'PATHS',
    'PathConfig',
    'TCIA',
    'UREGPRO',
    'TCIAStructure',
    'URegProStructure',
    'PREPROCESS',
    'RAG_BUILD',
    'PreprocessConfig',
    'RAGBuildConfig',
    'print_config',
    
    # 解压
    'DatasetExtractor',
    'TCIAExtractor',
    'URegProExtractor',
    'extract_all_datasets',
    
    # 预处理
    'NIfTIAnalyzer',
    'ImagePreprocessor',

    # μ-RegPro 预处理
    'URegProPreprocessor',
    'URegProAnalyzer',
    'analyze_uregpro',
    'preprocess_uregpro',
    
    # RAG 构建
    'scan_tcia_cases',
    'RAGKnowledgeBaseBuilder',
    'build_rag_from_tcia',
]


# ============================================
# 快捷函数
# ============================================
def setup_data_pipeline(force_extract: bool = False) -> dict:
    """
    一键设置数据处理 Pipeline
    
    Args:
        force_extract: 是否强制重新解压
        
    Returns:
        状态字典
    """
    results = {
        'directories_created': False,
        'tcia_extracted': False,
        'uregpro_extracted': False,
    }
    
    # 1. 创建目录
    PATHS.create_all_dirs()
    results['directories_created'] = True
    
    # 2. 解压数据集
    extraction_results = extract_all_datasets(force=force_extract)
    results['tcia_extracted'] = extraction_results.get('TCIA', False)
    results['uregpro_extracted'] = extraction_results.get('uRegPro', False)
    
    return results


def quick_build_rag(max_cases: int = None, splits: list = None) -> dict:
    """
    快速构建 RAG 知识库
    
    Args:
        max_cases: 最大处理数量 (None=全部)
        splits: 使用的数据 splits (默认 ['train', 'valid'])
        
    Returns:
        构建结果
    """
    # 确保数据已解压
    if not PATHS.tcia_output_dir.exists():
        print("⚠️ TCIA 数据未解压，正在解压...")
        TCIAExtractor().extract()
    
    # 构建 RAG
    return build_rag_from_tcia(max_cases=max_cases, splits=splits)


# ============================================
# 模块加载时的检查
# ============================================
def _check_dependencies():
    """检查必要依赖"""
    missing = []
    
    try:
        import nibabel
    except ImportError:
        missing.append('nibabel')
    
    try:
        import numpy
    except ImportError:
        missing.append('numpy')
    
    try:
        import scipy
    except ImportError:
        missing.append('scipy')
    
    if missing:
        import warnings
        warnings.warn(
            f"缺少依赖: {', '.join(missing)}。"
            f"请运行: pip install {' '.join(missing)}"
        )

# 执行检查（可选，取消注释启用）
# _check_dependencies()