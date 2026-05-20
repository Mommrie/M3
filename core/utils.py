"""
core/utils.py
通用工具函数
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Union, Dict, Any, Optional

import numpy as np
import nibabel as nib
import torch

# ============================================
# 日志配置
# ============================================
def setup_logger(name: str, log_file: Optional[str] = None, level=logging.INFO):
    """配置并返回一个 logger"""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    # 格式化
    formatter = logging.Formatter(
        '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 控制台输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

# ============================================
# NIfTI 文件 I/O
# ============================================
def load_nifti(path: Union[str, Path]) -> tuple:
    """
    加载 NIfTI 文件

    Returns:
        data: numpy array
        affine: 4x4 仿射矩阵
        header: NIfTI header
    """
    img = nib.load(str(path))
    data = img.get_fdata()
    affine = img.affine
    header = img.header
    return data, affine, header

def save_nifti(data: np.ndarray, affine: np.ndarray, path: Union[str, Path], header=None):
    """保存为 NIfTI 文件"""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if header is not None:
        img = nib.Nifti1Image(data, affine, header)
    else:
        img = nib.Nifti1Image(data, affine)

    nib.save(img, str(path))

# ============================================
# JSON I/O
# ============================================
def save_json(data: Dict[str, Any], path: Union[str, Path]):
    """保存 JSON 文件"""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # 处理 numpy 类型
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return obj

    with open(path, 'w') as f:
        json.dump(data, f, default=convert, indent=2)

def load_json(path: Union[str, Path]) -> Dict[str, Any]:
    """加载 JSON 文件"""
    with open(path, 'r') as f:
        return json.load(f)

# ============================================
# 其他工具
# ============================================
def get_device():
    """获取可用设备"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')

def ensure_dir(path: Union[str, Path]):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)
    return Path(path)
