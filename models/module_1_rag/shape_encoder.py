"""
shape_encoder.py
================
使用 Med3D ResNet 提取 3D Mask 的形状特征
"""

import os
import sys
from pathlib import Path
from typing import Union, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.utils import setup_logger, load_nifti, get_device

logger = setup_logger('ShapeEncoder')


# ============================================
# 简化版 3D ResNet (不依赖外部 Med3D 权重)
# ============================================
class BasicBlock3D(nn.Module):
    """3D 基础残差块"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet3D(nn.Module):
    """
    3D ResNet for Shape Encoding

    输入: (B, 1, D, H, W) - 3D Mask
    输出: (B, feature_dim) - 形状特征向量
    """

    def __init__(self,
                 block=BasicBlock3D,
                 layers=[1, 1, 1, 1],  # ResNet-10 配置
                 in_channels: int = 1,
                 feature_dim: int = 512):
        super().__init__()

        self.in_planes = 64

        # Stem
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7,
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # ResNet layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Global pooling and projection
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, feature_dim)

        # 初始化权重
        self._initialize_weights()

        logger.info(f"✅ ResNet3D 初始化完成: feature_dim={feature_dim}")

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: (B, 1, D, H, W) 3D mask volume
        Returns:
            features: (B, feature_dim) shape embedding
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        # L2 归一化
        x = F.normalize(x, p=2, dim=1)

        return x


class ShapeEncoder:
    """
    形状编码器封装类

    使用方法:
        encoder = ShapeEncoder(feature_dim=512)
        embedding = encoder.encode(mask_path)  # 返回 (512,) 的 numpy 数组
    """

    def __init__(self,
                 feature_dim: int = 512,
                 target_size: tuple = (64, 64, 64),
                 device: Optional[str] = None):
        """
        Args:
            feature_dim: 输出特征维度
            target_size: 统一的输入尺寸 (D, H, W)
            device: 计算设备
        """
        self.feature_dim = feature_dim
        self.target_size = target_size
        self.device = torch.device(device) if device else get_device()

        # 初始化模型
        self.model = ResNet3D(feature_dim=feature_dim)
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"🚀 ShapeEncoder 初始化: device={self.device}, target_size={target_size}")

    def preprocess(self, mask: np.ndarray) -> torch.Tensor:
        """
        预处理 3D Mask

        Args:
            mask: 原始 3D mask (D, H, W)
        Returns:
            tensor: (1, 1, D', H', W') 归一化后的 tensor
        """
        # 二值化
        mask = (mask > 0).astype(np.float32)

        # 转为 tensor
        mask_tensor = torch.from_numpy(mask).float()

        # 添加 batch 和 channel 维度
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)

        # Resize 到目标尺寸
        mask_tensor = F.interpolate(
            mask_tensor,
            size=self.target_size,
            mode='trilinear',
            align_corners=False
        )

        return mask_tensor

    @torch.no_grad()
    def encode(self, mask_or_path: Union[str, Path, np.ndarray]) -> np.ndarray:
        """
        编码 3D Mask 为形状特征向量

        Args:
            mask_or_path: NIfTI 文件路径或 numpy 数组
        Returns:
            embedding: (feature_dim,) 形状特征向量
        """
        # 加载 mask
        if isinstance(mask_or_path, (str, Path)):
            logger.info(f"📂 加载 Mask: {mask_or_path}")
            mask, _, _ = load_nifti(mask_or_path)
        else:
            mask = mask_or_path

        # 预处理
        mask_tensor = self.preprocess(mask)
        mask_tensor = mask_tensor.to(self.device)

        # 提取特征
        embedding = self.model(mask_tensor)
        embedding = embedding.cpu().numpy().squeeze()

        logger.info(f"✅ 形状特征提取完成: shape={embedding.shape}, norm={np.linalg.norm(embedding):.4f}")

        return embedding

    @torch.no_grad()
    def encode_batch(self, mask_list: list) -> np.ndarray:
        """
        批量编码多个 Mask

        Args:
            mask_list: Mask 路径或数组列表
        Returns:
            embeddings: (N, feature_dim) 特征矩阵
        """
        embeddings = []

        for i, mask in enumerate(mask_list):
            logger.info(f"📊 编码进度: {i+1}/{len(mask_list)}")
            emb = self.encode(mask)
            embeddings.append(emb)

        return np.stack(embeddings, axis=0)


# ============================================
# 测试代码
# ============================================
if __name__ == '__main__':
    # 创建随机测试数据
    logger.info("🧪 开始测试 ShapeEncoder...")

    # 模拟一个 3D 前列腺 mask
    fake_mask = np.zeros((128, 128, 128), dtype=np.float32)
    # 创建一个椭球体
    center = (64, 64, 64)
    for i in range(128):
        for j in range(128):
            for k in range(128):
                if ((i-center[0])/30)**2 + ((j-center[1])/25)**2 + ((k-center[2])/20)**2 <= 1:
                    fake_mask[i, j, k] = 1.0

    logger.info(f"📊 测试 Mask: shape={fake_mask.shape}, volume={fake_mask.sum()}")

    # 初始化编码器
    encoder = ShapeEncoder(feature_dim=512)

    # 编码
    embedding = encoder.encode(fake_mask)

    logger.info(f"✅ 测试完成!")
    logger.info(f"   - Embedding shape: {embedding.shape}")
    logger.info(f"   - Embedding norm: {np.linalg.norm(embedding):.4f}")
    logger.info(f"   - Embedding range: [{embedding.min():.4f}, {embedding.max():.4f}]")
