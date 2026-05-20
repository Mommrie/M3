"""
backbone.py
===========
3D CNN 特征提取器 —— Module 2 的共享 Backbone。

设计目标：
  - 轻量级，便于在 65-case μ-RegPro 上从头训练
  - 输出 1/4 分辨率特征图（保留足够空间细节用于精细 landmark 定位）
  - 支持未来替换为 SAM-Med3D / UniverSeg（接口兼容）

输入输出：
  Input:  (B, in_channels, 128, 128, 64)   [in_channels=1 或 13 with MIND-SSC]
  Output: feature map (B, feat_dim, 32, 32, 16)   [1/4 scale]
          可选：多尺度 feature list [(B, 32, 64, 64, 32),
                                      (B, 64, 32, 32, 16)]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────
# 基础模块
# ──────────────────────────────────────────────────────────────────

class ConvBnReLU(nn.Module):
    """3D Conv-BN-ReLU 基础块"""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock3D(nn.Module):
    """3D 残差块（无下采样）"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvBnReLU(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        return self.act(out + residual)


class DownBlock(nn.Module):
    """下采样块：stride-2 Conv + ResBlock"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = ConvBnReLU(in_ch, out_ch, stride=2)
        self.res  = ResBlock3D(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


# ──────────────────────────────────────────────────────────────────
# 主 Backbone
# ──────────────────────────────────────────────────────────────────

class ConvBackbone3D(nn.Module):
    """
    轻量级 3D CNN Backbone

    网络结构：
        Input   (B, 1, 128, 128, 64)
        Stage 0  Conv+BN+ReLU             → (B, 16, 128, 128, 64)
        Stage 1  DownBlock(16→32,  /2)    → (B, 32,  64,  64, 32)  ← skip1
        Stage 2  DownBlock(32→64,  /2)    → (B, 64,  32,  32, 16)  ← output

    输出：
        single=True  (default): 仅返回最深特征图  (B, 64, 32, 32, 16)
        single=False           : 返回 [skip1, out]

    参数量约 450K，适合小样本从头训练。
    """

    # 图像空间大小 → 特征图大小（1/4）
    INPUT_SIZE  = (128, 128, 64)
    FEAT_SIZE   = (32, 32, 16)
    FEAT_DIM    = 64

    def __init__(self, in_channels: int = 1,
                 base_channels: int = 16,
                 feat_dim: int = 64,
                 return_multiscale: bool = False):
        """
        Args:
            in_channels      : 输入通道数（灰度图=1）
            base_channels    : Stage 0 输出通道数
            feat_dim         : 最终特征维度（Stage 2 输出）
            return_multiscale: True → forward 返回 [skip1, out]
        """
        super().__init__()
        self.return_multiscale = return_multiscale

        c0 = base_channels        # 16
        c1 = base_channels * 2   # 32
        c2 = feat_dim             # 64

        self.stage0 = ConvBnReLU(in_channels, c0)
        self.stage1 = DownBlock(c0, c1)   # /2 → (B, 32, 64, 64, 32)
        self.stage2 = DownBlock(c1, c2)   # /2 → (B, 64, 32, 32, 16)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='leaky_relu')
            elif isinstance(m, nn.InstanceNorm3d) and m.affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 1, 128, 128, 64)

        Returns:
            single=True : (B, 64, 32, 32, 16)
            single=False: [(B, 32, 64, 64, 32), (B, 64, 32, 32, 16)]
        """
        x    = self.stage0(x)
        skip = self.stage1(x)   # (B, 32, 64, 64, 32)
        out  = self.stage2(skip) # (B, 64, 32, 32, 16)

        if self.return_multiscale:
            return [skip, out]
        return out


# ──────────────────────────────────────────────────────────────────
# 工厂函数
# ──────────────────────────────────────────────────────────────────

def build_backbone(name: str = 'conv3d', **kwargs) -> nn.Module:
    """
    Backbone 工厂，便于后续扩展（SAM-Med3D、UniverSeg 等）。

    Args:
        name: 'conv3d' (default) | 'conv3d_large'
        **kwargs: 传给 ConvBackbone3D 的额外参数（如 feat_dim, return_multiscale）
    """
    # 默认值（可被 kwargs 覆盖）
    defaults = {'conv3d': dict(in_channels=1, base_channels=16, feat_dim=64),
                'conv3d_large': dict(in_channels=1, base_channels=32, feat_dim=128)}

    if name == 'dinov2':
        dino_params = {'in_channels': 64, 'feat_dim': 64}
        dino_params.update(kwargs)
        return DINOv2Backbone3D(**dino_params)

    if name == 'dinov2_concat':
        concat_params = {'in_channels': kwargs.get('in_channels', 1),
                         'feat_dim': kwargs.get('feat_dim', 64),
                         'base_channels': kwargs.get('base_channels', 16)}
        return DINOv2FusionBackbone(**concat_params)

    if name not in defaults:
        raise ValueError(f"未知 backbone: {name}. 可选: conv3d, conv3d_large")

    params = {**defaults[name], **kwargs}  # kwargs 中的参数优先
    return ConvBackbone3D(**params)


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

class DINOv2Backbone3D(nn.Module):
    """
    DINOv2 precomputed feature backbone with lightweight 3D refiner.

    接收预计算的 DINOv2 PCA 特征 (B, 64, 32, 32, 64)，通过 3D 卷积
    建立切片间空间关系，并将深度从 64 压缩到 16（匹配 Conv3D backbone 输出）。

    Input:  (B, 64, 32, 32, 64) — precomputed DINOv2 features
    Output: (B, feat_dim, 32, 32, 16)

    参数量约 50K，适合 65-case 小样本训练。
    """

    INPUT_SIZE = (32, 32, 64)   # DINOv2 feature spatial size
    FEAT_SIZE  = (32, 32, 16)   # output matches Conv3D backbone
    FEAT_DIM   = 64

    def __init__(self, in_channels: int = 64, feat_dim: int = 64):
        super().__init__()
        # Depth compression: 64 → 32 → 16 (only compress D-axis)
        self.depth_compress = nn.Sequential(
            nn.Conv3d(in_channels, feat_dim, kernel_size=(1, 1, 4), stride=(1, 1, 2),
                      padding=(0, 0, 1), bias=False),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(feat_dim, feat_dim, kernel_size=(1, 1, 4), stride=(1, 1, 2),
                      padding=(0, 0, 1), bias=False),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # 3D spatial refinement (cross-slice context)
        self.spatial_refine = ResBlock3D(feat_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='leaky_relu')
            elif isinstance(m, nn.InstanceNorm3d) and m.affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 64, 32, 32, 64) precomputed DINOv2 features
        Returns:
            (B, 64, 32, 32, 16)
        """
        x = self.depth_compress(x)   # (B, 64, 32, 32, 16)
        x = self.spatial_refine(x)   # (B, 64, 32, 32, 16)
        return x


class DINOv2FusionBackbone(nn.Module):
    """
    Dual-path backbone: Conv3d (cross-modal) + DINOv2 (semantic prior), fused via 1x1 conv.

    Input:  x_image (B, in_channels, 128, 128, 64) — raw/MIND images
            x_dino  (B, 64, 32, 32, 64) — precomputed DINOv2 features
    Output: (B, feat_dim, 32, 32, 16) — fused features

    Params: Conv3d (~450K) + DINOv2 refiner (~50K) + fusion (~8.4K) ≈ 508K
    """

    INPUT_SIZE = (128, 128, 64)
    FEAT_SIZE  = (32, 32, 16)
    FEAT_DIM   = 64

    def __init__(self, in_channels: int = 1, feat_dim: int = 64,
                 base_channels: int = 16):
        super().__init__()
        self.conv_backbone = ConvBackbone3D(
            in_channels=in_channels, base_channels=base_channels,
            feat_dim=feat_dim, return_multiscale=False)
        self.dino_backbone = DINOv2Backbone3D(in_channels=64, feat_dim=feat_dim)
        self.fusion = nn.Sequential(
            nn.Conv3d(feat_dim * 2, feat_dim, kernel_size=1, bias=False),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self._init_fusion_weights()

    def _init_fusion_weights(self):
        for m in self.fusion.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='leaky_relu')
            elif isinstance(m, nn.InstanceNorm3d) and m.affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x_image: torch.Tensor,
                x_dino: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_image: (B, C_in, 128, 128, 64) raw or MIND-concatenated images
            x_dino:  (B, 64, 32, 32, 64) precomputed DINOv2 features
        Returns:
            (B, feat_dim, 32, 32, 16) fused features
        """
        feat_conv = self.conv_backbone(x_image)  # (B, 64, 32, 32, 16)
        feat_dino = self.dino_backbone(x_dino)   # (B, 64, 32, 32, 16)
        fused = torch.cat([feat_conv, feat_dino], dim=1)  # (B, 128, 32, 32, 16)
        return self.fusion(fused)  # (B, 64, 32, 32, 16)


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backbone = build_backbone('conv3d').to(device)

    # 参数量
    n_params = sum(p.numel() for p in backbone.parameters())
    print(f'参数量: {n_params/1e3:.1f}K')

    # 前向测试
    x = torch.randn(2, 1, 128, 128, 64).to(device)
    feat = backbone(x)
    print(f'输入: {x.shape}')
    print(f'输出: {feat.shape}')  # 期望 (2, 64, 32, 32, 16)

    # DINOv2 backbone 测试
    print('\n--- DINOv2 Backbone ---')
    dino_bb = build_backbone('dinov2').to(device)
    n_dino = sum(p.numel() for p in dino_bb.parameters())
    print(f'DINOv2 参数量: {n_dino/1e3:.1f}K')
    x_dino = torch.randn(2, 64, 32, 32, 64).to(device)
    feat_dino = dino_bb(x_dino)
    print(f'输入: {x_dino.shape}')
    print(f'输出: {feat_dino.shape}')  # 期望 (2, 64, 32, 32, 16)
