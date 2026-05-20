import torch
import torch.nn as nn
from functools import partial
from torch import Tensor
import torch.nn.functional as nnf
from typing import Optional

from timm.models.vision_transformer import VisionTransformer, _cfg
from timm.models.registry import register_model
from timm.models.layers import trunc_normal_, lecun_normal_, to_3tuple


from timm.models.layers import DropPath, to_2tuple
from timm.models.vision_transformer import _load_weights


import math

from collections import namedtuple

# from mamba_ssm.modules.mamba_simple import Mamba
from MambaFFMorph.Mambablock.mamba_simple import Mamba
from mamba_ssm.utils.generation import GenerationMixin
from mamba_ssm.utils.hf import load_config_hf, load_state_dict_hf

# from rope import *
import random
import numpy
from einops import rearrange


try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None




class SingleMambaBlock(nn.Module):
    def __init__(self, dim, H, W, C):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        # self.norm1 = nn.LayerNorm(dim)
        self.block = Mamba(dim, expand=1, d_state=8, bimamba_type='v1',
                           if_devide_out=True, use_norm=True, input_h=H, input_w=W, input_c=C)

    def forward(self, input, alpha=None):
        # input: (B, L, D)
        skip = input
        input = self.norm(input)
        output, outputs = self.block(input, alpha=alpha)
        # output = self.norm1(output)
        return output + skip


class CrossMambaBlock(nn.Module):
    def __init__(self, dim, H, W, C):
        super().__init__()
        self.norm0 = nn.LayerNorm(dim)
        self.norm1 = nn.LayerNorm(dim)
        # self.norm2 = nn.LayerNorm(dim)
        self.block = Mamba(dim, expand=1, d_state=8, bimamba_type='v2',
                           if_devide_out=True, use_norm=True, input_h=H, input_w=W, input_c=C)

    def forward(self, input0, input1, alpha=None):
        # input0: (B, L, D) | input1: (B, L, D)
        skip = input0
        input0 = self.norm0(input0)
        input1 = self.norm1(input1)
        output, outputs = self.block(input0, extra_emb=input1, alpha=alpha)
        # output = self.norm2(output)
        outputs = [output_item + skip for output_item in outputs]

        return output + skip, outputs


class FeatureFusionBlock(nn.Module):
    def __init__(self, dim, H, W, C, depth=1):
        super().__init__()
        self.fixed_mamba_layers = nn.ModuleList([])
        self.moving_mamba_layers = nn.ModuleList([])
        for _ in range(depth):
            self.fixed_mamba_layers.append(SingleMambaBlock(dim, H, W, C))
            self.moving_mamba_layers.append(SingleMambaBlock(dim, H, W, C))
        self.cross_mamba = CrossMambaBlock(dim, H, W, C)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, moving, fixed, alpha=None):
        b, d, h, w, c = moving.shape
        moving = rearrange(moving, 'b d h w c -> b (h w c) d', h=h, w=w, c=c)
        fixed = rearrange(fixed, 'b d h w c -> b (h w c) d', h=h, w=w, c=c)
        for fixed_mamba_layers, moving_mamba_layers in zip(self.fixed_mamba_layers, self.moving_mamba_layers):
            moving = moving_mamba_layers(moving, alpha=alpha)
            fixed = fixed_mamba_layers(fixed, alpha=alpha)

        featurefusion_moving, features_moving = self.cross_mamba(moving, fixed, alpha=alpha)
        featurefusion_fixed, features_fixed = self.cross_mamba(fixed, moving, alpha=alpha)
        features = []
        for fm, ff in zip(features_moving, features_fixed):
            features.append(fm + ff)
        featurefusion_moving = self.out_proj(featurefusion_moving)
        featurefusion_fixed = self.out_proj(featurefusion_fixed)
        features = [self.out_proj(f) for f in features]

        moving = rearrange(moving, 'b (h w c) d -> b d h w c', h=h, w=w, c=c)
        fixed = rearrange(fixed, 'b (h w c) d -> b d h w c', h=h, w=w, c=c)
        output_moving = rearrange(featurefusion_moving, 'b (h w c) d -> b d h w c', h=h, w=w, c=c)
        output_fixed = rearrange(featurefusion_fixed, 'b (h w c) d -> b d h w c', h=h, w=w, c=c)
        outputs = [rearrange(f, 'b (h w c) d -> b d h w c', h=h, w=w, c=c) for f in features]

        return moving, fixed, output_moving, output_fixed, outputs

# 定义测试函数
def test_featurefusionblock():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 设定测试参数
    batch_size = 1
    depth = 32
    height = 32
    width = 32
    dim = 96

    # 创建测试数据
    moving = torch.randn(batch_size, dim, height, width, depth).to(device)
    fixed = torch.randn(batch_size, dim, height, width, depth).to(device)

    # 实例化 FeatureFusionBlock
    model = FeatureFusionBlock(dim=dim, H=height, W=width, C=depth).to(device)

    # alpha
    alpha = torch.ones(6).to(device)

    # 运行前向传播
    moving_out, fixed_out, output, outputs = model(moving, fixed, alpha=alpha)

    # 验证输出的形状是否正确
    assert moving_out.shape == (batch_size, dim, height, width, depth)
    assert fixed_out.shape == (batch_size, dim, height, width, depth)
    assert output.shape == (batch_size, dim, height, width, depth)
    for f in outputs:
        assert f.shape == (batch_size, dim, height, width, depth)

    # 打印输出的形状
    print("Moving output shape:", moving_out.shape)
    print("fixed output shape:", fixed_out.shape)
    print("Output shape:", output.shape)
    print("Outputs shape:", [f.shape for f in outputs])

if __name__ == '__main__':
    test_featurefusionblock()