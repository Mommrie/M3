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

from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.utils.generation import GenerationMixin
from mamba_ssm.utils.hf import load_config_hf, load_state_dict_hf

import MambaFFMorph.utils.configs_MambaFFMorph as configs

# from rope import *
import random
import numpy
from einops import rearrange
from MambaFFMorph.Models.basic_Mamba import FeatureFusionBlock, SingleMambaBlock, CrossMambaBlock

from MambaFFMorph.utils.distributions import Dirichlet

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None



class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    Args:
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size=4, in_chans=1, embed_dim=96, norm_layer=None):
        super().__init__()
        patch_size = to_3tuple(patch_size)
        # print('patch_size:', patch_size) # (4, 4, 4)
        self.patch_size = patch_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """Forward function."""
        # padding
        _, _, H, W, C = x.size()
        if W % self.patch_size[1] != 0:
            x = nnf.pad(x, (0, self.patch_size[1] - W % self.patch_size[1]))
        if H % self.patch_size[0] != 0:
            x = nnf.pad(x, (0, 0, 0, self.patch_size[0] - H % self.patch_size[0]))
        if C % self.patch_size[0] != 0:
            x = nnf.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - C % self.patch_size[0]))

        x = self.proj(x)  # B D Wh Ww Wc
        # print('The shape of x(after patch split):', x.shape)
        if self.norm is not None:
            Wh, Ww, Wc = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2)
            # print('The shape of x(after flatten):', x.shape)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, Wh, Ww, Wc)
            # print('The shape of x(after transpose)', x.shape)

        return x

class PatchMerging(nn.Module):
    r""" Patch Merging Layer.
    Args:
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm, reduce_factor=4):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(8 * dim, (8//reduce_factor) * dim, bias=False)
        self.norm = norm_layer(8 * dim)


    def forward(self, x, H, W, T):
        """
        x: B, H*W*T, C
        """
        x = rearrange(x, "b d h w c -> b (h w c) d", h=H, w=W, c=T)
        B, L, C = x.shape
        assert L == H * W * T, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0 and T % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, T, C)

        # padding
        pad_input = (H % 2 == 1) or (W % 2 == 1) or (T % 2 == 1)
        if pad_input:
            x = nnf.pad(x, (0, 0, 0, W % 2, 0, H % 2, 0, T % 2))

        x0 = x[:, 0::2, 0::2, 0::2, :]  # B H/2 W/2 T/2 C
        x1 = x[:, 1::2, 0::2, 0::2, :]  # B H/2 W/2 T/2 C
        x2 = x[:, 0::2, 1::2, 0::2, :]  # B H/2 W/2 T/2 C
        x3 = x[:, 0::2, 0::2, 1::2, :]  # B H/2 W/2 T/2 C
        x4 = x[:, 1::2, 1::2, 0::2, :]  # B H/2 W/2 T/2 C
        x5 = x[:, 0::2, 1::2, 1::2, :]  # B H/2 W/2 T/2 C
        x6 = x[:, 1::2, 0::2, 1::2, :]  # B H/2 W/2 T/2 C
        x7 = x[:, 1::2, 1::2, 1::2, :]  # B H/2 W/2 T/2 C
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)  # B H/2 W/2 T/2 8*C
        x = x.view(B, -1, 8 * C)  # B H/2*W/2*T/2 8*C

        x = self.norm(x)
        x = self.reduction(x)

        x = rearrange(x, "b (h w c) d -> b d h w c", h=H//2, w=W//2, c=T//2)

        return x



class Encoder(nn.Module):
    def __init__(self,
                 config,
                 prior,
                 mc_draws=10,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 pat_merg_rf=4,):
        super(Encoder, self).__init__()

        self.embed_dim = config.embed_dim
        self.patch_norm = patch_norm
        self.patch_size = config.patch_size
        self.in_chans = config.in_chans
        self.img_H_size = config.img_H_size
        self.img_W_size = config.img_W_size
        self.img_C_size = config.img_C_size
        self.pat_merg_rf = pat_merg_rf

        # 确保先验参数全为正数
        assert all(prior > 0), "all prior parameters must be positive"
        self.num_voters = len(prior)
        self.prior = prior
        self.mc_draws = mc_draws

        # 后验分布初始化
        post = torch.rand(self.num_voters) * 2 + 1e-9  # 每个元素都是在 (0, 2) 区间内的一个随机数，并且所有元素都比 0 稍大一点点
        self.post = torch.nn.Parameter(torch.log(post), requires_grad=True)  # 对post使用 log ，并将其设置为可训练参数
        self.distribution = Dirichlet(self.post, mc_draws)

        self.patch_embed = PatchEmbed(patch_size=self.patch_size, in_chans=self.in_chans, embed_dim=self.embed_dim,
                                      norm_layer=norm_layer if self.patch_norm else None)
        self.patch_merger_1 = PatchMerging(dim=96, norm_layer=norm_layer, reduce_factor=self.pat_merg_rf)
        self.patch_merger_2 = PatchMerging(dim=192, norm_layer=norm_layer, reduce_factor=self.pat_merg_rf)
        self.patch_merger_3 = PatchMerging(dim=384, norm_layer=norm_layer, reduce_factor=self.pat_merg_rf)

        self.FeatureFusion_1 = FeatureFusionBlock(dim=self.embed_dim, H=self.img_H_size // self.patch_size,
                                                  W=self.img_W_size // self.patch_size,
                                                  C=self.img_C_size // self.patch_size)
        self.FeatureFusion_2 = FeatureFusionBlock(dim=192, H=20, W=24, C=20)
        self.FeatureFusion_3 = FeatureFusionBlock(dim=384, H=10, W=12, C=10)
        self.FeatureFusion_4 = FeatureFusionBlock(dim=768, H=5, W=6, C=5)

    def forward(self, moving, fixed):
        moving = self.patch_embed(moving)
        fixed = self.patch_embed(fixed)
        # print("moving.shape:", moving.shape)
        moving_feature_1, fixed_feature_1, output_moving_1, output_fixed_1, outputs_1 = self.FeatureFusion_1(moving, fixed, self.post)

        moving_feature_1 = self.patch_merger_1(moving_feature_1, 40, 48, 40)
        fixed_feature_1 = self.patch_merger_1(fixed_feature_1, 40, 48, 40)

        # print("moving_feature_1:",moving_feature_1.shape)


        moving_feature_2, fixed_feature_2, output_moving_2, output_fixed_2, outputs_2 = self.FeatureFusion_2(moving_feature_1, fixed_feature_1, self.post)
        moving_feature_2 = self.patch_merger_2(moving_feature_2, 20, 24, 20)
        fixed_feature_2 = self.patch_merger_2(fixed_feature_2, 20, 24, 20)

        moving_feature_3, fixed_feature_3, output_moving_3, output_fixed_3, outputs_3 = self.FeatureFusion_3(moving_feature_2, fixed_feature_2, self.post)
        moving_feature_3 = self.patch_merger_3(moving_feature_3, 10, 12, 10)
        fixed_feature_3 = self.patch_merger_3(fixed_feature_3, 10, 12, 10)

        moving_feature_4, fixed_feature_4, output_moving_4, output_fixed_4, outputs_4 = self.FeatureFusion_4(moving_feature_3, fixed_feature_3, self.post)

        return output_moving_1, output_moving_2, output_moving_3, output_moving_4, output_fixed_1, output_fixed_2, output_fixed_3, output_fixed_4, outputs_4


class Config:
    def __init__(self):
        self.embed_dim = 96
        self.patch_size = 4
        self.in_chans = 1
        self.img_H_size = 128
        self.img_W_size = 128
        self.img_C_size = 128


def test_encoder():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Create mock input tensors
    batch_size = 1
    moving = torch.randn(batch_size, 1, 128, 128, 128).to(device)  # Example tensor shape (batch_size, in_chans, H, W, C)
    fixed = torch.randn(batch_size, 1, 128, 128, 128).to(device)  # Example tensor shape (batch_size, in_chans, H, W, C)

    # Create configuration and prior
    config = Config()
    prior = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # Example prior tensor

    # Instantiate Encoder
    encoder = Encoder(config, prior).to(device)

    # Call forward method
    output_1, output_2, output_3, output_4, outputs_4 = encoder(moving, fixed)

    # Print shapes of outputs for verification (optional)
    print('output_1.shape:', output_1.shape)
    print('output_2.shape:', output_2.shape)
    print('output_3.shape:', output_3.shape)
    print('output_4.shape:', output_4.shape)


if __name__ == '__main__':
    test_encoder()
