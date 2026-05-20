import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

class SpatialTransformer(nn.Module):
    def __init__(self, size, mode='bilinear'):
        super(SpatialTransformer, self).__init__()
        # Create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)  # y, x, z
        grid = torch.unsqueeze(grid, 0)  # add batch
        grid = grid.type(torch.FloatTensor)
        self.register_buffer('grid', grid)

        self.mode = mode

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # Need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return F.grid_sample(src, new_locs, mode=self.mode)

# 测试demo
# import torch
# import matplotlib.pyplot as plt
# import numpy as np
#
# # 初始化一个随机的3D图像 (batch size = 1, channel = 1, 深度=128, 高度=128, 宽度=128)
# src = torch.rand((1, 1, 128, 128, 128))
#
# # 初始化一个小的随机位移场 (batch size = 1, 3D flow, 深度=128, 高度=128, 宽度=128)
# # 位移场的每个方向最大移动 0.2 个单位
# flow = torch.rand((1, 3, 128, 128, 128)) * 0.2
#
# # 初始化 SpatialTransformer，尺寸为 (64, 64, 64)
# st = SpatialTransformer(size=(128, 128, 128))
#
# # 执行前向传播，进行空间变换
# transformed = st(src, flow)
#
# print(f"transformed shape: ", transformed.shape)
# # 将3D数据切片以进行可视化（我们将展示中间切片）
# src_img = src[0, 0, 64, :, :].detach().numpy()  # 提取原始图像的中间 z 切片
# transformed_img = transformed[0, 0, 64, :, :].detach().numpy()  # 提取变换后图像的中间 z 切片
#
# # 可视化结果
# fig, axs = plt.subplots(1, 2, figsize=(10, 5))
# axs[0].imshow(src_img, cmap='gray')
# axs[0].set_title('Original 3D Image (Z-Slice)')
#
# axs[1].imshow(transformed_img, cmap='gray')
# axs[1].set_title('Transformed 3D Image (Z-Slice)')
#
# plt.show()
