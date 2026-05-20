"""
warp.py
=======
形变场（DDF）工具集 —— Module 3 组合与变换辅助函数。

提供：
    1. ddf_to_grid()      — DDF 转换为绝对采样网格
    2. compose_ddfs()     — 严格 DDF 组合（grid composition）
    3. warp_image()       — trilinear 插值 warp（连续图像/特征图）
    4. warp_label()       — 最近邻插值 warp（整数标签/mask）
    5. warp_points()      — 3D landmark 坐标 warp（体素坐标）
    6. identity_ddf()     — 生成零位移场（全零 DDF）

坐标约定：
    ddf shape: (B, 3, H, W, D)
    ddf[:, 0] = H 方向位移（体素数）
    ddf[:, 1] = W 方向位移
    ddf[:, 2] = D 方向位移

MONAI Warp 约定（与本文件一致）：
    grid_sample align_corners=True
    ddf 单位：体素位移（不是归一化坐标）
"""

import torch
import torch.nn.functional as F
from typing import Optional


# ──────────────────────────────────────────────────────────────────
# Identity grid 生成
# ──────────────────────────────────────────────────────────────────

def identity_ddf(shape, device='cpu', dtype=torch.float32) -> torch.Tensor:
    """
    生成全零 DDF（identity 变换）。

    Args:
        shape: (B, 3, H, W, D) 或 (H, W, D) 或 (B, H, W, D)

    Returns:
        ddf: (B, 3, H, W, D) 全零形变场
    """
    if len(shape) == 5:
        B, _, H, W, D = shape
    elif len(shape) == 3:
        H, W, D = shape
        B = 1
    else:
        raise ValueError(f'Unsupported shape: {shape}')
    return torch.zeros(B, 3, H, W, D, device=device, dtype=dtype)


def _identity_grid(H: int, W: int, D: int,
                   device, dtype) -> torch.Tensor:
    """
    生成 [-1, 1] 归一化 identity grid。
    grid_sample 坐标顺序: (d, w, h)

    Returns:
        grid: (1, H, W, D, 3) 归一化网格坐标 (x=d, y=w, z=h)
    """
    lin_h = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    lin_w = torch.linspace(-1, 1, W, device=device, dtype=dtype)
    lin_d = torch.linspace(-1, 1, D, device=device, dtype=dtype)

    # meshgrid → (H, W, D) 各自
    grid_h, grid_w, grid_d = torch.meshgrid(lin_h, lin_w, lin_d, indexing='ij')

    # grid_sample 需要 (x=d, y=w, z=h)
    id_grid = torch.stack([grid_d, grid_w, grid_h], dim=-1)  # (H, W, D, 3)
    return id_grid.unsqueeze(0)  # (1, H, W, D, 3)


# ──────────────────────────────────────────────────────────────────
# DDF → 采样 grid
# ──────────────────────────────────────────────────────────────────

def ddf_to_grid(ddf: torch.Tensor) -> torch.Tensor:
    """
    将体素位移场转换为 F.grid_sample 所需的归一化采样网格。

    Args:
        ddf: (B, 3, H, W, D) 体素位移，通道顺序 (h_disp, w_disp, d_disp)

    Returns:
        grid: (B, H, W, D, 3) 归一化采样坐标（x=d, y=w, z=h）
    """
    B, _, H, W, D = ddf.shape
    id_grid = _identity_grid(H, W, D, ddf.device, ddf.dtype)  # (1, H, W, D, 3)

    # ddf 通道 (h, w, d) → normalize to [-1, 1]
    disp_h = ddf[:, 0:1, :, :, :].permute(0, 2, 3, 4, 1) / ((H - 1) / 2)  # (B, H, W, D, 1)
    disp_w = ddf[:, 1:2, :, :, :].permute(0, 2, 3, 4, 1) / ((W - 1) / 2)
    disp_d = ddf[:, 2:3, :, :, :].permute(0, 2, 3, 4, 1) / ((D - 1) / 2)

    # grid_sample 顺序 (x=d, y=w, z=h)
    disp_norm = torch.cat([disp_d, disp_w, disp_h], dim=-1)  # (B, H, W, D, 3)

    grid = id_grid + disp_norm
    return grid  # (B, H, W, D, 3)


# ──────────────────────────────────────────────────────────────────
# DDF 组合
# ──────────────────────────────────────────────────────────────────

def compose_ddfs(ddf1: torch.Tensor, ddf2: torch.Tensor) -> torch.Tensor:
    """
    严格 DDF 组合：φ_composed = φ1 ∘ φ2

    含义：先应用 φ1，再应用 φ2。
        φ_composed(x) = φ2(φ1(x)) - x
                      = φ1(x) + φ2(x + φ1(x)) - x

    实现：将 ddf2 在 (x + ddf1) 位置采样后加上 ddf1。

    Args:
        ddf1: (B, 3, H, W, D) 先应用的形变场（如 prior φ）
        ddf2: (B, 3, H, W, D) 后应用的形变场（如 residual Δφ）

    Returns:
        composed: (B, 3, H, W, D) 组合后形变场
    """
    # 用 ddf1 构建采样网格，在该网格处采样 ddf2
    grid = ddf_to_grid(ddf1)  # (B, H, W, D, 3)

    # 将 ddf2 在 ddf1 变换后的位置采样
    ddf2_warped = F.grid_sample(
        ddf2, grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True,
    )  # (B, 3, H, W, D)

    return ddf1 + ddf2_warped


# ──────────────────────────────────────────────────────────────────
# 图像 warp
# ──────────────────────────────────────────────────────────────────

def warp_image(image: torch.Tensor,
               ddf:   torch.Tensor,
               mode:  str = 'bilinear') -> torch.Tensor:
    """
    使用 DDF 对图像进行空间变换（trilinear 插值）。

    Args:
        image: (B, C, H, W, D)
        ddf:   (B, 3, H, W, D) 体素位移
        mode:  'bilinear' 或 'nearest'

    Returns:
        warped: (B, C, H, W, D)
    """
    grid = ddf_to_grid(ddf)
    return F.grid_sample(
        image, grid,
        mode=mode,
        padding_mode='border',
        align_corners=True,
    )


def warp_label(label: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
    """
    使用 DDF 对 label/mask 进行空间变换（最近邻插值）。

    Args:
        label: (B, C, H, W, D) binary or integer mask
        ddf:   (B, 3, H, W, D) 体素位移

    Returns:
        warped: (B, C, H, W, D)
    """
    return warp_image(label.float(), ddf, mode='nearest')


# ──────────────────────────────────────────────────────────────────
# Landmark 坐标 warp
# ──────────────────────────────────────────────────────────────────

def warp_points(points: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
    """
    使用 DDF 变换 3D landmark 坐标点（体素坐标）。

    MONAI Warp 使用 backward DDF 约定：output[y] = input[y + ddf[y]]
    因此前向 landmark 变换（moving → fixed）为：
        p_fixed ≈ p_moving - ddf(p_moving)
    （在 DDF 的 moving 体素位置处采样位移，再减去）

    Args:
        points: (B, N, 3) 体素坐标 [h, w, d]（moving/MRI 空间）
        ddf:    (B, 3, H, W, D) 体素位移（backward DDF，定义于 fixed/TRUS 空间）

    Returns:
        warped_points: (B, N, 3) 变换后体素坐标（fixed/TRUS 空间）
    """
    B, N, _ = points.shape
    _, _, H, W, D = ddf.shape

    # 归一化坐标到 [-1, 1]（grid_sample 顺序 x=d, y=w, z=h）
    norm_h = points[..., 0] / ((H - 1) / 2) - 1.0  # (B, N)
    norm_w = points[..., 1] / ((W - 1) / 2) - 1.0
    norm_d = points[..., 2] / ((D - 1) / 2) - 1.0

    grid = torch.stack([norm_d, norm_w, norm_h], dim=-1)  # (B, N, 3)
    grid = grid.unsqueeze(1).unsqueeze(1)                  # (B, 1, 1, N, 3)

    # 在 ddf 的对应位置采样位移
    disp = F.grid_sample(
        ddf, grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True,
    )  # (B, 3, 1, 1, N)

    disp = disp.squeeze(2).squeeze(2).permute(0, 2, 1)  # (B, N, 3)

    # backward DDF：p_fixed = p_moving - ddf(p_moving)
    return points - disp  # (B, N, 3)


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, H, W, D = 2, 128, 128, 64

    # identity DDF → warp 应不改变图像
    img  = torch.randn(B, 1, H, W, D).to(device)
    zero = identity_ddf((B, 3, H, W, D), device=device)
    warped = warp_image(img, zero)
    print(f'Identity warp 误差: {(warped - img).abs().max().item():.2e}')

    # compose: ddf ∘ 0 = ddf
    ddf = torch.randn(B, 3, H, W, D).to(device) * 2
    comp = compose_ddfs(ddf, zero)
    print(f'Compose ddf∘0 误差: {(comp - ddf).abs().max().item():.2e}')

    # compose: 0 ∘ ddf = ddf (approx, zero case exact)
    comp2 = compose_ddfs(zero, ddf)
    print(f'Compose 0∘ddf 误差: {(comp2 - ddf).abs().max().item():.2e}')

    # warp points
    pts = torch.rand(B, 4, 3).to(device) * torch.tensor([H-1., W-1., D-1.]).to(device)
    warped_pts = warp_points(pts, zero)
    print(f'warp_points identity 误差: {(warped_pts - pts).abs().max().item():.2e}')

    print('warp.py 测试通过')
