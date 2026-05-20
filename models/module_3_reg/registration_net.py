"""
registration_net.py
===================
Module 3 核心配准网络 —— 基于 MONAI RegUNet + 残差形变学习。

设计（来自 code_module_v1.md Section 3）：
    1. Warm Start（RAG 先验热启动）：
       若有先验形变场 φ_prior（来自 Module 1 RAG），先对 MRI 预变形：
           I_MRI' = Warp(I_MRI, φ_prior)
       然后将 (I_MRI', I_TRUS) 拼接作为网络输入。

    2. 残差形变学习：
       网络只需预测 残差形变场 Δφ。
       最终形变：φ_final = φ_prior ∘ Δφ（若无先验：φ_final = Δφ）

    3. 推理：
       I_registered = Warp(I_MRI, φ_final)
       Mask_warped  = Warp(Mask_MRI, φ_final)

网络主干：MONAI RegUNet（与 ProstateReg predict.py 一致，已有训练好的权重参考）
    - spatial_dims=3, in_channels=2, num_channel_initial=32, depth=3
    - extract_levels=[0,1,2,3], concat_skip=True
    输入: (B, 2, 128, 128, 64)
    输出: DDF (B, 3, 128, 128, 64)

扩展：CascadeRegNet（2 级级联）
    - Stage 1: 在 1/2 分辨率 (64, 64, 32) 上全局对齐
    - Stage 2: 在全分辨率 (128, 128, 64) 上精细化
    - Stage 1 的 DDF 上采样后 warp moving，再输入 Stage 2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import RegUNet
from monai.networks.blocks import Warp


# ──────────────────────────────────────────────────────────────────
# 主网络
# ──────────────────────────────────────────────────────────────────

class ResidualRegNet(nn.Module):
    """
    残差形变配准网络。

    Args:
        in_channels:          网络输入通道数（默认 2：moving + fixed）
        num_channel_initial:  RegUNet 初始通道数（默认 32）
        depth:                RegUNet 深度（默认 3）
        extract_levels:       多尺度提取层（默认 [0,1,2,3]）
        use_prior:            是否支持先验形变场热启动（默认 True）
        mask_fusion:          Mask 融合模式（'concat'=4ch拼接, 'enhance'=乘性增强2ch）
                              'concat': input = [img_mov, img_fix, mask_mov, mask_fix] (4ch)
                              'enhance': input = [img_mov*(1+mask_mov), img_fix*(1+mask_fix)] (2ch)
    """

    def __init__(self,
                 in_channels:         int  = 2,
                 num_channel_initial: int  = 32,
                 depth:               int  = 3,
                 extract_levels:      list = None,
                 use_prior:           bool = True,
                 mask_fusion:         str  = 'concat',
                 prior_ddf_input:     bool = False):
        super().__init__()
        self.use_prior = use_prior
        self.in_channels = in_channels
        self.mask_fusion = mask_fusion
        self.prior_ddf_input = prior_ddf_input
        extract_levels  = extract_levels or [0, 1, 2, 3]

        # For enhance mode, network input is 2ch even when masks are provided
        net_in_channels = 2 if mask_fusion == 'enhance' else in_channels
        # If prior DDF is an explicit input channel, add 3 channels
        if prior_ddf_input:
            net_in_channels += 3

        # 配准网络主干（与 ProstateReg/predict.py 一致）
        self.net = RegUNet(
            spatial_dims=3,
            in_channels=net_in_channels,
            num_channel_initial=num_channel_initial,
            depth=depth,
            extract_levels=extract_levels,
            concat_skip=True,
        )
        # 空间变换器
        self.warp = Warp()

    def forward(self,
                moving: torch.Tensor,
                fixed:  torch.Tensor,
                prior_ddf: torch.Tensor = None,
                moving_mask: torch.Tensor = None,
                fixed_mask:  torch.Tensor = None,
                raw_moving: torch.Tensor = None,
                ) -> dict:
        """
        Args:
            moving:      (B, C, H, W, D)  MRI or MIND descriptor
            fixed:       (B, C, H, W, D)  TRUS or MIND descriptor
            prior_ddf:   (B, 3, H, W, D)  先验形变场（来自 RAG，可选）
            moving_mask: (B, 1, H, W, D)  MRI prostate mask（可选，mask input mode）
            fixed_mask:  (B, 1, H, W, D)  TRUS prostate mask（可选，mask input mode）
            raw_moving:  (B, 1, H, W, D)  Raw MRI for warping (when moving is MIND descriptor)

        Returns:
            dict with keys:
                'ddf':          (B, 3, H, W, D)  最终形变场 φ_final
                'delta_ddf':    (B, 3, H, W, D)  网络预测残差 Δφ
                'moved_image':  (B, 1, H, W, D)  配准后图像
                'pre_warped':   (B, 1, H, W, D)  热启动后图像（调试用）
        """
        # Use raw_moving for warping if provided (MIND input mode)
        warp_source = raw_moving if raw_moving is not None else moving
        # ── Warm Start（热启动）──────────────────────────────────
        if self.use_prior and prior_ddf is not None:
            moving_warped = self.warp(moving, prior_ddf)
            warp_source_warped = self.warp(warp_source, prior_ddf) if raw_moving is not None else moving_warped
            if moving_mask is not None:
                moving_mask_warped = self.warp(moving_mask, prior_ddf)
            else:
                moving_mask_warped = None
        else:
            moving_warped = moving
            warp_source_warped = warp_source
            moving_mask_warped = moving_mask
            prior_ddf     = None

        # ── 预测残差形变场 ────────────────────────────────────────
        if self.mask_fusion == 'enhance':
            # SAMmorph-style multiplicative enhancement: img * (1 + mask)
            mm = moving_mask_warped if moving_mask_warped is not None else torch.zeros_like(moving_warped)
            fm = fixed_mask if fixed_mask is not None else torch.zeros_like(fixed)
            net_input = torch.cat([moving_warped * (1.0 + mm),
                                   fixed * (1.0 + fm)], dim=1)
        elif self.in_channels == 4:
            # Concatenation mode: [moving, fixed, moving_mask, fixed_mask]
            if moving_mask_warped is None:
                moving_mask_warped = torch.zeros_like(moving_warped)
            if fixed_mask is None:
                fixed_mask = torch.zeros_like(fixed)
            net_input = torch.cat([moving_warped, fixed,
                                   moving_mask_warped, fixed_mask], dim=1)
        elif self.in_channels == 3:
            # Leak-free mode: [moving, fixed, moving_mask] — NO fixed_mask (test GT)
            if moving_mask_warped is None:
                moving_mask_warped = torch.zeros_like(moving_warped)
            net_input = torch.cat([moving_warped, fixed, moving_mask_warped], dim=1)
        else:
            # Default: concat moving+fixed (2ch raw or 24ch MIND)
            net_input = torch.cat([moving_warped, fixed], dim=1)
        # Optionally concatenate prior DDF as explicit input channels
        if self.prior_ddf_input:
            if prior_ddf is not None:
                net_input = torch.cat([net_input, prior_ddf], dim=1)
            else:
                # No prior available — feed zeros
                net_input = torch.cat([net_input,
                                       torch.zeros(net_input.shape[0], 3,
                                                   *net_input.shape[2:],
                                                   device=net_input.device)], dim=1)

        delta_ddf = self.net(net_input)  # (B, 3, H, W, D)

        # ── 形变场组合 ────────────────────────────────────────────
        if prior_ddf is not None:
            # φ_final = φ_prior ∘ Δφ（先应用 prior，再应用 delta）
            # 实际实现：将 prior_ddf 的位移加上 Δφ（近似线性化组合）
            # 注：严格组合需要 grid composition，这里用近似加法（小残差时足够准确）
            ddf = prior_ddf + delta_ddf
        else:
            ddf = delta_ddf

        # ── 最终变换 ──────────────────────────────────────────────
        moved_image = self.warp(warp_source, ddf)

        return {
            'ddf':         ddf,           # φ_final
            'delta_ddf':   delta_ddf,     # Δφ（用于平滑正则化）
            'moved_image': moved_image,   # 配准后图像
            'pre_warped':  warp_source_warped if raw_moving is not None else moving_warped,
        }

    def warp_label(self, label: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
        """用 ddf 变换 label mask"""
        return self.warp(label, ddf)

    def warp_points(self, points: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
        """
        用 ddf 变换 3D landmark 坐标点（用于 Landmark Loss 计算）。

        Args:
            points: (B, N, 3) voxel 坐标 [h, w, d]
            ddf:    (B, 3, H, W, D) 形变场

        Returns:
            warped_points: (B, N, 3) 变换后坐标
        """
        B, N, _ = points.shape
        _, _, H, W, D = ddf.shape

        # 归一化坐标到 [-1, 1]
        norm_h = points[..., 0] / (H - 1) * 2 - 1
        norm_w = points[..., 1] / (W - 1) * 2 - 1
        norm_d = points[..., 2] / (D - 1) * 2 - 1
        # grid_sample 顺序 (x=d, y=w, z=h)
        grid = torch.stack([norm_d, norm_w, norm_h], dim=-1)
        grid = grid.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, N, 3)

        # 在 ddf 上采样位移量
        disp = F.grid_sample(ddf, grid,
                              mode='bilinear',
                              padding_mode='border',
                              align_corners=True)
        # → (B, 3, 1, 1, N) → (B, N, 3)
        disp = disp.squeeze(2).squeeze(2).permute(0, 2, 1)

        # 注意：MONAI Warp 使用 backward DDF：output[y] = input[y + ddf[y]]
        # 因此前向变换（moving → fixed）为：p_fixed = p_moving - ddf(p_moving)
        warped_points = points - disp  # (B, N, 3) 体素坐标

        return warped_points


# ──────────────────────────────────────────────────────────────────
# 级联配准网络（2-stage coarse-to-fine）
# ──────────────────────────────────────────────────────────────────

class CascadeRegNet(nn.Module):
    """
    2 级级联配准网络（LapIRN 风格）。

    Stage 1: 在 1/2 分辨率 (64, 64, 32) 上全局对齐
    Stage 2: 在全分辨率 (128, 128, 64) 上精细化

    Stage 1 的 DDF 上采样后用于 warp moving，再与 fixed 拼接输入 Stage 2。
    最终 DDF = upsample(DDF_stage1) + DDF_stage2（近似组合）。

    Args:
        in_channels:           网络输入通道数（默认 2：moving + fixed）
        num_channel_initial:   RegUNet 初始通道数
        depth_stage1:          Stage 1 网络深度（默认 3，输入较小可以更深）
        depth_stage2:          Stage 2 网络深度（默认 3）
        use_prior:             是否支持先验形变场热启动
    """

    def __init__(self,
                 in_channels:          int = 2,
                 num_channel_initial:  int = 32,
                 depth_stage1:         int = 3,
                 depth_stage2:         int = 3,
                 use_prior:            bool = True):
        super().__init__()
        self.use_prior = use_prior

        # Stage 1: 低分辨率全局对齐
        self.stage1 = RegUNet(
            spatial_dims=3,
            in_channels=in_channels,
            num_channel_initial=num_channel_initial,
            depth=depth_stage1,
            extract_levels=list(range(depth_stage1 + 1)),
            concat_skip=True,
        )

        # Stage 2: 全分辨率精细化
        self.stage2 = RegUNet(
            spatial_dims=3,
            in_channels=in_channels,
            num_channel_initial=num_channel_initial,
            depth=depth_stage2,
            extract_levels=list(range(depth_stage2 + 1)),
            concat_skip=True,
        )

        self.warp = Warp()

    def _downsample(self, x: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
        """下采样 3D 图像"""
        return F.interpolate(x, scale_factor=scale, mode='trilinear',
                             align_corners=True)

    def _upsample_ddf(self, ddf: torch.Tensor, target_size: tuple) -> torch.Tensor:
        """上采样 DDF 并按比例缩放位移量"""
        B, C, H, W, D = ddf.shape
        tH, tW, tD = target_size
        ddf_up = F.interpolate(ddf, size=(tH, tW, tD), mode='trilinear',
                               align_corners=True)
        # 位移量需要按空间尺度缩放
        scale_h = tH / H
        scale_w = tW / W
        scale_d = tD / D
        scale = torch.tensor([scale_h, scale_w, scale_d],
                             device=ddf.device, dtype=ddf.dtype).view(1, 3, 1, 1, 1)
        return ddf_up * scale

    def forward(self,
                moving: torch.Tensor,
                fixed:  torch.Tensor,
                prior_ddf: torch.Tensor = None,
                ) -> dict:
        """
        Args:
            moving:    (B, 1, H, W, D)  MRI
            fixed:     (B, 1, H, W, D)  TRUS
            prior_ddf: (B, 3, H, W, D)  先验形变场（可选）

        Returns:
            dict with keys: ddf, delta_ddf, moved_image, pre_warped,
                           ddf_stage1, ddf_stage2
        """
        B, _, H, W, D = moving.shape

        # ── Warm Start ───────────────────────────────────────────
        if self.use_prior and prior_ddf is not None:
            moving_warped = self.warp(moving, prior_ddf)
        else:
            moving_warped = moving
            prior_ddf = None

        # ── Stage 1: 低分辨率全局对齐 ────────────────────────────
        moving_low = self._downsample(moving_warped)  # (B, 1, H/2, W/2, D/2)
        fixed_low  = self._downsample(fixed)
        input_s1   = torch.cat([moving_low, fixed_low], dim=1)
        ddf_s1_low = self.stage1(input_s1)  # (B, 3, H/2, W/2, D/2)

        # 上采样 Stage 1 DDF 到全分辨率
        ddf_s1 = self._upsample_ddf(ddf_s1_low, (H, W, D))

        # 用 Stage 1 DDF warp moving
        moving_s1_warped = self.warp(moving_warped, ddf_s1)

        # ── Stage 2: 全分辨率精细化 ──────────────────────────────
        input_s2 = torch.cat([moving_s1_warped, fixed], dim=1)
        ddf_s2   = self.stage2(input_s2)  # (B, 3, H, W, D)

        # ── 组合形变场 ──────────────────────────────────────────
        # delta_ddf = Stage1(上采样) + Stage2
        delta_ddf = ddf_s1 + ddf_s2

        if prior_ddf is not None:
            ddf_final = prior_ddf + delta_ddf
        else:
            ddf_final = delta_ddf

        moved_image = self.warp(moving, ddf_final)

        return {
            'ddf':         ddf_final,
            'delta_ddf':   delta_ddf,
            'moved_image': moved_image,
            'pre_warped':  moving_warped,
            'ddf_stage1':  ddf_s1,
            'ddf_stage2':  ddf_s2,
        }

    def warp_label(self, label: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
        return self.warp(label, ddf)

    def warp_points(self, points: torch.Tensor, ddf: torch.Tensor) -> torch.Tensor:
        """用 ddf 变换 3D landmark 坐标点"""
        B, N, _ = points.shape
        _, _, H, W, D = ddf.shape

        norm_h = points[..., 0] / (H - 1) * 2 - 1
        norm_w = points[..., 1] / (W - 1) * 2 - 1
        norm_d = points[..., 2] / (D - 1) * 2 - 1
        grid = torch.stack([norm_d, norm_w, norm_h], dim=-1)
        grid = grid.unsqueeze(1).unsqueeze(1)

        disp = F.grid_sample(ddf, grid, mode='bilinear',
                             padding_mode='border', align_corners=True)
        disp = disp.squeeze(2).squeeze(2).permute(0, 2, 1)
        warped_points = points - disp
        return warped_points


# ──────────────────────────────────────────────────────────────────
# 工厂函数
# ──────────────────────────────────────────────────────────────────

def build_reg_net(config: dict = None) -> nn.Module:
    """
    从配置字典构建配准网络。

    config['arch']:
        'single' (默认): ResidualRegNet 单级网络
        'cascade':        CascadeRegNet 2级级联
    """
    config = config or {}
    arch = config.get('arch', 'single')

    if arch == 'cascade':
        return CascadeRegNet(
            in_channels         = config.get('in_channels',         2),
            num_channel_initial = config.get('num_channel_initial', 32),
            depth_stage1        = config.get('depth_stage1',        3),
            depth_stage2        = config.get('depth_stage2',        3),
            use_prior           = config.get('use_prior',           True),
        )
    else:
        return ResidualRegNet(
            in_channels         = config.get('in_channels',         2),
            num_channel_initial = config.get('num_channel_initial', 32),
            depth               = config.get('depth',               3),
            extract_levels      = config.get('extract_levels',      [0, 1, 2, 3]),
            use_prior           = config.get('use_prior',           True),
            mask_fusion         = config.get('mask_fusion',         'concat'),
            prior_ddf_input     = config.get('prior_ddf_input',     False),
        )


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B = 2

    # ── 测试 ResidualRegNet ────────────────────────────────────
    print('=== ResidualRegNet (single) ===')
    model = build_reg_net().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'参数量: {n_params/1e6:.2f}M')

    moving    = torch.randn(B, 1, 128, 128, 64).to(device)
    fixed     = torch.randn(B, 1, 128, 128, 64).to(device)
    prior_ddf = torch.randn(B, 3, 128, 128, 64).to(device) * 0.1

    out1 = model(moving, fixed)
    print(f'无先验 DDF: {out1["ddf"].shape}')

    out2 = model(moving, fixed, prior_ddf)
    print(f'带先验 DDF: {out2["ddf"].shape}')

    points = torch.rand(B, 4, 3).to(device) * torch.tensor([127., 127., 63.]).to(device)
    warped = model.warp_points(points, out2['ddf'])
    print(f'Warped landmarks: {warped.shape}')

    loss = out2['moved_image'].mean()
    loss.backward()
    print('反向传播正常')

    # ── 测试 CascadeRegNet ─────────────────────────────────────
    print('\n=== CascadeRegNet (cascade) ===')
    model_c = build_reg_net({'arch': 'cascade'}).to(device)
    n_params_c = sum(p.numel() for p in model_c.parameters())
    print(f'参数量: {n_params_c/1e6:.2f}M')

    out_c = model_c(moving, fixed)
    print(f'DDF:        {out_c["ddf"].shape}')
    print(f'DDF_stage1: {out_c["ddf_stage1"].shape}')
    print(f'DDF_stage2: {out_c["ddf_stage2"].shape}')

    warped_c = model_c.warp_points(points, out_c['ddf'])
    print(f'Warped landmarks: {warped_c.shape}')

    loss_c = out_c['moved_image'].mean()
    loss_c.backward()
    print('反向传播正常')
