"""
icl_i2preg.py
=============
ICL-I2PReg 风格的隐式对应细化模块 —— Module 2 的精细化阶段。

原理（来自 ICL-I2PReg）：
  - 引入 N_lm 个可学习 Query（每个 landmark 一个）
  - Query 初始化在粗略位置（来自 CrossCorrelation 的 soft-argmax）
  - 通过 Cross-Attention 在 MRI 和 TRUS 特征图之间交互
  - 最终输出精细的 (P_MRI, P_TRUS) 坐标对

3D 适配说明（对照原论文 2D 版本的修改）：
  - Self-Attention：3D 位置编码（sin-cos，沿 H/W/D 三轴）
  - Cross-Attention：Query 与展平的 3D 特征图 Token 交互
  - 坐标回归：MLP → 3D offset，相对于初始 coarse 坐标的残差

架构：
    ICLRefinement
        ├── PositionEncoding3D    —— sin-cos 3D 位置编码
        ├── QueryInitializer     —— 从 coarse_coords 初始化 Query
        ├── CrossAttentionLayer  —— Query-KV Cross-Attention（×L 层）
        └── CoordRegressor       —— MLP → Δcoord（相对偏移）
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


# ──────────────────────────────────────────────────────────────────
# 3D 位置编码
# ──────────────────────────────────────────────────────────────────

class PositionEncoding3D(nn.Module):
    """
    3D 正弦余弦位置编码。

    将 (H, W, D) 特征图中每个位置编码为 d_model 维向量。
    编码方式：沿 H, W, D 三轴分别用 sin/cos，拼接后线性投影。

    Args:
        d_model: 最终位置编码维度（需为偶数×3 的因数）
        H, W, D: 特征图空间尺寸（固定）
    """

    def __init__(self, d_model: int, H: int = 32, W: int = 32, D: int = 16):
        super().__init__()
        self.d_model = d_model

        pe = self._build_pe(d_model, H, W, D)  # (H*W*D, d_model)
        self.register_buffer('pe', pe)

    @staticmethod
    def _build_pe(d_model: int, H: int, W: int, D: int) -> torch.Tensor:
        """构建位置编码矩阵"""
        d_per_axis = d_model // 3  # 每轴编码维度
        d_rem      = d_model - d_per_axis * 3  # 余数（补到 h 轴）

        def sincos_1d(L: int, d: int) -> torch.Tensor:
            """生成 1D sin-cos 位置编码 (L, d)"""
            pos    = torch.arange(L, dtype=torch.float32).unsqueeze(1)
            div    = torch.exp(
                torch.arange(0, d, 2, dtype=torch.float32) *
                -(math.log(10000.0) / d)
            )
            pe = torch.zeros(L, d)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div[:d // 2])
            return pe

        pe_h = sincos_1d(H, d_per_axis + d_rem)  # (H, d_per_axis+d_rem)
        pe_w = sincos_1d(W, d_per_axis)           # (W, d_per_axis)
        pe_d = sincos_1d(D, d_per_axis)           # (D, d_per_axis)

        # 广播叠加到 H×W×D 网格
        # pe_h: (H, 1, 1, d) → (H, W, D, d)
        pe_h = pe_h.view(H, 1, 1, -1).expand(H, W, D, -1)
        pe_w = pe_w.view(1, W, 1, -1).expand(H, W, D, -1)
        pe_d = pe_d.view(1, 1, D, -1).expand(H, W, D, -1)

        pe = torch.cat([pe_h, pe_w, pe_d], dim=-1)  # (H, W, D, d_model)
        return pe.view(H * W * D, d_model)           # (N_tokens, d_model)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat: (B, C, H, W, D) 特征图

        Returns:
            tokens: (B, N_tokens, C) 带位置编码的展平 token
        """
        B, C, H, W, D = feat.shape
        tokens = feat.view(B, C, H * W * D).permute(0, 2, 1)  # (B, N, C)
        tokens = tokens + self.pe.unsqueeze(0)  # 广播 + 位置编码
        return tokens  # (B, N_tokens, C)


# ──────────────────────────────────────────────────────────────────
# Query 初始化器
# ──────────────────────────────────────────────────────────────────

class QueryInitializer(nn.Module):
    """
    将 coarse 坐标 + 学习参数 初始化 Query 向量。

    操作：
        1. 从特征图在 coarse_coords 处采样特征 f_coarse
        2. 将位置编码（由 coarse_coords 计算）与 f_coarse 相加
        3. 经线性层投影到 d_query 维

    Args:
        feat_dim:  backbone 特征维度
        d_query:   Query 向量维度
    """

    def __init__(self, feat_dim: int = 64, d_query: int = 64):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_query  = d_query
        self.proj     = nn.Linear(feat_dim * 2, d_query)

    def _sample_feat(self,
                     feat: torch.Tensor,
                     coords_feat: torch.Tensor) -> torch.Tensor:
        """
        在特征图的指定坐标处采样特征（双线性插值）。

        Args:
            feat:        (B, C, H, W, D)
            coords_feat: (B, N_lm, 3) [h', w', d'] 特征图坐标（float）

        Returns:
            sampled: (B, N_lm, C)
        """
        B, C, H, W, D = feat.shape
        _, N_lm, _ = coords_feat.shape

        # 归一化到 [-1, 1]（grid_sample 要求）
        norm_h = coords_feat[..., 0] / (H - 1) * 2 - 1
        norm_w = coords_feat[..., 1] / (W - 1) * 2 - 1
        norm_d = coords_feat[..., 2] / (D - 1) * 2 - 1

        # grid_sample 坐标顺序 (x=d, y=w, z=h)
        grid = torch.stack([norm_d, norm_w, norm_h], dim=-1)  # (B, N, 3)
        grid = grid.unsqueeze(1).unsqueeze(1)                  # (B, 1, 1, N, 3)

        sampled = F.grid_sample(feat, grid,
                                mode='bilinear',
                                padding_mode='border',
                                align_corners=True)
        # → (B, C, 1, 1, N)
        sampled = sampled.squeeze(2).squeeze(2).permute(0, 2, 1)  # (B, N, C)
        return sampled

    def forward(self,
                feat_mri:     torch.Tensor,
                feat_trus:    torch.Tensor,
                coarse_mri:   torch.Tensor,
                coarse_trus:  torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_mri:    (B, C, H, W, D)
            feat_trus:   (B, C, H, W, D)
            coarse_mri:  (B, N_lm, 3) soft-argmax 粗略坐标（特征图空间）
            coarse_trus: (B, N_lm, 3)

        Returns:
            queries: (B, N_lm, 2, d_query)  — axis1=0: MRI, axis1=1: TRUS
        """
        f_mri  = self._sample_feat(feat_mri,  coarse_mri)   # (B, N, C)
        f_trus = self._sample_feat(feat_trus, coarse_trus)  # (B, N, C)

        # 拼接 MRI+TRUS 特征 → 联合 Query
        q_mri  = self.proj(torch.cat([f_mri,  f_trus], dim=-1))  # (B, N, d_q)
        q_trus = self.proj(torch.cat([f_trus, f_mri],  dim=-1))  # (B, N, d_q)

        return torch.stack([q_mri, q_trus], dim=2)  # (B, N, 2, d_q)


# ──────────────────────────────────────────────────────────────────
# Cross-Attention Layer
# ──────────────────────────────────────────────────────────────────

class CrossAttentionLayer(nn.Module):
    """
    标准 Transformer Cross-Attention 层。
    Query 来自 landmark queries，Key/Value 来自图像特征 tokens。

    Args:
        d_query:   Query 维度
        d_feat:    特征图 token 维度
        n_heads:   注意力头数
        dropout:   Dropout 概率
    """

    def __init__(self,
                 d_query: int = 64,
                 d_feat:  int = 64,
                 n_heads: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        assert d_query % n_heads == 0, "d_query 必须能被 n_heads 整除"

        self.n_heads  = n_heads
        self.d_head   = d_query // n_heads
        self.scale    = self.d_head ** -0.5

        # Cross-Attention: Q 来自 queries，K/V 来自 feat tokens
        self.q_proj  = nn.Linear(d_query, d_query)
        self.k_proj  = nn.Linear(d_feat,  d_query)
        self.v_proj  = nn.Linear(d_feat,  d_query)
        self.out_proj = nn.Linear(d_query, d_query)

        # Self-Attention（Query 内部交互）
        self.self_attn = nn.MultiheadAttention(d_query, n_heads,
                                               dropout=dropout,
                                               batch_first=True)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_query, d_query * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_query * 2, d_query),
        )

        self.norm1 = nn.LayerNorm(d_query)
        self.norm2 = nn.LayerNorm(d_query)
        self.norm3 = nn.LayerNorm(d_query)
        self.dropout = nn.Dropout(dropout)

    def _cross_attn(self,
                    q: torch.Tensor,
                    kv: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q:  (B*N_lm, 1, d_query)  或  (B, N_lm, d_query)
            kv: (B, N_tokens, d_feat)

        Returns:
            out: same shape as q
        """
        # 重塑为 multi-head 形式
        # q: (B, N_q, d_query) — N_q = N_lm 或 N_lm*2
        B, N_q, _ = q.shape
        N_kv      = kv.shape[1]

        Q = self.q_proj(q).view(B, N_q,  self.n_heads, self.d_head).transpose(1, 2)  # (B, h, N_q, d_h)
        K = self.k_proj(kv).view(B, N_kv, self.n_heads, self.d_head).transpose(1, 2) # (B, h, N_kv, d_h)
        V = self.v_proj(kv).view(B, N_kv, self.n_heads, self.d_head).transpose(1, 2) # (B, h, N_kv, d_h)

        attn = torch.softmax(torch.matmul(Q, K.transpose(-2, -1)) * self.scale, dim=-1)
        out  = torch.matmul(attn, V)  # (B, h, N_q, d_h)
        out  = out.transpose(1, 2).contiguous().view(B, N_q, -1)  # (B, N_q, d_query)
        return self.out_proj(out)

    def forward(self,
                queries:    torch.Tensor,
                tokens_mri: torch.Tensor,
                tokens_trus: torch.Tensor) -> torch.Tensor:
        """
        Args:
            queries:      (B, N_lm, d_query)  当前 Query（MRI 或 TRUS 模态）
            tokens_mri:   (B, N_tokens, d_feat)
            tokens_trus:  (B, N_tokens, d_feat)

        Returns:
            queries: (B, N_lm, d_query)  更新后的 Query
        """
        # 1. Self-Attention（Query 内部）
        q2, _ = self.self_attn(queries, queries, queries)
        queries = self.norm1(queries + self.dropout(q2))

        # 2. Cross-Attention with MRI tokens
        q3 = self._cross_attn(queries, tokens_mri)
        queries = self.norm2(queries + self.dropout(q3))

        # 3. Cross-Attention with TRUS tokens
        q4 = self._cross_attn(queries, tokens_trus)
        queries = self.norm2(queries + self.dropout(q4))

        # 4. FFN
        q5 = self.ffn(queries)
        queries = self.norm3(queries + self.dropout(q5))

        return queries


# ──────────────────────────────────────────────────────────────────
# 坐标回归头
# ──────────────────────────────────────────────────────────────────

class CoordRegressor(nn.Module):
    """
    从 Query 向量回归坐标偏移量（残差）。

    输出：Δcoord（特征图空间），加到 coarse_coord 后得到最终坐标。

    Args:
        d_query:    Query 维度
        max_offset: 最大偏移量（特征图像素，默认 8 = 32px/4）
    """

    def __init__(self, d_query: int = 64, max_offset: float = 8.0):
        super().__init__()
        self.max_offset = max_offset
        self.mlp = nn.Sequential(
            nn.Linear(d_query, d_query // 2),
            nn.GELU(),
            nn.Linear(d_query // 2, 3),  # Δh, Δw, Δd
            nn.Tanh(),  # 范围 [-1, 1]
        )

    def forward(self,
                queries: torch.Tensor,
                coarse:  torch.Tensor) -> torch.Tensor:
        """
        Args:
            queries: (B, N_lm, d_query)
            coarse:  (B, N_lm, 3) 粗略坐标（特征图空间）

        Returns:
            refined: (B, N_lm, 3) 精细坐标（特征图空间）
        """
        delta  = self.mlp(queries) * self.max_offset  # (B, N, 3)
        return coarse + delta


# ──────────────────────────────────────────────────────────────────
# 主模块：ICL 细化器
# ──────────────────────────────────────────────────────────────────

class ICLRefinement(nn.Module):
    """
    ICL-I2PReg 风格的 3D Landmark 细化模块。

    完整流程：
        1. 从 MRI/TRUS 特征图生成带位置编码的 token 序列
        2. 用 QueryInitializer 从 coarse_coords 初始化 Query
        3. L 层 CrossAttentionLayer：Query 与 MRI/TRUS tokens 交互
        4. CoordRegressor 回归坐标偏移 → 精细坐标

    Args:
        feat_dim:    backbone 特征维度（默认 64）
        d_query:     Query 维度（默认 64）
        n_heads:     注意力头数（默认 4）
        n_layers:    Cross-Attention 层数（默认 2）
        H, W, D:     特征图空间尺寸
        max_offset:  CoordRegressor 最大偏移
    """

    def __init__(self,
                 feat_dim:   int = 64,
                 d_query:    int = 64,
                 n_heads:    int = 4,
                 n_layers:   int = 2,
                 H: int = 32, W: int = 32, D: int = 16,
                 max_offset: float = 8.0,
                 dropout:    float = 0.0):
        super().__init__()

        self.pos_enc  = PositionEncoding3D(feat_dim, H, W, D)
        self.q_init   = QueryInitializer(feat_dim, d_query)
        self.layers_mri  = nn.ModuleList([
            CrossAttentionLayer(d_query, feat_dim, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.layers_trus = nn.ModuleList([
            CrossAttentionLayer(d_query, feat_dim, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.regressor_mri  = CoordRegressor(d_query, max_offset)
        self.regressor_trus = CoordRegressor(d_query, max_offset)

    def forward(self,
                feat_mri:    torch.Tensor,
                feat_trus:   torch.Tensor,
                coarse_mri:  torch.Tensor,
                coarse_trus: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feat_mri:    (B, C, H, W, D)
            feat_trus:   (B, C, H, W, D)
            coarse_mri:  (B, N_lm, 3) 特征图空间粗略坐标
            coarse_trus: (B, N_lm, 3)

        Returns:
            refined_mri:  (B, N_lm, 3) 精细化 MRI landmark 坐标（特征图空间）
            refined_trus: (B, N_lm, 3) 精细化 TRUS landmark 坐标（特征图空间）
        """
        # 1. 特征 token（带位置编码）
        tokens_mri  = self.pos_enc(feat_mri)   # (B, N_tokens, C)
        tokens_trus = self.pos_enc(feat_trus)  # (B, N_tokens, C)

        # 2. 初始化 Query：(B, N_lm, 2, d_query)
        queries_init = self.q_init(feat_mri, feat_trus, coarse_mri, coarse_trus)
        q_mri  = queries_init[:, :, 0, :]  # (B, N_lm, d_query)
        q_trus = queries_init[:, :, 1, :]  # (B, N_lm, d_query)

        # 3. L 层 Cross-Attention 细化
        for layer_mri, layer_trus in zip(self.layers_mri, self.layers_trus):
            q_mri  = layer_mri (q_mri,  tokens_mri, tokens_trus)
            q_trus = layer_trus(q_trus, tokens_trus, tokens_mri)

        # 4. 坐标回归
        refined_mri  = self.regressor_mri (q_mri,  coarse_mri)   # (B, N, 3)
        refined_trus = self.regressor_trus(q_trus, coarse_trus)  # (B, N, 3)

        return refined_mri, refined_trus


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, C, H, W, D = 2, 64, 32, 32, 16
    N_lm = 4

    feat_mri  = torch.randn(B, C, H, W, D).to(device)
    feat_trus = torch.randn(B, C, H, W, D).to(device)
    coarse_mri  = torch.rand(B, N_lm, 3).to(device) * \
                  torch.tensor([H-1, W-1, D-1], dtype=torch.float32).to(device)
    coarse_trus = torch.rand(B, N_lm, 3).to(device) * \
                  torch.tensor([H-1, W-1, D-1], dtype=torch.float32).to(device)

    icl = ICLRefinement(feat_dim=C, d_query=64, n_heads=4, n_layers=2,
                        H=H, W=W, D=D).to(device)

    n_params = sum(p.numel() for p in icl.parameters())
    print(f'ICLRefinement 参数量: {n_params/1e3:.1f}K')

    refined_mri, refined_trus = icl(feat_mri, feat_trus, coarse_mri, coarse_trus)
    print(f'refined_mri:  {refined_mri.shape}')   # (2, 4, 3)
    print(f'refined_trus: {refined_trus.shape}')  # (2, 4, 3)

    # 梯度检查
    loss = (refined_mri + refined_trus).sum()
    loss.backward()
    print('反向传播正常')
