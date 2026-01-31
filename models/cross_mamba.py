# models/cross_mamba.py
"""
CrossMamba: 基于上下文学习的 Mamba 风格迁移模块 v1.0

核心原理:
    利用 Mamba 的 RNN 属性（状态记忆），采用 In-Context（上下文拼接）的方式：
    1. 将 [风格序列] 拼接到 [内容序列] 之前
    2. SSM 的隐状态 h_t 先扫过风格序列，建立对纹理、色彩的"记忆"
    3. 带着这些记忆，隐状态继续扫过内容序列，动态释放风格信息

优势:
    - 保留风格的空间细节（不压缩为全局向量）
    - 保持严格的线性复杂度 O(N+M)
    - 无需强制对齐内容和风格的分辨率

与现有模块的关系:
    - CrossMamba: 纹理迁移（空间细节）
    - FrequencyAware: 结构/纹理分离（频率域）
    - dt调制: 笔触动态（时序控制）
    - HSV调制: 色彩迁移（色彩空间）
    四者互补，各有分工
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
from typing import Optional, Tuple

# 强制要求 mamba_ssm
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False

try:
    from .numerical import check_tensor, SSMNumericalGuard, safe_exp
except ImportError:
    from numerical import check_tensor, SSMNumericalGuard, safe_exp


def _require_mamba():
    if not HAS_MAMBA:
        raise ImportError(
            "mamba_ssm is required for CrossMamba. "
            "Install with: pip install mamba-ssm"
        )


class CrossMamba(nn.Module):
    """
    CrossMamba: 基于上下文学习的 Mamba 风格迁移模块

    原理:
        [Style Sequence] + [Content Sequence] -> SSM Scan -> [Output Sequence]
        隐状态 h 携带风格信息传递给 Content。

    Args:
        dim: 特征维度
        d_state: SSM 状态维度
        d_conv: 深度卷积核大小
        expand: 内部维度扩展因子
        dt_min: dt 最小值
        dt_max: dt 最大值
        use_bidirectional: 是否使用双向扫描（提升质量，增加计算）
        strict_numerical: 严格数值检查模式
    """

    def __init__(
            self,
            dim: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            dt_min: float = 0.001,
            dt_max: float = 0.1,
            use_bidirectional: bool = True,
            dropout: float = 0.0,
            strict_numerical: bool = False,
    ):
        _require_mamba()
        super().__init__()

        self.dim = dim
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * dim)
        self.dt_rank = math.ceil(dim / 16)
        self.use_bidirectional = use_bidirectional
        self.strict = strict_numerical

        # 数值稳定性守卫
        self.ssm_guard = SSMNumericalGuard(
            dt_min=dt_min,
            dt_max=dt_max,
            strict=strict_numerical
        )

        # Token Type Embedding: 区分风格和内容
        # 0 = Style, 1 = Content
        self.token_type_embed = nn.Embedding(2, dim)

        # 输入归一化
        self.input_norm = nn.LayerNorm(dim)

        # 输入投影: dim -> 2 * d_inner (x 和 z)
        self.in_proj = nn.Linear(dim, self.d_inner * 2, bias=False)

        # 深度卷积 (因果卷积)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )

        # SSM 参数投影: d_inner -> dt_rank + 2*d_state
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)

        # dt 投影: dt_rank -> d_inner
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # 初始化 dt bias
        self._init_dt_bias(dt_min, dt_max)

        # SSM 参数 A, D
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)
        self.output_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

        # 残差缩放（初始化为较小值，稳定训练）
        self.res_scale = nn.Parameter(torch.tensor(0.1))

        # 如果使用双向，需要额外的反向参数
        if use_bidirectional:
            self.A_log_backward = nn.Parameter(torch.log(A.clone()))
            self.D_backward = nn.Parameter(torch.ones(self.d_inner))

    def _init_dt_bias(self, dt_min: float, dt_max: float):
        """初始化 dt 偏置"""
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def _selective_scan(
            self,
            u: torch.Tensor,  # (B, D, L)
            dt: torch.Tensor,  # (B, D, L)
            A: torch.Tensor,  # (D, N)
            B: torch.Tensor,  # (B, N, L)
            C: torch.Tensor,  # (B, N, L)
            D: torch.Tensor,  # (D,)
    ) -> torch.Tensor:
        """调用 mamba_ssm 的 selective_scan"""
        with torch.amp.autocast('cuda', enabled=False):
            u_f32 = u.float()
            dt_f32 = self.ssm_guard.constrain_dt(dt.float())
            A_f32 = A.float()
            B_f32 = B.float()
            C_f32 = C.float()
            D_f32 = D.float()

            y = selective_scan_fn(
                u_f32, dt_f32, A_f32, B_f32, C_f32, D_f32,
                z=None,
                delta_bias=None,
                delta_softplus=True,
                return_last_state=False
            )

            check_tensor(y, "CrossMamba_ssm_output", strict=self.strict)

            return y.to(u.dtype)

    def forward(
            self,
            content_feat: torch.Tensor,  # (B, C, H, W)
            style_feat: torch.Tensor,  # (B, C, Hs, Ws)
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            content_feat: (B, C, H, W) 内容特征图
            style_feat: (B, C, Hs, Ws) 风格特征图

        Returns:
            out: (B, C, H, W) 风格化后的内容特征
        """
        B, C, H, W = content_feat.shape
        _, _, Hs, Ws = style_feat.shape

        identity = content_feat

        # 检查输入
        check_tensor(content_feat, "CrossMamba_content_input", strict=self.strict)
        check_tensor(style_feat, "CrossMamba_style_input", strict=self.strict)

        # -----------------------------------------------------------
        # Step 1: 序列化与拼接 (Sequence Concatenation)
        # -----------------------------------------------------------
        # 展平为序列: (B, C, H, W) -> (B, H*W, C)
        content_seq = rearrange(content_feat, 'b c h w -> b (h w) c')
        style_seq = rearrange(style_feat, 'b c h w -> b (h w) c')

        L_style = style_seq.shape[1]
        L_content = content_seq.shape[1]

        # 添加 Token Type Embedding 以区分来源
        style_token = self.token_type_embed(
            torch.zeros(1, dtype=torch.long, device=content_feat.device)
        )  # (1, C)
        content_token = self.token_type_embed(
            torch.ones(1, dtype=torch.long, device=content_feat.device)
        )  # (1, C)

        style_seq = style_seq + style_token
        content_seq = content_seq + content_token

        # 拼接: [Style, Content]
        # SSM 会先处理 Style，建立状态记忆，然后处理 Content
        combined_seq = torch.cat([style_seq, content_seq], dim=1)  # (B, L_s + L_c, C)

        # 输入归一化
        combined_seq = self.input_norm(combined_seq)

        # -----------------------------------------------------------
        # Step 2: Mamba SSM 处理
        # -----------------------------------------------------------
        # 投影: (B, L, C) -> (B, L, 2*D)
        xz = self.in_proj(combined_seq)
        x, z = xz.chunk(2, dim=-1)  # 各 (B, L, D)

        # Conv1d 处理 (因果卷积)
        x = x.transpose(1, 2)  # (B, D, L)
        x = self.conv1d(x)[:, :, :combined_seq.shape[1]]  # 截断到原长度
        x = x.transpose(1, 2)  # (B, L, D)
        x = F.silu(x)

        # SSM 参数投影
        ssm_params = self.x_proj(x)  # (B, L, dt_rank + 2*d_state)
        dt_rank_out, B_ssm, C_ssm = torch.split(
            ssm_params, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )

        dt = self.dt_proj(dt_rank_out)  # (B, L, D)

        # 转置为 SSM 所需格式
        u = x.transpose(1, 2)  # (B, D, L)
        dt = dt.transpose(1, 2)  # (B, D, L)
        B_ssm = B_ssm.transpose(1, 2)  # (B, N, L)
        C_ssm = C_ssm.transpose(1, 2)  # (B, N, L)

        # A 参数 (负数确保衰减)
        A = -safe_exp(self.ssm_guard.constrain_A_log(self.A_log))

        # 前向扫描
        y_forward = self._selective_scan(u, dt, A, B_ssm, C_ssm, self.D)

        # 双向扫描（可选）
        if self.use_bidirectional:
            # 反向扫描
            u_flip = u.flip(-1)
            dt_flip = dt.flip(-1)
            B_flip = B_ssm.flip(-1)
            C_flip = C_ssm.flip(-1)

            A_backward = -safe_exp(self.ssm_guard.constrain_A_log(self.A_log_backward))
            y_backward = self._selective_scan(u_flip, dt_flip, A_backward, B_flip, C_flip, self.D_backward)
            y_backward = y_backward.flip(-1)

            # 融合前向和后向
            y = (y_forward + y_backward) * 0.5
        else:
            y = y_forward

        # 转回 (B, L, D)
        y = y.transpose(1, 2)

        # 门控
        y = y * F.silu(z)

        # 输出投影
        out = self.out_proj(y)
        out = self.output_norm(out)
        out = self.dropout(out)

        # -----------------------------------------------------------
        # Step 3: 分离与恢复 (Split and Reshape)
        # -----------------------------------------------------------
        # 只取 Content 部分的输出（已经集成了 Style 的上下文信息）
        out_content = out[:, L_style:, :]  # (B, L_content, C)

        # 恢复空间维度
        out_content = rearrange(out_content, 'b (h w) c -> b c h w', h=H, w=W)

        # 残差连接
        out_content = identity + self.res_scale * out_content

        check_tensor(out_content, "CrossMamba_output", strict=self.strict)

        return out_content


class CrossMambaBlock(nn.Module):
    """
    CrossMamba 块（带 MLP）

    完整的 Transformer-style 块：
        x -> CrossMamba(style) -> + -> LayerNorm -> MLP -> + -> out
        |__________________________|   |___________________|

    Args:
        dim: 特征维度
        d_state: SSM 状态维度
        mlp_ratio: MLP 隐藏层扩展比例
        其他参数同 CrossMamba
    """

    def __init__(
            self,
            dim: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            mlp_ratio: float = 4.0,
            use_bidirectional: bool = True,
            dropout: float = 0.0,
            strict_numerical: bool = False,
    ):
        super().__init__()

        self.cross_mamba = CrossMamba(
            dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            use_bidirectional=use_bidirectional,
            dropout=dropout,
            strict_numerical=strict_numerical,
        )

        self.norm = nn.LayerNorm(dim)

        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

        self.mlp_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
            self,
            content_feat: torch.Tensor,
            style_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            content_feat: (B, C, H, W)
            style_feat: (B, C, Hs, Ws)
        Returns:
            out: (B, C, H, W)
        """
        # CrossMamba (已包含残差)
        x = self.cross_mamba(content_feat, style_feat)

        # MLP
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x_flat = self.norm(x_flat)
        x_mlp = self.mlp(x_flat)
        x_mlp = x_mlp.permute(0, 3, 1, 2)  # (B, C, H, W)

        out = x + self.mlp_scale * x_mlp

        return out


# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    _require_mamba()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing CrossMamba on {device}")
    print("=" * 60)

    # 测试配置
    B, C = 2, 96
    H, W = 32, 32  # 内容特征尺寸
    Hs, Ws = 16, 16  # 风格特征尺寸（可以不同）

    # 创建模型
    model = CrossMamba(
        dim=C,
        d_state=16,
        expand=2,
        use_bidirectional=True,
        strict_numerical=False,
    ).to(device)

    # 统计参数
    params = sum(p.numel() for p in model.parameters())
    print(f"CrossMamba parameters: {params / 1e6:.2f}M")

    # 测试输入
    content = torch.randn(B, C, H, W, device=device)
    style = torch.randn(B, C, Hs, Ws, device=device)

    print(f"\nInput shapes:")
    print(f"  Content: {content.shape}")
    print(f"  Style: {style.shape}")

    # 前向传播
    with torch.no_grad():
        output = model(content, style)

    print(f"\nOutput shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    print(f"Output mean: {output.mean():.3f}, std: {output.std():.3f}")

    # 梯度测试
    print("\nTesting gradient flow...")
    content.requires_grad_(True)
    style.requires_grad_(True)
    output = model(content, style)
    loss = output.mean()
    loss.backward()

    print(f"  Content gradient norm: {content.grad.norm().item():.4f}")
    print(f"  Style gradient norm: {style.grad.norm().item():.4f}")

    # 测试 CrossMambaBlock
    print("\n" + "=" * 60)
    print("Testing CrossMambaBlock...")

    block = CrossMambaBlock(
        dim=C,
        d_state=16,
        mlp_ratio=4.0,
        use_bidirectional=True,
    ).to(device)

    params = sum(p.numel() for p in block.parameters())
    print(f"CrossMambaBlock parameters: {params / 1e6:.2f}M")

    content = torch.randn(B, C, H, W, device=device, requires_grad=True)
    style = torch.randn(B, C, Hs, Ws, device=device)

    output = block(content, style)
    print(f"Block output shape: {output.shape}")

    loss = output.mean()
    loss.backward()
    print(f"Block gradient flow: OK")

    print("\n" + "=" * 60)
    print("✓ All CrossMamba tests passed!")