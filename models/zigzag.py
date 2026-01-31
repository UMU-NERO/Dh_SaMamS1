# models/zigzag.py
"""
SS2D: 2D State Space Model with Zigzag Scanning

重构版 v3:
1. 移除回退实现，强制要求 mamba_ssm
2. 移除 NaN 静默替换，使用严格检查
3. 使用 numerical.py 中的工具处理数值稳定性
4. 所有约束都有数学依据
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict

# 强制要求 mamba_ssm
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False

from .numerical import (
    check_tensor,
    SSMNumericalGuard,
    NaNDetectedError,
    safe_exp
)


def _require_mamba():
    """检查 mamba_ssm 是否可用"""
    if not HAS_MAMBA:
        raise ImportError(
            "mamba_ssm is required for SS2D. "
            "Install with: pip install mamba-ssm\n"
            "Or use: pip install causal-conv1d>=1.1.0 mamba-ssm"
        )


# =============================================================================
# Zigzag Scanner
# =============================================================================

class ZigzagScan(nn.Module):
    """
    Zigzag 扫描器

    将 2D 图像按 4 个方向展平为 1D 序列，供 SSM 处理。
    方向：Top-Left, Top-Right, Bottom-Left, Bottom-Right
    """

    def __init__(self):
        super().__init__()
        self._cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_indices(self, H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """获取或创建扫描索引（带缓存）"""
        key = (H, W, str(device))

        if key not in self._cache:
            # 生成 Zigzag 索引
            indices = [[] for _ in range(H + W - 1)]
            for r in range(H):
                for c in range(W):
                    sum_idx = r + c
                    if sum_idx % 2 == 0:
                        indices[sum_idx].insert(0, (r, c))
                    else:
                        indices[sum_idx].append((r, c))

            flat_indices = [item for sublist in indices for item in sublist]
            idx_h = torch.tensor([p[0] for p in flat_indices], device=device)
            idx_w = torch.tensor([p[1] for p in flat_indices], device=device)

            # 反向索引
            perm = idx_h * W + idx_w
            inverse_perm = torch.argsort(perm)

            self._cache[key] = (idx_h, idx_w, inverse_perm)

        return self._cache[key]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, torch.Tensor]]:
        """
        前向扫描

        Args:
            x: (B, C, H, W)

        Returns:
            x_scan: (B, 4, L, C) - 4个方向的序列
            scan_info: (H, W, inverse_perm) - 用于反向还原
        """
        B, C, H, W = x.shape
        idx_h, idx_w, inv_perm = self._get_indices(H, W, x.device)

        # 4 个方向的扫描
        x_tl = x[:, :, idx_h, idx_w].permute(0, 2, 1)  # Top-Left
        x_tr = torch.flip(x, [3])[:, :, idx_h, idx_w].permute(0, 2, 1)  # Top-Right
        x_bl = torch.flip(x, [2])[:, :, idx_h, idx_w].permute(0, 2, 1)  # Bottom-Left
        x_br = torch.flip(x, [2, 3])[:, :, idx_h, idx_w].permute(0, 2, 1)  # Bottom-Right

        x_scan = torch.stack([x_tl, x_tr, x_bl, x_br], dim=1)

        return x_scan, (H, W, inv_perm)

    def inverse(self, y_scan: torch.Tensor, scan_info: Tuple[int, int, torch.Tensor]) -> torch.Tensor:
        """
        反向还原

        Args:
            y_scan: (B, 4, L, C)
            scan_info: (H, W, inverse_perm)

        Returns:
            y: (B, C, H, W)
        """
        H, W, inv_perm = scan_info
        B, K, L, C = y_scan.shape

        def seq2img(seq):
            return seq[:, inv_perm, :].permute(0, 2, 1).reshape(B, C, H, W)

        y_tl = seq2img(y_scan[:, 0])
        y_tr = torch.flip(seq2img(y_scan[:, 1]), [3])
        y_bl = torch.flip(seq2img(y_scan[:, 2]), [2])
        y_br = torch.flip(seq2img(y_scan[:, 3]), [2, 3])

        # 平均融合
        return (y_tl + y_tr + y_bl + y_br) * 0.25


# =============================================================================
# SS2D: 2D State Space Model
# =============================================================================

class SS2D(nn.Module):
    """
    2D State Space Model with Zigzag Scanning

    基于 Mamba 的 2D 视觉状态空间模型。

    Args:
        d_model: 输入/输出维度
        d_state: SSM 状态维度
        d_conv: 深度卷积核大小
        expand: 内部维度扩展因子
        dt_min: dt 最小值
        dt_max: dt 最大值
        is_style_aware: 是否启用风格感知调制
        style_dim: 风格向量维度
        strict_numerical: 严格数值检查模式
    """

    def __init__(
            self,
            d_model: int,
            d_state: int = 16,
            d_conv: int = 3,
            expand: int = 2,
            dt_min: float = 0.001,
            dt_max: float = 0.1,
            dt_init: str = "random",
            dt_scale: float = 1.0,
            dropout: float = 0.0,
            conv_bias: bool = True,
            bias: bool = False,
            is_style_aware: bool = False,
            style_dim: int = 64,
            strict_numerical: bool = True,
            device=None,
            dtype=None,
    ):
        _require_mamba()
        super().__init__()

        factory_kwargs = {"device": device, "dtype": dtype}

        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.is_style_aware = is_style_aware
        self.strict = strict_numerical

        # 数值稳定性守卫
        self.ssm_guard = SSMNumericalGuard(
            dt_min=dt_min,
            dt_max=dt_max,
            strict=strict_numerical
        )

        # 输入归一化
        self.input_norm = nn.LayerNorm(d_model)

        # 输入投影: d_model -> 2 * d_inner (分为 x 和 z)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **factory_kwargs)

        # 深度卷积（使用反射填充避免边缘伪影）
        self.conv2d = nn.Conv2d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            padding_mode='reflect',  # 避免零填充导致的边缘伪影
            groups=self.d_inner,
            bias=conv_bias,
        )
        self.act = nn.SiLU()

        # Zigzag 扫描器
        self.scanner = ZigzagScan()

        # SSM 参数投影: d_inner -> dt_rank + 2*d_state
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False, **factory_kwargs)

        # dt 投影: dt_rank -> d_inner
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        # SSM 参数 A 和 D
        # A 初始化: 使用对数参数化确保 A < 0 (衰减)
        # A = -exp(A_log)，A_log 初始化使得 A 在合理范围
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))  # A_log ∈ [0, ~2.77]

        # D: 跳跃连接
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 风格调制（可选）
        if self.is_style_aware:
            # dt 调制
            self.style_to_dt = nn.Linear(style_dim, self.d_inner, bias=False)
            # D 调制
            self.style_to_D = nn.Linear(style_dim, self.d_inner, bias=False)
            # 调制强度
            self.style_scale = nn.Parameter(torch.tensor(0.1))

            # 初始化为接近零
            nn.init.zeros_(self.style_to_dt.weight)
            nn.init.zeros_(self.style_to_D.weight)

        # dt 初始化
        self._init_dt(dt_min, dt_max, dt_init, dt_scale)

        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory_kwargs)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

        # 残差缩放
        self.residual_scale = nn.Parameter(torch.ones(1))

    def _init_dt(self, dt_min: float, dt_max: float, dt_init: str, dt_scale: float):
        """初始化 dt 参数"""
        dt_init_std = self.dt_rank ** -0.5 * dt_scale

        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

        # dt 偏置初始化
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def _selective_scan(
            self,
            u: torch.Tensor,  # (B*4, D, L)
            dt: torch.Tensor,  # (B*4, D, L)
            A: torch.Tensor,  # (D, N)
            B: torch.Tensor,  # (B*4, N, L)
            C: torch.Tensor,  # (B*4, N, L)
    ) -> torch.Tensor:
        """
        调用 mamba_ssm 的 selective_scan
        """
        # 强制 float32 避免精度问题
        with torch.amp.autocast('cuda', enabled=False):
            u_f32 = u.float()
            dt_f32 = self.ssm_guard.constrain_dt(dt.float())
            A_f32 = A.float()
            B_f32 = B.float()
            C_f32 = C.float()

            y = selective_scan_fn(
                u_f32, dt_f32, A_f32, B_f32, C_f32,
                D=None,
                z=None,
                delta_bias=None,
                delta_softplus=True
            )

            # 严格检查输出
            check_tensor(y, "selective_scan_output", strict=self.strict)

            return y.to(u.dtype)

    def forward(self, x: torch.Tensor, style_code: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播

        Args:
            x: (B, C, H, W) 输入特征图
            style_code: (B, style_dim) 风格向量（可选）

        Returns:
            (B, C, H, W) 输出特征图
        """
        B, C, H, W = x.shape
        identity = x

        # 输入检查
        check_tensor(x, "SS2D_input", strict=self.strict)

        # 输入归一化
        x_flat = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x_flat = self.input_norm(x_flat)

        # 投影
        xz = self.in_proj(x_flat).permute(0, 3, 1, 2)  # (B, 2*d_inner, H, W)
        x_inner, z = xz.chunk(2, dim=1)

        # 卷积 + 激活
        x_inner = self.act(self.conv2d(x_inner))

        # Zigzag 扫描
        x_scan, scan_info = self.scanner(x_inner)  # (B, 4, L, d_inner)

        # 准备 SSM 参数
        x_scan_flat = x_scan.view(B * 4, -1, self.d_inner)  # (B*4, L, d_inner)

        # 投影得到 dt, B, C
        x_dbl = self.x_proj(x_scan_flat)
        dt_rank_out, B_ssm, C_ssm = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )

        dt = self.dt_proj(dt_rank_out)  # (B*4, L, d_inner)

        # 风格调制
        D_val = self.D
        if self.is_style_aware and style_code is not None:
            style_code_expanded = style_code.repeat_interleave(4, dim=0)  # (B*4, style_dim)

            # 调制 dt
            dt_mod = self.style_to_dt(style_code_expanded).unsqueeze(1)  # (B*4, 1, d_inner)
            dt = dt + dt_mod * self.style_scale

            # 调制 D
            D_mod = self.style_to_D(style_code_expanded)  # (B*4, d_inner)
            D_val = D_val + D_mod * self.style_scale

        # 转置为 SSM 所需格式
        u = x_scan_flat.permute(0, 2, 1)  # (B*4, d_inner, L)
        dt = dt.permute(0, 2, 1)  # (B*4, d_inner, L)
        B_ssm = B_ssm.permute(0, 2, 1)  # (B*4, d_state, L)
        C_ssm = C_ssm.permute(0, 2, 1)  # (B*4, d_state, L)

        # A 参数
        A = -safe_exp(self.ssm_guard.constrain_A_log(self.A_log))

        # Selective Scan
        y = self._selective_scan(u, dt, A, B_ssm, C_ssm)

        # 添加 D 残差
        if self.is_style_aware and style_code is not None:
            y = y + u * D_val.unsqueeze(-1)
        else:
            y = y + u * self.D.unsqueeze(0).unsqueeze(-1)

        # 反向还原
        y = y.permute(0, 2, 1).view(B, 4, -1, self.d_inner)
        out = self.scanner.inverse(y, scan_info)  # (B, d_inner, H, W)

        # 门控
        out = out * F.silu(z)

        # 输出投影
        out = out.permute(0, 2, 3, 1)  # (B, H, W, d_inner)
        out = self.out_proj(out)
        out = self.output_norm(out)
        out = self.dropout(out)
        out = out.permute(0, 3, 1, 2)  # (B, C, H, W)

        # 残差连接
        out = identity + self.residual_scale * out

        # 输出检查
        check_tensor(out, "SS2D_output", strict=self.strict)

        return out


# =============================================================================
# 简单测试
# =============================================================================

if __name__ == '__main__':
    # 检查 mamba_ssm
    _require_mamba()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing SS2D on {device}")

    # 创建模型
    model = SS2D(
        d_model=64,
        d_state=16,
        is_style_aware=True,
        style_dim=32,
        strict_numerical=True
    ).to(device)

    # 测试输入
    x = torch.randn(2, 64, 32, 32).to(device)
    style = torch.randn(2, 32).to(device)

    # 前向传播
    try:
        out = model(x, style)
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {out.shape}")
        print(f"Output range: [{out.min():.3f}, {out.max():.3f}]")
        print(f"Output mean: {out.mean():.3f}, std: {out.std():.3f}")

        # 检查梯度
        loss = out.mean()
        loss.backward()
        print("Gradient computation: OK")

    except NaNDetectedError as e:
        print(f"NaN detected: {e}")
    except Exception as e:
        print(f"Error: {e}")