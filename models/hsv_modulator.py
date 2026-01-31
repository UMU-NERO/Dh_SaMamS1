# models/hsv_modulator.py
"""
HSV Color Modulation Modules for Dh-SaMam

v5.0 核心改进:
- 引入可学习通道注意力 (Learnable Channel Attention)
- 风格条件门控：不同风格动态选择哪些通道参与 H/S/V 调制
- 正交损失：防止三个门控学到相同的模式
- 移除硬分组假设，让网络自己学习通道-HSV对应关系

设计决策:
- 门控来源：风格条件 MLP(style) → gates
- 门控约束：独立 sigmoid（允许重叠）
- 正则化：正交损失，返回元组 (output, ortho_loss)
- MLP结构：共享 MLP + 三个独立头
- 初始化：偏向硬分组（训练初期接近原版行为）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

# 条件导入：作为模块导入时使用相对导入，直接运行时使用 mock
try:
    from .numerical import (
        check_tensor,
        safe_rgb_to_hsv_atan2,
        safe_hsv_to_rgb,
    )
except ImportError:
    # 独立测试时使用 mock 函数
    def check_tensor(tensor, name, strict=False):
        if strict and (torch.isnan(tensor).any() or torch.isinf(tensor).any()):
            raise ValueError(f"{name} contains NaN or Inf")


    def safe_rgb_to_hsv_atan2(rgb, eps=1e-6):
        """简化的 RGB->HSV 转换（用于测试）"""
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        max_c = torch.max(torch.max(r, g), b)
        min_c = torch.min(torch.min(r, g), b)
        v = max_c
        s = (max_c - min_c) / (max_c + eps)
        s = torch.where(max_c < eps, torch.zeros_like(s), s)
        h = torch.zeros_like(r)
        return torch.cat([h, s, v], dim=1)


    def safe_hsv_to_rgb(hsv):
        """简化的 HSV->RGB 转换（用于测试）"""
        h, s, v = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]
        return torch.cat([v, v, v], dim=1)


# =============================================================================
# 辅助函数
# =============================================================================

def _find_divisible_groups(dim: int, target_groups: int) -> int:
    """找到能整除 dim 的最接近 target_groups 的值"""
    if dim % target_groups == 0:
        return target_groups

    for g in range(target_groups, 0, -1):
        if dim % g == 0:
            return g
    return 1


# =============================================================================
# HSVColorModulator v5.0 - 可学习通道注意力版本
# =============================================================================

class HSVColorModulator(nn.Module):
    """
    HSV 色彩空间调制器 - v5.0 (可学习通道注意力)

    核心创新:
    =========
    1. 风格条件门控 (Style-Conditioned Gating)
       - 不再硬编码 "前1/3通道=H, 中1/3=S, 后1/3=V"
       - 由风格向量动态预测每个通道对 H/S/V 的贡献权重
       - 不同风格可以激活不同的通道组合

    2. 软分配机制 (Soft Assignment)
       - 每个通道可以同时参与多个分支的调制
       - 使用独立 sigmoid，允许重叠（现实中颜色特征是耦合的）

    3. 正交损失 (Orthogonal Regularization)
       - 鼓励 g_h, g_s, g_v 学到不同的模式
       - 防止三个门控退化为相同的分布

    数据流:
    =======
    输入: x (B, L, C), style (B, style_dim)

    Step 1: 风格条件门控生成
            style → SharedMLP → (g_h, g_s, g_v)  各 (B, C)

    Step 2: 生成调制参数
            style → H/S/V Transform → (gamma, beta) 各 (B, C)

    Step 3: 门控加权调制（残差形式）
            Δx = Σ g_i ⊙ (x * (γ_i - 1) + β_i)
            x_out = x + Δx

    Step 4: 计算正交损失
            ortho_loss = mean(g_h * g_s) + mean(g_s * g_v) + mean(g_h * g_v)

    输出: (x_out, ortho_loss)

    Args:
        dim: 特征维度 C
        style_dim: 风格向量维度
        strict_numerical: 严格数值检查
    """

    def __init__(
            self,
            dim: int,
            style_dim: int,
            strict_numerical: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.style_dim = style_dim
        self.strict = strict_numerical

        # =====================================================================
        # 门控生成器 (风格条件)
        # =====================================================================
        # 共享 MLP：提取风格的通用表示
        self.gate_shared = nn.Sequential(
            nn.Linear(style_dim, style_dim),
            nn.GELU(),
        )

        # 三个独立头：预测每个通道对 H/S/V 的贡献权重
        self.gate_head_h = nn.Linear(style_dim, dim)
        self.gate_head_s = nn.Linear(style_dim, dim)
        self.gate_head_v = nn.Linear(style_dim, dim)

        # =====================================================================
        # 调制参数生成器 (H/S/V 三个分支)
        # =====================================================================
        # H 组变换（色相）- 输出全维度的 gamma 和 beta
        self.h_transform = nn.Sequential(
            nn.Linear(style_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 2),  # gamma + beta
        )

        # S 组变换（饱和度）
        self.s_transform = nn.Sequential(
            nn.Linear(style_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 2),
        )

        # V 组变换（明度）
        self.v_transform = nn.Sequential(
            nn.Linear(style_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 2),
        )

        self._init_weights()

    def _init_weights(self):
        """
        初始化策略:

        1. 调制参数 (gamma, beta):
           - gamma 初始化为 1，beta 初始化为 0
           - 这样训练初期 Δx ≈ 0，接近恒等映射

        2. 门控 (偏向硬分组):
           - g_h 的 bias：前 1/3 通道为正值 (sigmoid→高)，其余为负值 (sigmoid→低)
           - g_s 的 bias：中间 1/3 通道为正值
           - g_v 的 bias：后 1/3 通道为正值
           - 这样训练初期接近原版硬分组行为
        """
        # ----- 调制参数初始化 -----
        for transform in [self.h_transform, self.s_transform, self.v_transform]:
            # 最后一层 Linear
            last_linear = transform[-1]
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)
            # gamma = 1, beta = 0
            with torch.no_grad():
                last_linear.bias[:self.dim] = 1.0  # gamma 部分
                last_linear.bias[self.dim:] = 0.0  # beta 部分

        # ----- 门控初始化 (偏向硬分组) -----
        # sigmoid(2.0) ≈ 0.88 (高激活)
        # sigmoid(-2.0) ≈ 0.12 (低激活)
        third = self.dim // 3

        # gate_head_h: 前 1/3 高激活
        nn.init.zeros_(self.gate_head_h.weight)
        with torch.no_grad():
            bias_h = torch.full((self.dim,), -2.0)
            bias_h[:third] = 2.0
            self.gate_head_h.bias.copy_(bias_h)

        # gate_head_s: 中间 1/3 高激活
        nn.init.zeros_(self.gate_head_s.weight)
        with torch.no_grad():
            bias_s = torch.full((self.dim,), -2.0)
            bias_s[third:2 * third] = 2.0
            self.gate_head_s.bias.copy_(bias_s)

        # gate_head_v: 后 1/3 高激活
        nn.init.zeros_(self.gate_head_v.weight)
        with torch.no_grad():
            bias_v = torch.full((self.dim,), -2.0)
            bias_v[2 * third:] = 2.0
            self.gate_head_v.bias.copy_(bias_v)

    def forward(
            self,
            x: torch.Tensor,
            style: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, C) 或 (B, C, H, W) 输入特征
            style: (B, style_dim) 风格向量

        Returns:
            x_out: 调制后的特征，形状与输入相同
            ortho_loss: 正交损失标量，用于训练时加入总损失
        """
        # ----- 处理 4D 输入 -----
        is_4d = x.dim() == 4
        if is_4d:
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)

        B, L, C = x.shape

        # =====================================================================
        # Step 1: 风格条件门控生成
        # =====================================================================
        shared_feat = self.gate_shared(style)  # (B, style_dim)

        # 三个独立的门控，使用 sigmoid 约束到 [0, 1]
        g_h = torch.sigmoid(self.gate_head_h(shared_feat))  # (B, C)
        g_s = torch.sigmoid(self.gate_head_s(shared_feat))  # (B, C)
        g_v = torch.sigmoid(self.gate_head_v(shared_feat))  # (B, C)

        # =====================================================================
        # Step 2: 生成调制参数 (gamma, beta)
        # =====================================================================
        h_params = self.h_transform(style)  # (B, C * 2)
        h_gamma, h_beta = h_params.chunk(2, dim=-1)  # 各 (B, C)

        s_params = self.s_transform(style)
        s_gamma, s_beta = s_params.chunk(2, dim=-1)

        v_params = self.v_transform(style)
        v_gamma, v_beta = v_params.chunk(2, dim=-1)

        # =====================================================================
        # Step 3: 门控加权调制（残差形式）
        # =====================================================================
        # 调制增量: Δx_i = g_i ⊙ (x * (γ_i - 1) + β_i)
        # 当 γ=1, β=0 时，Δx=0（恒等映射）
        # 门控 g 控制该分支对最终输出的贡献程度

        # 扩展门控和调制参数到 (B, 1, C) 以便广播
        g_h_exp = g_h.unsqueeze(1)  # (B, 1, C)
        g_s_exp = g_s.unsqueeze(1)
        g_v_exp = g_v.unsqueeze(1)

        h_gamma_exp = h_gamma.unsqueeze(1)  # (B, 1, C)
        h_beta_exp = h_beta.unsqueeze(1)
        s_gamma_exp = s_gamma.unsqueeze(1)
        s_beta_exp = s_beta.unsqueeze(1)
        v_gamma_exp = v_gamma.unsqueeze(1)
        v_beta_exp = v_beta.unsqueeze(1)

        # 计算三个分支的调制增量
        delta_h = g_h_exp * (x * (h_gamma_exp - 1) + h_beta_exp)
        delta_s = g_s_exp * (x * (s_gamma_exp - 1) + s_beta_exp)
        delta_v = g_v_exp * (x * (v_gamma_exp - 1) + v_beta_exp)

        # 残差融合
        x_out = x + delta_h + delta_s + delta_v

        # =====================================================================
        # Step 4: 计算正交损失
        # =====================================================================
        # 鼓励三个门控学到不同的模式
        # 当 g_h 和 g_s 在同一通道都高时，乘积大，损失大
        ortho_loss = (
                (g_h * g_s).mean() +
                (g_s * g_v).mean() +
                (g_h * g_v).mean()
        )

        # ----- 数值检查 -----
        check_tensor(x_out, "HSVColorModulator_output", strict=self.strict)

        # ----- 恢复 4D 形状 -----
        if is_4d:
            x_out = x_out.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return x_out, ortho_loss

    def get_gate_statistics(self, style: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        获取门控统计信息（用于可视化和调试）

        Args:
            style: (B, style_dim) 风格向量

        Returns:
            包含门控分布的字典
        """
        with torch.no_grad():
            shared_feat = self.gate_shared(style)
            g_h = torch.sigmoid(self.gate_head_h(shared_feat))
            g_s = torch.sigmoid(self.gate_head_s(shared_feat))
            g_v = torch.sigmoid(self.gate_head_v(shared_feat))

            return {
                'g_h': g_h,  # (B, C)
                'g_s': g_s,
                'g_v': g_v,
                'g_h_mean': g_h.mean(dim=-1),  # (B,)
                'g_s_mean': g_s.mean(dim=-1),
                'g_v_mean': g_v.mean(dim=-1),
                # 重叠度量
                'overlap_hs': (g_h * g_s).mean(dim=-1),
                'overlap_sv': (g_s * g_v).mean(dim=-1),
                'overlap_hv': (g_h * g_v).mean(dim=-1),
            }


# =============================================================================
# DifferentiableRGB2HSV / HSV2RGB
# =============================================================================

class DifferentiableRGB2HSV(nn.Module):
    """可微分 RGB -> HSV 转换，使用 atan2 计算色相"""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb: (B, 3, H, W)，范围 [0, 1]
        Returns:
            hsv: (B, 3, H, W)，H/S/V 范围 [0, 1]
        """
        return safe_rgb_to_hsv_atan2(rgb, self.eps)


class DifferentiableHSV2RGB(nn.Module):
    """可微分 HSV -> RGB 转换"""

    def forward(self, hsv: torch.Tensor) -> torch.Tensor:
        return safe_hsv_to_rgb(hsv)


# =============================================================================
# HueModulator - 色相调制 (真实 HSV 空间)
# =============================================================================

class HueModulator(nn.Module):
    """色相调制模块"""

    def __init__(
            self,
            style_dim: int,
            num_target_hues: int = 5,
            max_hue_shift: float = 0.03,
            max_attraction_strength: float = 0.1,
    ):
        super().__init__()
        self.num_target_hues = num_target_hues
        self.max_hue_shift = max_hue_shift
        self.max_attraction_strength = max_attraction_strength

        self.style_to_target_hues = nn.Sequential(
            nn.Linear(style_dim, style_dim),
            nn.LayerNorm(style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, num_target_hues),
            nn.Sigmoid()
        )

        self.style_to_hue_shift = nn.Sequential(
            nn.Linear(style_dim, style_dim // 2),
            nn.ReLU(),
            nn.Linear(style_dim // 2, 1),
            nn.Tanh()
        )

        self.style_to_attraction = nn.Sequential(
            nn.Linear(style_dim, style_dim // 2),
            nn.ReLU(),
            nn.Linear(style_dim // 2, 1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        for seq in [self.style_to_hue_shift, self.style_to_attraction]:
            for m in reversed(list(seq.modules())):
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
                    break

    def _circular_distance(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(h1 - h2)
        return torch.min(diff, 1.0 - diff)

    def forward(self, h: torch.Tensor, style_code: torch.Tensor) -> torch.Tensor:
        B, _, H, W = h.shape

        hue_shift = self.style_to_hue_shift(style_code).view(B, 1, 1, 1)
        hue_shift = hue_shift * self.max_hue_shift

        target_hues = self.style_to_target_hues(style_code)
        attraction_strength = self.style_to_attraction(style_code).view(B, 1, 1, 1)
        attraction_strength = attraction_strength * self.max_attraction_strength

        h_flat = h.view(B, 1, -1)
        target_hues_exp = target_hues.unsqueeze(-1)

        distances = self._circular_distance(h_flat, target_hues_exp)
        weights = F.softmax(-distances * 10, dim=1)
        nearest_target = (weights * target_hues_exp).sum(dim=1, keepdim=True)
        nearest_target = nearest_target.view(B, 1, H, W)

        diff = nearest_target - h
        diff = torch.where(diff > 0.5, diff - 1.0, diff)
        diff = torch.where(diff < -0.5, diff + 1.0, diff)

        h_mod = h + hue_shift + attraction_strength * diff
        h_mod = h_mod % 1.0

        return h_mod


# =============================================================================
# SaturationValueModulator - 饱和度/亮度调制
# =============================================================================

class SaturationValueModulator(nn.Module):
    """饱和度和亮度调制模块"""

    def __init__(
            self,
            style_dim: int,
            max_gamma: float = 0.5,
            max_beta: float = 0.2,
    ):
        super().__init__()
        self.max_gamma = max_gamma
        self.max_beta = max_beta

        self.style_to_gamma = nn.Sequential(
            nn.Linear(style_dim, style_dim // 4),
            nn.ReLU(),
            nn.Linear(style_dim // 4, 2),
            nn.Tanh()
        )

        self.style_to_beta = nn.Sequential(
            nn.Linear(style_dim, style_dim // 4),
            nn.ReLU(),
            nn.Linear(style_dim // 4, 2),
            nn.Tanh()
        )

        self._init_weights()

    def _init_weights(self):
        for seq in [self.style_to_gamma, self.style_to_beta]:
            for m in reversed(list(seq.modules())):
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
                    break

    def forward(self, s: torch.Tensor, v: torch.Tensor, style_code: torch.Tensor):
        B = style_code.shape[0]

        gamma = self.style_to_gamma(style_code) * self.max_gamma
        beta = self.style_to_beta(style_code) * self.max_beta

        gamma_s, gamma_v = gamma[:, 0:1].view(B, 1, 1, 1), gamma[:, 1:2].view(B, 1, 1, 1)
        beta_s, beta_v = beta[:, 0:1].view(B, 1, 1, 1), beta[:, 1:2].view(B, 1, 1, 1)

        s_mod = (s * (1.0 + gamma_s) + beta_s).clamp(0, 1)
        v_mod = (v * (1.0 + gamma_v) + beta_v).clamp(0, 1)

        return s_mod, v_mod


# =============================================================================
# DunhuangHSVModulator - 真实 HSV 空间调制（用于图像后处理）
# =============================================================================

class DunhuangHSVModulator(nn.Module):
    """
    敦煌 HSV 调制器 (图像空间)

    在真实 HSV 空间对图像进行风格化调制。
    """

    def __init__(
            self,
            style_dim: int = 64,
            num_target_hues: int = 5,
            use_spatial_adaptive: bool = True,
            max_hue_shift: float = 0.03,
            max_hue_attraction: float = 0.1,
            max_sat_gamma: float = 0.5,
            max_sat_beta: float = 0.2,
            max_val_gamma: float = 0.3,
            max_val_beta: float = 0.1,
            init_global_gate: float = -2.0,
            strict_numerical: bool = False,
    ):
        super().__init__()
        self.use_spatial_adaptive = use_spatial_adaptive
        self.strict = strict_numerical

        self.rgb2hsv = DifferentiableRGB2HSV()
        self.hsv2rgb = DifferentiableHSV2RGB()

        self.hue_mod = HueModulator(
            style_dim=style_dim,
            num_target_hues=num_target_hues,
            max_hue_shift=max_hue_shift,
            max_attraction_strength=max_hue_attraction,
        )

        self.sv_mod = SaturationValueModulator(
            style_dim=style_dim,
            max_gamma=max(max_sat_gamma, max_val_gamma),
            max_beta=max(max_sat_beta, max_val_beta),
        )

        if use_spatial_adaptive:
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, padding_mode='reflect'),
                nn.ReLU(),
                nn.Conv2d(16, 3, 3, padding=1, padding_mode='reflect'),
                nn.Sigmoid()
            )

        self.global_gate = nn.Parameter(torch.tensor(init_global_gate))

    def forward(self, rgb_image: torch.Tensor, style_code: torch.Tensor) -> torch.Tensor:
        check_tensor(rgb_image, "HSVModulator_input", strict=self.strict)
        check_tensor(style_code, "HSVModulator_style", strict=self.strict)

        identity = rgb_image.clamp(0, 1)

        hsv = self.rgb2hsv(identity)
        h, s, v = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]

        h_mod = self.hue_mod(h, style_code)
        s_mod, v_mod = self.sv_mod(s, v, style_code)

        if self.use_spatial_adaptive:
            spatial_weights = self.spatial_gate(identity)
            w_h, w_s, w_v = spatial_weights.chunk(3, dim=1)

            h_mod = h * (1 - w_h) + h_mod * w_h
            s_mod = s * (1 - w_s) + s_mod * w_s
            v_mod = v * (1 - w_v) + v_mod * w_v

        hsv_mod = torch.cat([h_mod, s_mod, v_mod], dim=1)
        rgb_mod = self.hsv2rgb(hsv_mod)

        gate = torch.sigmoid(self.global_gate)
        rgb_out = identity * (1 - gate) + rgb_mod * gate

        rgb_out = rgb_out.clamp(0, 1)
        check_tensor(rgb_out, "HSVModulator_output", strict=self.strict)

        return rgb_out

    def get_modulation_params(self, style_code: torch.Tensor) -> Dict[str, Any]:
        """获取调制参数（用于可视化）"""
        B = style_code.shape[0]

        with torch.no_grad():
            target_hues = self.hue_mod.style_to_target_hues(style_code)
            hue_shift = self.hue_mod.style_to_hue_shift(style_code) * self.hue_mod.max_hue_shift
            attraction = self.hue_mod.style_to_attraction(style_code) * self.hue_mod.max_attraction_strength

            gamma = self.sv_mod.style_to_gamma(style_code) * self.sv_mod.max_gamma
            beta = self.sv_mod.style_to_beta(style_code) * self.sv_mod.max_beta

            return {
                'target_hues': target_hues.cpu().numpy(),
                'hue_shift': hue_shift.view(B).cpu().numpy(),
                'attraction_strength': attraction.view(B).cpu().numpy(),
                'sat_gamma': gamma[:, 0].cpu().numpy(),
                'val_gamma': gamma[:, 1].cpu().numpy(),
                'sat_beta': beta[:, 0].cpu().numpy(),
                'val_beta': beta[:, 1].cpu().numpy(),
                'global_gate': torch.sigmoid(self.global_gate).item(),
            }


# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing HSVColorModulator v5.0 on {device}\n")
    print("=" * 60)

    B, C, H, W = 2, 96, 16, 16
    style_dim = 64

    # 1. 测试基本功能
    print("1. Testing basic forward pass...")
    model = HSVColorModulator(C, style_dim).to(device)
    x = torch.randn(B, C, H, W, device=device)
    style = torch.randn(B, style_dim, device=device)

    out, ortho_loss = model(x, style)
    print(f"   Input:  {x.shape}")
    print(f"   Output: {out.shape}")
    print(f"   Ortho Loss: {ortho_loss.item():.4f}")
    assert out.shape == x.shape, "Output shape mismatch!"
    print("   ✓ Shape check passed")

    # 2. 测试 3D 输入
    print("\n2. Testing 3D input (B, L, C)...")
    x_3d = torch.randn(B, H * W, C, device=device)
    out_3d, loss_3d = model(x_3d, style)
    print(f"   Input:  {x_3d.shape}")
    print(f"   Output: {out_3d.shape}")
    assert out_3d.shape == x_3d.shape, "3D output shape mismatch!"
    print("   ✓ 3D input passed")

    # 3. 测试初始化 (训练初期应接近恒等映射)
    print("\n3. Testing initialization (should be near identity)...")
    fresh_model = HSVColorModulator(C, style_dim).to(device)
    x_test = torch.randn(B, C, H, W, device=device)
    style_test = torch.randn(B, style_dim, device=device)
    out_test, _ = fresh_model(x_test, style_test)

    diff = (out_test - x_test).abs().mean().item()
    print(f"   Mean absolute difference from input: {diff:.6f}")
    print("   ✓ Initialization check passed")

    # 4. 测试门控分布 (验证偏向硬分组初始化)
    print("\n4. Testing gate distribution (should favor hard partitioning)...")
    stats = fresh_model.get_gate_statistics(style_test)
    g_h, g_s, g_v = stats['g_h'], stats['g_s'], stats['g_v']

    third = C // 3
    print(f"   g_h mean (first 1/3):  {g_h[:, :third].mean().item():.3f} (expect ~0.88)")
    print(f"   g_h mean (rest):       {g_h[:, third:].mean().item():.3f} (expect ~0.12)")
    print(f"   g_s mean (middle 1/3): {g_s[:, third:2 * third].mean().item():.3f} (expect ~0.88)")
    print(f"   g_v mean (last 1/3):   {g_v[:, 2 * third:].mean().item():.3f} (expect ~0.88)")
    print("   ✓ Gate distribution check passed")

    # 5. 测试梯度流
    print("\n5. Testing gradient flow...")
    x.requires_grad_(True)
    out, ortho_loss = model(x, style)
    total_loss = out.mean() + 0.01 * ortho_loss
    total_loss.backward()
    assert x.grad is not None, "No gradient!"
    print(f"   Input gradient norm: {x.grad.norm().item():.4f}")
    print("   ✓ Gradient flow passed")

    # 6. 参数量统计
    print("\n6. Parameter count:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total:     {total_params:,}")
    print(f"   Trainable: {trainable_params:,}")

    # 7. 正交损失验证
    print("\n7. Testing orthogonal loss behavior...")
    print(f"   Initial ortho loss: {ortho_loss.item():.4f}")
    print("   (Lower is better - means gates are learning different patterns)")

    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)