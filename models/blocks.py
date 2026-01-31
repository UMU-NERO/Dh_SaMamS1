# models/blocks.py
"""
Dh-SaMam Building Blocks v4.1

本文件定义了构建 Dh-SaMam 网络的基础模块。

主要包含:
1. MLP: 标准的多层感知机，用于特征变换
2. VSSMBlock: 编码器使用的基础块（用于提取特征，不含风格调制）
3. DunhuangS7Block: 解码器使用的核心块（包含 dt 调制和 HSV 调制两大创新）

v4.1 更新:
- 适配 HSVColorModulator v5.0 接口（移除 num_groups，处理 ortho_loss 返回值）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable, Tuple

from .numerical import check_tensor
from .hsv_modulator import HSVColorModulator
from .zigzag import SS2D


# =============================================================================
# MLP 模块
# =============================================================================

class MLP(nn.Module):
    """
    多层感知机 (Feed-Forward Network)

    用于 Transformer 或 Mamba 块的末端，增加模型的非线性变换能力。
    结构: Linear -> GELU -> Dropout -> Linear -> Dropout
    """

    def __init__(
            self,
            in_features: int,
            hidden_features: Optional[int] = None,
            out_features: Optional[int] = None,
            dropout: float = 0.0,
    ):
        super().__init__()

        hidden_features = hidden_features or in_features * 4
        out_features = out_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


# =============================================================================
# VSSMBlock - 编码器块
# =============================================================================

class VSSMBlock(nn.Module):
    """
    Vision State Space Model Block (用于编码器)

    编码器的基本单元，用于提取内容图像或风格图像的特征。
    编码器不需要风格调制，只做特征提取。

    结构: Input -> Norm -> SS2D -> Residual -> Norm -> MLP -> Residual -> Output
    """

    def __init__(
            self,
            dim: int,
            ssm_dim: int = 16,
            mlp_ratio: float = 4.0,
            dropout: float = 0.0,
            drop_path: float = 0.0,
            strict_numerical: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.strict = strict_numerical

        self.norm1 = nn.LayerNorm(dim)

        # SS2D: 2D State Space Model with Zigzag Scanning
        self.mixer = SS2D(
            d_model=dim,
            d_state=ssm_dim,
            dropout=dropout,
            is_style_aware=False,  # 编码器不需要风格感知
            strict_numerical=strict_numerical,
        )

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout=dropout)

        # 残差缩放因子
        self.res_scale1 = nn.Parameter(torch.ones(1))
        self.res_scale2 = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Block 1: SS2D
        shortcut = x
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2)

        x_mix = self.mixer(x_norm)
        x = shortcut + self.res_scale1 * x_mix

        # Block 2: MLP
        shortcut = x
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm2(x_norm)
        x_mlp = self.mlp(x_norm)
        x_mlp = x_mlp.permute(0, 3, 1, 2)

        x = shortcut + self.res_scale2 * x_mlp

        check_tensor(x, "VSSMBlock_output", strict=self.strict)

        return x


# =============================================================================
# DunhuangS7Block - 解码器块（核心创新）
# =============================================================================

class DunhuangS7Block(nn.Module):
    """
    Dunhuang Style-aware S7 Block (用于解码器)

    核心创新的实现位置，将风格信息深度注入到生成过程中。

    创新点 1: Style-aware SS2D (dt 调制)
        - 利用风格向量预测 SSM 方程中的 dt (时间步长)
        - 不同艺术风格对应不同的信息传播速率
        - 这是 Mamba/SSM 架构独有的特性

    创新点 2: HSVColorModulator (HSV 色彩调制) - v5.0
        - 可学习通道注意力，动态预测每个通道对 H/S/V 的贡献
        - 风格条件门控：不同风格激活不同的通道组合
        - 返回正交损失用于训练正则化

    架构:
        Input -> Norm -> SS2D(dt调制) -> HSVMod -> + -> Output
          |                                       ↑
          └─────────── Residual ──────────────────┘

    Args:
        dim: 特征维度
        ssm_dim: SSM 状态维度
        representation_dim: 风格向量维度
        use_hsv_modulator: 是否使用 HSV 调制（创新点2）
        use_color_gate: 兼容旧接口
        use_style_aware: 是否使用风格感知 SS2D（创新点1）
        modulate_dt: 是否启用 dt 调制
    """

    def __init__(
            self,
            dim: int,
            ssm_dim: int = 16,
            representation_dim: int = 64,
            use_hsv_modulator: bool = True,
            use_color_gate: bool = True,
            use_style_aware: bool = True,
            modulate_dt: bool = True,
            modulate_D: bool = False,  # 已废弃
            dropout: float = 0.0,
            strict_numerical: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.use_hsv_modulator = use_hsv_modulator or use_color_gate
        self.use_style_aware = use_style_aware and modulate_dt
        self.strict = strict_numerical

        self.norm = nn.LayerNorm(dim)

        # 创新点 1: Style-aware SS2D
        self.mixer = SS2D(
            d_model=dim,
            d_state=ssm_dim,
            dropout=dropout,
            is_style_aware=self.use_style_aware,
            style_dim=representation_dim,
            strict_numerical=strict_numerical,
        )

        # 创新点 2: HSV 色彩调制 (v5.0 - 可学习通道注意力)
        if self.use_hsv_modulator:
            self.hsv_mod = HSVColorModulator(
                dim=dim,
                style_dim=representation_dim,
                strict_numerical=strict_numerical,
            )
        else:
            self.hsv_mod = None

        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)
        self.output_norm = nn.LayerNorm(dim)

        # 存储正交损失（用于训练时获取）
        self._ortho_loss = None

    def forward(
            self,
            x: torch.Tensor,
            style_code: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) 内容特征
            style_code: (B, style_dim) 风格向量

        Returns:
            out: (B, C, H, W) 调制后的特征

        Note:
            正交损失存储在 self._ortho_loss 中，可通过 get_ortho_loss() 获取
        """
        B, C, H, W = x.shape
        identity = x

        # Pre-norm
        x_in = x.permute(0, 2, 3, 1)
        x_in = self.norm(x_in)
        x_in = x_in.permute(0, 3, 1, 2)

        # 创新点 1: Style-aware SS2D (dt 调制)
        if self.use_style_aware:
            x_out = self.mixer(x_in, style_code=style_code)
        else:
            x_out = self.mixer(x_in)

        # 创新点 2: HSV 色彩调制 (v5.0)
        if self.hsv_mod is not None:
            x_flat = x_out.permute(0, 2, 3, 1).reshape(B, H * W, C)
            # v5.0 返回 (output, ortho_loss) 元组
            x_flat, self._ortho_loss = self.hsv_mod(x_flat, style_code)
            x_out = x_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)
        else:
            self._ortho_loss = torch.tensor(0.0, device=x.device)

        # 输出归一化
        x_out = x_out.permute(0, 2, 3, 1)
        x_out = self.output_norm(x_out)
        x_out = x_out.permute(0, 3, 1, 2)

        # 残差连接
        out = identity + self.res_scale * x_out

        check_tensor(out, "DunhuangS7Block_output", strict=self.strict)

        return out

    def get_ortho_loss(self) -> torch.Tensor:
        """
        获取 HSV 调制器的正交损失

        Returns:
            ortho_loss: 标量张量，用于训练时加入总损失
        """
        if self._ortho_loss is None:
            return torch.tensor(0.0)
        return self._ortho_loss

    def get_gate_statistics(self, style_code: torch.Tensor) -> Optional[dict]:
        """
        获取 HSV 调制器的门控统计信息（用于可视化）

        Args:
            style_code: (B, style_dim) 风格向量

        Returns:
            门控分布字典，或 None（如果未启用 HSV 调制）
        """
        if self.hsv_mod is not None:
            return self.hsv_mod.get_gate_statistics(style_code)
        return None


# =============================================================================
# DunhuangS7BlockAblation - 消融实验专用
# =============================================================================

class DunhuangS7BlockAblation(nn.Module):
    """
    消融实验专用块

    用于验证每个创新点的有效性，可灵活关闭 dt调制 或 HSV调制。

    注意: use_tone_attention 已移除（与 HSVMod 功能重叠）
    """

    def __init__(
            self,
            dim: int,
            ssm_dim: int = 16,
            representation_dim: int = 64,
            use_dt_modulation: bool = True,
            use_hsv_modulator: bool = True,
            **kwargs,
    ):
        super().__init__()

        self.block = DunhuangS7Block(
            dim=dim,
            ssm_dim=ssm_dim,
            representation_dim=representation_dim,
            use_hsv_modulator=use_hsv_modulator,
            modulate_dt=use_dt_modulation,
            **kwargs,
        )

    def forward(self, x: torch.Tensor, style_code: torch.Tensor) -> torch.Tensor:
        return self.block(x, style_code)

    def get_ortho_loss(self) -> torch.Tensor:
        """获取正交损失"""
        return self.block.get_ortho_loss()


# =============================================================================
# 辅助模块
# =============================================================================

class PatchEmbed(nn.Module):
    """Patch Embedding"""

    def __init__(
            self,
            in_channels: int = 3,
            embed_dim: int = 96,
            patch_size: int = 4,
            norm_layer: Optional[Callable] = None,
    ):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)

        if not isinstance(self.norm, nn.Identity):
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
            x = x.permute(0, 3, 1, 2)

        return x


class PatchMerge(nn.Module):
    """Patch Merging (下采样)"""

    def __init__(self, dim: int, norm_layer: Optional[Callable] = None):
        super().__init__()

        self.reduction = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2)
        self.norm = norm_layer(dim * 2) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reduction(x)

        if not isinstance(self.norm, nn.Identity):
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
            x = x.permute(0, 3, 1, 2)

        return x


class LocalEnhancement(nn.Module):
    """局部增强模块"""

    def __init__(self, dim: int):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, padding_mode='reflect'),
            nn.InstanceNorm2d(dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, padding_mode='reflect'),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.conv(x)


if __name__ == '__main__':
    import torch
    import sys
    from typing import Tuple

    # 测试配置
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    BATCH_SIZE = 2
    DIM = 64
    HEIGHT, WIDTH = 32, 32
    SSM_DIM = 16
    STYLE_DIM = 64

    print(f"=" * 60)
    print(f"Dh-SaMam Blocks 单元测试")
    print(f"Device: {DEVICE}")
    print(f"=" * 60)


    def test_header(name: str):
        print(f"\n{'─' * 60}")
        print(f"测试模块: {name}")
        print(f"{'─' * 60}")


    def check_output(
            output: torch.Tensor,
            expected_shape: Tuple,
            name: str,
            check_grad: bool = True
    ) -> bool:
        """检查输出张量"""
        success = True

        # 形状检查
        if output.shape != expected_shape:
            print(f"  ❌ 形状错误: 期望 {expected_shape}, 实际 {output.shape}")
            success = False
        else:
            print(f"  ✓ 形状正确: {output.shape}")

        # NaN/Inf 检查
        if torch.isnan(output).any():
            print(f"  ❌ 输出包含 NaN")
            success = False
        elif torch.isinf(output).any():
            print(f"  ❌ 输出包含 Inf")
            success = False
        else:
            print(f"  ✓ 数值稳定 (无 NaN/Inf)")

        # 梯度检查
        if check_grad and output.requires_grad:
            try:
                loss = output.mean()
                loss.backward()
                print(f"  ✓ 梯度回传正常")
            except Exception as e:
                print(f"  ❌ 梯度回传失败: {e}")
                success = False

        return success


    def count_parameters(model: torch.nn.Module) -> int:
        """统计参数量"""
        return sum(p.numel() for p in model.parameters())


    all_passed = True

    # =========================================================================
    # 1. 测试 MLP
    # =========================================================================
    test_header("MLP")
    try:
        mlp = MLP(
            in_features=DIM,
            hidden_features=DIM * 4,
            out_features=DIM,
            dropout=0.1
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, HEIGHT * WIDTH, DIM, device=DEVICE, requires_grad=True)
        output = mlp(x)

        print(f"  参数量: {count_parameters(mlp):,}")
        passed = check_output(output, (BATCH_SIZE, HEIGHT * WIDTH, DIM), "MLP")
        all_passed &= passed
        print(f"  {'✓ MLP 测试通过' if passed else '❌ MLP 测试失败'}")

    except Exception as e:
        print(f"  ❌ MLP 测试异常: {e}")
        all_passed = False

    # =========================================================================
    # 2. 测试 VSSMBlock (编码器块)
    # =========================================================================
    test_header("VSSMBlock (编码器)")
    try:
        vssm_block = VSSMBlock(
            dim=DIM,
            ssm_dim=SSM_DIM,
            mlp_ratio=4.0,
            dropout=0.0,
            drop_path=0.0,
            strict_numerical=False,
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, DIM, HEIGHT, WIDTH, device=DEVICE, requires_grad=True)
        output = vssm_block(x)

        print(f"  参数量: {count_parameters(vssm_block):,}")
        passed = check_output(output, (BATCH_SIZE, DIM, HEIGHT, WIDTH), "VSSMBlock")

        # 检查残差缩放因子
        print(f"  res_scale1: {vssm_block.res_scale1.item():.4f}")
        print(f"  res_scale2: {vssm_block.res_scale2.item():.4f}")

        all_passed &= passed
        print(f"  {'✓ VSSMBlock 测试通过' if passed else '❌ VSSMBlock 测试失败'}")

    except Exception as e:
        print(f"  ❌ VSSMBlock 测试异常: {e}")
        import traceback

        traceback.print_exc()
        all_passed = False

    # =========================================================================
    # 3. 测试 DunhuangS7Block (解码器块 - 核心创新)
    # =========================================================================
    test_header("DunhuangS7Block (解码器 - 核心创新)")
    try:
        dh_block = DunhuangS7Block(
            dim=DIM,
            ssm_dim=SSM_DIM,
            representation_dim=STYLE_DIM,
            use_hsv_modulator=True,
            use_style_aware=True,
            modulate_dt=True,
            dropout=0.0,
            strict_numerical=False,
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, DIM, HEIGHT, WIDTH, device=DEVICE, requires_grad=True)
        style_code = torch.randn(BATCH_SIZE, STYLE_DIM, device=DEVICE)

        output = dh_block(x, style_code)

        print(f"  参数量: {count_parameters(dh_block):,}")
        passed = check_output(output, (BATCH_SIZE, DIM, HEIGHT, WIDTH), "DunhuangS7Block")

        # 检查正交损失
        ortho_loss = dh_block.get_ortho_loss()
        print(f"  正交损失: {ortho_loss.item():.6f}")

        # 检查门控统计
        gate_stats = dh_block.get_gate_statistics(style_code)
        if gate_stats is not None:
            print(f"  门控统计: {list(gate_stats.keys())}")

        all_passed &= passed
        print(f"  {'✓ DunhuangS7Block 测试通过' if passed else '❌ DunhuangS7Block 测试失败'}")

    except Exception as e:
        print(f"  ❌ DunhuangS7Block 测试异常: {e}")
        import traceback

        traceback.print_exc()
        all_passed = False

    # =========================================================================
    # 4. 测试 DunhuangS7Block 不同配置
    # =========================================================================
    test_header("DunhuangS7Block (无 HSV 调制)")
    try:
        dh_block_no_hsv = DunhuangS7Block(
            dim=DIM,
            ssm_dim=SSM_DIM,
            representation_dim=STYLE_DIM,
            use_hsv_modulator=False,
            use_style_aware=True,
            modulate_dt=True,
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, DIM, HEIGHT, WIDTH, device=DEVICE, requires_grad=True)
        style_code = torch.randn(BATCH_SIZE, STYLE_DIM, device=DEVICE)

        output = dh_block_no_hsv(x, style_code)

        passed = check_output(output, (BATCH_SIZE, DIM, HEIGHT, WIDTH), "DunhuangS7Block (no HSV)")
        all_passed &= passed
        print(f"  {'✓ 测试通过' if passed else '❌ 测试失败'}")

    except Exception as e:
        print(f"  ❌ 测试异常: {e}")
        all_passed = False

    test_header("DunhuangS7Block (无 dt 调制)")
    try:
        dh_block_no_dt = DunhuangS7Block(
            dim=DIM,
            ssm_dim=SSM_DIM,
            representation_dim=STYLE_DIM,
            use_hsv_modulator=True,
            use_style_aware=False,
            modulate_dt=False,
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, DIM, HEIGHT, WIDTH, device=DEVICE, requires_grad=True)
        style_code = torch.randn(BATCH_SIZE, STYLE_DIM, device=DEVICE)

        output = dh_block_no_dt(x, style_code)

        passed = check_output(output, (BATCH_SIZE, DIM, HEIGHT, WIDTH), "DunhuangS7Block (no dt)")
        all_passed &= passed
        print(f"  {'✓ 测试通过' if passed else '❌ 测试失败'}")

    except Exception as e:
        print(f"  ❌ 测试异常: {e}")
        all_passed = False

    # =========================================================================
    # 5. 测试 DunhuangS7BlockAblation (消融实验)
    # =========================================================================
    test_header("DunhuangS7BlockAblation (消融实验)")
    try:
        # 完整配置
        ablation_full = DunhuangS7BlockAblation(
            dim=DIM,
            ssm_dim=SSM_DIM,
            representation_dim=STYLE_DIM,
            use_dt_modulation=True,
            use_hsv_modulator=True,
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, DIM, HEIGHT, WIDTH, device=DEVICE, requires_grad=True)
        style_code = torch.randn(BATCH_SIZE, STYLE_DIM, device=DEVICE)

        output = ablation_full(x, style_code)

        print(f"  [完整配置] 参数量: {count_parameters(ablation_full):,}")
        passed = check_output(output, (BATCH_SIZE, DIM, HEIGHT, WIDTH), "Ablation Full")

        # 正交损失
        ortho_loss = ablation_full.get_ortho_loss()
        print(f"  正交损失: {ortho_loss.item():.6f}")

        all_passed &= passed
        print(f"  {'✓ Ablation 测试通过' if passed else '❌ Ablation 测试失败'}")

    except Exception as e:
        print(f"  ❌ Ablation 测试异常: {e}")
        all_passed = False

    # =========================================================================
    # 6. 测试 PatchEmbed
    # =========================================================================
    test_header("PatchEmbed")
    try:
        patch_embed = PatchEmbed(
            in_channels=3,
            embed_dim=DIM,
            patch_size=4,
            norm_layer=nn.LayerNorm,
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, 3, 256, 256, device=DEVICE, requires_grad=True)
        output = patch_embed(x)

        expected_h = 256 // 4
        expected_w = 256 // 4

        print(f"  参数量: {count_parameters(patch_embed):,}")
        print(f"  输入: {x.shape} -> 输出: {output.shape}")
        passed = check_output(output, (BATCH_SIZE, DIM, expected_h, expected_w), "PatchEmbed")
        all_passed &= passed
        print(f"  {'✓ PatchEmbed 测试通过' if passed else '❌ PatchEmbed 测试失败'}")

    except Exception as e:
        print(f"  ❌ PatchEmbed 测试异常: {e}")
        all_passed = False

    # =========================================================================
    # 7. 测试 PatchMerge
    # =========================================================================
    test_header("PatchMerge")
    try:
        patch_merge = PatchMerge(
            dim=DIM,
            norm_layer=nn.LayerNorm,
        ).to(DEVICE)

        x = torch.randn(BATCH_SIZE, DIM, HEIGHT, WIDTH, device=DEVICE, requires_grad=True)
        output = patch_merge(x)

        expected_h = HEIGHT // 2
        expected_w = WIDTH // 2
        expected_dim = DIM * 2

        print(f"  参数量: {count_parameters(patch_merge):,}")
        print(f"  输入: {x.shape} -> 输出: {output.shape}")
        passed = check_output(output, (BATCH_SIZE, expected_dim, expected_h, expected_w), "PatchMerge")
        all_passed &= passed
        print(f"  {'✓ PatchMerge 测试通过' if passed else '❌ PatchMerge 测试失败'}")

    except Exception as e:
        print(f"  ❌ PatchMerge 测试异常: {e}")
        all_passed = False

    # =========================================================================
    # 8. 测试 LocalEnhancement
    # =========================================================================
    test_header("LocalEnhancement")
    try:
        local_enhance = LocalEnhancement(dim=DIM).to(DEVICE)

        x = torch.randn(BATCH_SIZE, DIM, HEIGHT, WIDTH, device=DEVICE, requires_grad=True)
        output = local_enhance(x)

        print(f"  参数量: {count_parameters(local_enhance):,}")
        print(f"  gamma 初始值: {local_enhance.gamma.item():.4f}")
        passed = check_output(output, (BATCH_SIZE, DIM, HEIGHT, WIDTH), "LocalEnhancement")
        all_passed &= passed
        print(f"  {'✓ LocalEnhancement 测试通过' if passed else '❌ LocalEnhancement 测试失败'}")

    except Exception as e:
        print(f"  ❌ LocalEnhancement 测试异常: {e}")
        all_passed = False

    # =========================================================================
    # 9. 端到端流水线测试
    # =========================================================================
    test_header("端到端流水线测试")
    try:
        # 模拟一个简化的编码-解码流程
        print("  构建流水线: PatchEmbed -> VSSMBlock -> DunhuangS7Block -> LocalEnhancement")

        # 编码器部分
        encoder_embed = PatchEmbed(3, DIM, 4, nn.LayerNorm).to(DEVICE)
        encoder_block = VSSMBlock(DIM, SSM_DIM).to(DEVICE)

        # 解码器部分
        decoder_block = DunhuangS7Block(DIM, SSM_DIM, STYLE_DIM).to(DEVICE)
        local_enhance = LocalEnhancement(DIM).to(DEVICE)

        # 前向传播
        x = torch.randn(BATCH_SIZE, 3, 128, 128, device=DEVICE, requires_grad=True)
        style = torch.randn(BATCH_SIZE, STYLE_DIM, device=DEVICE)

        # 编码
        feat = encoder_embed(x)
        print(f"  PatchEmbed: {x.shape} -> {feat.shape}")

        feat = encoder_block(feat)
        print(f"  VSSMBlock: -> {feat.shape}")

        # 解码
        feat = decoder_block(feat, style)
        print(f"  DunhuangS7Block: -> {feat.shape}")

        feat = local_enhance(feat)
        print(f"  LocalEnhancement: -> {feat.shape}")

        # 梯度检查
        loss = feat.mean()
        loss.backward()

        print(f"  ✓ 端到端流水线测试通过")

    except Exception as e:
        print(f"  ❌ 端到端测试异常: {e}")
        import traceback

        traceback.print_exc()
        all_passed = False

    # =========================================================================
    # 总结
    # =========================================================================
    print(f"\n{'=' * 60}")
    if all_passed:
        print("✅ 所有测试通过!")
    else:
        print("❌ 部分测试失败，请检查上方错误信息")
    print(f"{'=' * 60}")

    sys.exit(0 if all_passed else 1)