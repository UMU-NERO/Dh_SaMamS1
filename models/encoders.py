# models/encoders.py
"""
Encoders for Dh-SaMam

重构版 v3:
1. 移除过度的 clamp
2. 统一的归一化策略
3. 合理的初始化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .blocks import VSSMBlock
from .numerical import check_tensor


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding

    使用卷积将图像划分为 patches 并嵌入到高维空间。

    Args:
        patch_size: Patch 大小
        in_chans: 输入通道数
        embed_dim: 嵌入维度
    """

    def __init__(
            self,
            patch_size: int = 8,
            in_chans: int = 3,
            embed_dim: int = 96,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # 使用卷积实现 patch embedding
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        # 归一化
        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.proj.weight, mode='fan_out', nonlinearity='relu')
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W)
        Returns:
            (B, embed_dim, H/p, W/p)
        """
        x = self.proj(x)

        # 归一化
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)

        return x


class ChannelAttention(nn.Module):
    """
    SE-Block 风格的通道注意力
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class LocalEnhancement(nn.Module):
    """
    Local Enhancement Module

    增强局部特征的模块。
    """

    def __init__(self, dim: int, squeeze_factor: int = 8):
        super().__init__()

        # 使用反射填充避免边缘伪影
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, padding_mode='reflect')
        self.norm = nn.InstanceNorm2d(dim)
        self.ca = ChannelAttention(dim, reduction=squeeze_factor)

        # 可学习的缩放因子
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            (B, C, H, W)
        """
        # 局部特征提取
        local_feat = self.conv(x)
        local_feat = self.norm(local_feat)

        # 通道注意力
        attn = self.ca(local_feat)
        enhanced = local_feat * attn

        # 残差连接，gamma 控制增强强度
        # 使用 tanh 软限制 gamma 范围
        gamma_scaled = torch.tanh(self.gamma) * 0.5

        return x + gamma_scaled * enhanced


class MambaEncoder(nn.Module):
    """
    基于 Mamba 的特征编码器

    Args:
        dim: 特征维度
        patch_size: Patch 大小
        depth: VSSM Block 数量
        ssm_dim: SSM 状态维度
        in_chans: 输入通道数
        strict_numerical: 严格数值检查
    """

    def __init__(
            self,
            dim: int = 96,
            patch_size: int = 8,
            depth: int = 2,
            ssm_dim: int = 16,
            in_chans: int = 3,
            strict_numerical: bool = True,
    ):
        super().__init__()
        self.strict = strict_numerical

        # Patch Embedding
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=dim,
        )

        # VSSM Blocks
        self.blocks = nn.ModuleList([
            VSSMBlock(
                dim=dim,
                ssm_dim=ssm_dim,
                drop_path=0.1 * i / max(depth - 1, 1),  # 渐进式 drop path
                strict_numerical=strict_numerical,
            )
            for i in range(depth)
        ])

        # 块间归一化
        self.inter_norms = nn.ModuleList([
            nn.LayerNorm(dim) for _ in range(depth)
        ])

        # 局部增强
        self.loe = LocalEnhancement(dim)

        # 输出归一化
        self.output_norm = nn.LayerNorm(dim)

        self._init_weights()

    def _init_weights(self):
        def _init_fn(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_init_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) RGB 图像
        Returns:
            (B, dim, H/p, W/p) 特征图
        """
        # 输入验证
        check_tensor(x, "MambaEncoder_input", strict=self.strict)

        # 确保输入在 [0, 1] 范围
        x = x.clamp(0, 1)

        # Patch Embedding
        x = self.patch_embed(x)

        # VSSM Blocks
        for i, block in enumerate(self.blocks):
            x = block(x)

            # 块间归一化
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1)
            x = self.inter_norms[i](x)
            x = x.permute(0, 3, 1, 2)

        # 局部增强
        x = self.loe(x)

        # 输出归一化
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)
        x = self.output_norm(x)
        x = x.permute(0, 3, 1, 2)

        check_tensor(x, "MambaEncoder_output", strict=self.strict)

        return x


# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing Encoder on {device}")

    # 创建编码器
    encoder = MambaEncoder(
        dim=64,
        patch_size=8,
        depth=2,
    ).to(device)

    # 测试输入
    x = torch.rand(2, 3, 256, 256).to(device)

    # 前向传播
    out = encoder(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output range: [{out.min():.3f}, {out.max():.3f}]")

    # 测试梯度
    loss = out.mean()
    loss.backward()
    print("Gradient computation: OK")

    # 参数量统计
    params = sum(p.numel() for p in encoder.parameters())
    print(f"Parameters: {params:,}")