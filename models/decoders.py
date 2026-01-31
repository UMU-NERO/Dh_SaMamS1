# models/decoders_fixed.py
"""
Dh-SaMam Decoders - 修复青色伪影问题

修复内容:
1. [关键] 修复 _apply_color_skip 中的 HSV 处理逻辑
2. [关键] 添加颜色校正选项，在最终输出前强制匹配风格颜色分布
3. [新增] 可选禁用 color_skip 进行对比测试
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

# 支持直接运行和作为模块导入两种方式
try:
    from .numerical import check_tensor, safe_rgb_to_hsv, safe_hsv_to_rgb
    from .blocks import DunhuangS7Block
    from .wavelet_decompose import FrequencyAwareStyleTransfer
    from .cross_mamba import CrossMamba, CrossMambaBlock
except ImportError:
    import sys
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.numerical import check_tensor, safe_rgb_to_hsv, safe_hsv_to_rgb
    from models.blocks import DunhuangS7Block
    from models.wavelet_decompose import FrequencyAwareStyleTransfer
    from models.cross_mamba import CrossMamba, CrossMambaBlock


# =============================================================================
# 颜色校正模块（新增）
# =============================================================================

class ColorCorrection(nn.Module):
    """
    颜色校正模块 - 修复青色伪影

    在最终输出前，将输出图像的颜色统计量（均值、标准差）
    对齐到风格图像的颜色统计量。

    这是一个轻量级的后处理步骤，类似于 AdaIN 但作用在 RGB 空间。
    """

    def __init__(self, strength: float = 0.5):
        super().__init__()
        self.strength = strength  # 校正强度，0 = 不校正，1 = 完全匹配

    def forward(
            self,
            output: torch.Tensor,
            style: torch.Tensor,
            strength: Optional[float] = None
    ) -> torch.Tensor:
        """
        Args:
            output: (B, 3, H, W) 模型输出
            style: (B, 3, H, W) 风格图像
            strength: 覆盖默认校正强度
        Returns:
            corrected: (B, 3, H, W) 颜色校正后的输出
        """
        if strength is None:
            strength = self.strength

        if strength == 0:
            return output

        B, C, H, W = output.shape

        # 计算统计量
        out_flat = output.view(B, C, -1)
        sty_flat = style.view(B, C, -1)

        out_mean = out_flat.mean(dim=2, keepdim=True)  # (B, 3, 1)
        out_std = out_flat.std(dim=2, keepdim=True) + 1e-6

        sty_mean = sty_flat.mean(dim=2, keepdim=True)
        sty_std = sty_flat.std(dim=2, keepdim=True) + 1e-6

        # 标准化然后用风格统计量重新缩放
        normalized = (out_flat - out_mean) / out_std
        matched = normalized * sty_std + sty_mean

        # 重塑回图像
        matched = matched.view(B, C, H, W)

        # 混合原始输出和校正后的输出
        corrected = (1 - strength) * output + strength * matched

        return corrected.clamp(0, 1)


# =============================================================================
# 基础模块（与原版相同）
# =============================================================================

class ConvBlock(nn.Module):
    """标准卷积块"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1,
                 norm: str = 'instance', act: str = 'leaky_relu'):
        super().__init__()
        if padding > 0 and kernel_size > 1:
            conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, padding_mode='reflect')
        else:
            conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding)
        layers = [conv]
        if norm == 'instance':
            layers.append(nn.InstanceNorm2d(out_ch))
        elif norm == 'batch':
            layers.append(nn.BatchNorm2d(out_ch))
        if act == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif act == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif act == 'gelu':
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """上采样块"""

    def __init__(self, in_ch: int, out_ch: int, scale_factor: int = 2, mode: str = 'bilinear'):
        super().__init__()
        self.up = nn.Upsample(scale_factor=scale_factor, mode=mode, align_corners=False)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class SkipFusion(nn.Module):
    """跳跃连接融合"""

    def __init__(self, channels: int, fusion_type: str = 'concat'):
        super().__init__()
        self.fusion_type = fusion_type
        if fusion_type == 'concat':
            self.fuse = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1),
                nn.InstanceNorm2d(channels),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            self.fuse = nn.Identity()

    def forward(self, x_up: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        if x_up.shape[2:] != x_skip.shape[2:]:
            x_up = F.interpolate(x_up, size=x_skip.shape[2:], mode='bilinear', align_corners=False)
        if self.fusion_type == 'concat':
            return self.fuse(torch.cat([x_up, x_skip], dim=1))
        else:
            return x_up + x_skip


class StructureSkip(nn.Module):
    """单通道结构跳跃连接"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, padding_mode='reflect'),
            nn.InstanceNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 1, 3, padding=1, padding_mode='reflect')
        )

    def forward(self, x):
        return self.net(x)


class StyleFeatureAdapter(nn.Module):
    """风格特征适配器"""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.channel_adapt = nn.Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        self.norm = nn.InstanceNorm2d(out_dim)

    def forward(self, style_feat: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        x = self.channel_adapt(style_feat)
        if x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        x = self.norm(x)
        return x


# =============================================================================
# MultiScaleDecoder - 修复版
# =============================================================================

class MultiScaleDecoder(nn.Module):
    """
    多尺度解码器 - 修复青色伪影问题

    修复内容:
    1. 修改 _apply_color_skip 逻辑，减少对颜色的破坏
    2. 添加颜色校正模块
    3. 添加调试选项
    """

    def __init__(
            self,
            base_dim: int = 96,
            style_dim: int = 64,
            num_stages: int = 3,
            num_s7_blocks: int = 1,
            out_channels: int = 3,
            use_hsv_modulator: bool = True,
            modulate_dt: bool = True,
            use_freq_aware: bool = True,
            use_cross_mamba: bool = True,
            use_color_skip: bool = True,
            use_color_correction: bool = True,  # [新增] 颜色校正
            color_correction_strength: float = 0.3,  # [新增] 校正强度
            freq_levels: int = 1,
            cross_mamba_bidirectional: bool = True,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.use_color_skip = use_color_skip
        self.use_freq_aware = use_freq_aware
        self.use_cross_mamba = use_cross_mamba
        self.use_color_correction = use_color_correction
        self.dims = [base_dim * (2 ** i) for i in range(num_stages)]

        # CrossMamba
        if use_cross_mamba:
            self.cross_mamba = CrossMambaBlock(
                dim=self.dims[-1],
                d_state=16,
                expand=2,
                mlp_ratio=2.0,
                use_bidirectional=cross_mamba_bidirectional,
            )
            self.style_adapter = StyleFeatureAdapter(self.dims[-1], self.dims[-1])
        else:
            self.cross_mamba = None
            self.style_adapter = None

        # 频率感知风格迁移
        if use_freq_aware:
            self.freq_style_transfer = FrequencyAwareStyleTransfer(
                channels=self.dims[-1],
                style_dim=style_dim,
                levels=freq_levels,
            )
        else:
            self.freq_style_transfer = None

        # 深层风格处理
        self.deep_blocks = nn.ModuleList([
            DunhuangS7Block(self.dims[-1], representation_dim=style_dim,
                            use_hsv_modulator=use_hsv_modulator, modulate_dt=modulate_dt)
            for _ in range(num_s7_blocks)
        ])

        # 上采样路径
        self.up_blocks = nn.ModuleList()
        self.skip_fusions = nn.ModuleList()
        self.mid_blocks = nn.ModuleList()

        for i in range(self.num_stages - 1, 0, -1):
            self.up_blocks.append(UpBlock(self.dims[i], self.dims[i - 1]))
            self.skip_fusions.append(SkipFusion(self.dims[i - 1], fusion_type='concat'))
            if num_s7_blocks > 0:
                self.mid_blocks.append(DunhuangS7Block(self.dims[i - 1], representation_dim=style_dim,
                                                       use_hsv_modulator=use_hsv_modulator, modulate_dt=modulate_dt))
            else:
                self.mid_blocks.append(nn.Identity())

        # 浅层纹理注入
        self.texture_block = DunhuangS7Block(
            self.dims[0],
            representation_dim=style_dim,
            use_hsv_modulator=use_hsv_modulator,
            modulate_dt=modulate_dt
        )

        # 最终上采样输出 RGB
        self.final_up = nn.Sequential(
            UpBlock(self.dims[0], self.dims[0] // 2),
            UpBlock(self.dims[0] // 2, self.dims[0] // 4),
            nn.Conv2d(self.dims[0] // 4, out_channels, 3, padding=1, padding_mode='reflect'),
        )

        # 结构引导层
        if use_color_skip:
            self.structure_skip = StructureSkip()
            # [修复] 初始化为更小的值，减少对颜色的影响
            self.skip_weight = nn.Parameter(torch.tensor(-2.0))  # sigmoid(-2) ≈ 0.12

        # [新增] 颜色校正模块
        if use_color_correction:
            self.color_correction = ColorCorrection(strength=color_correction_strength)
        else:
            self.color_correction = None

        # 存储风格图像（用于颜色校正）
        self._style_img = None

    def forward(
            self,
            encoder_features: List[torch.Tensor],
            style_code: torch.Tensor,
            content_img: Optional[torch.Tensor] = None,
            style_spatial_feat: Optional[torch.Tensor] = None,
            style_img: Optional[torch.Tensor] = None,  # [新增] 风格图像
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            encoder_features: 编码器多尺度特征
            style_code: 风格向量
            content_img: 内容图像
            style_spatial_feat: 风格空间特征
            style_img: 风格图像（用于颜色校正）
        """
        features = encoder_features
        x = features[-1]

        # CrossMamba
        if self.use_cross_mamba and self.cross_mamba is not None and style_spatial_feat is not None:
            style_adapted = self.style_adapter(style_spatial_feat, x.shape[2:])
            x = self.cross_mamba(x, style_adapted)

        # 频率感知风格迁移
        if self.use_freq_aware and self.freq_style_transfer is not None:
            x = self.freq_style_transfer(x, style_code)

        # 深层风格注入
        for block in self.deep_blocks:
            x = block(x, style_code)

        # 逐级上采样与融合
        for i, (up_block, skip_fusion, mid_block) in enumerate(
                zip(self.up_blocks, self.skip_fusions, self.mid_blocks)
        ):
            x = up_block(x)
            skip_idx = self.num_stages - 2 - i
            skip_feat = features[skip_idx]
            x = skip_fusion(x, skip_feat)
            if not isinstance(mid_block, nn.Identity):
                x = mid_block(x, style_code)

        # 浅层纹理精修
        x = self.texture_block(x, style_code)

        # 生成基础 RGB 图像
        out = self.final_up(x)
        out = (torch.tanh(out) + 1) / 2

        # [修复] 结构引导 - 使用更温和的方式
        if self.use_color_skip and content_img is not None:
            out = self._apply_color_skip_fixed(out, content_img)

        # [新增] 颜色校正
        if self.color_correction is not None and style_img is not None:
            # 如果 style_img 尺寸不同，调整它
            if style_img.shape[2:] != out.shape[2:]:
                style_img_resized = F.interpolate(
                    style_img, size=out.shape[2:],
                    mode='bilinear', align_corners=False
                )
            else:
                style_img_resized = style_img
            out = self.color_correction(out, style_img_resized)

        return out.clamp(0, 1)

    def _apply_color_skip_fixed(self, out: torch.Tensor, content_img: torch.Tensor) -> torch.Tensor:
        """
        [修复版] 应用结构跳跃连接

        修复内容:
        1. 只修改 V 通道（亮度），不修改 H 和 S
        2. 使用更小的权重
        3. 移除饱和度压制（这可能导致颜色失真）
        """
        content_gray = (
                content_img[:, 0:1] * 0.299 +
                content_img[:, 1:2] * 0.587 +
                content_img[:, 2:3] * 0.114
        )

        structure_residual = self.structure_skip(content_gray)

        if structure_residual.shape[2:] != out.shape[2:]:
            structure_residual = F.interpolate(
                structure_residual, size=out.shape[2:],
                mode='bilinear', align_corners=False
            )

        # 转换到 HSV
        out_hsv = safe_rgb_to_hsv(out)
        h, s, v = out_hsv.chunk(3, dim=1)

        # [修复] 只对 V 通道做温和的结构增强
        # 使用更小的权重
        w = torch.sigmoid(self.skip_weight) * 0.2  # 最大影响 0.2
        soft_residual = torch.tanh(structure_residual) * 0.5  # 限制残差范围
        v_new = v + w * soft_residual
        v_new = v_new.clamp(0, 1)

        # [修复] 不再修改 S 通道，保持原始色彩饱和度
        # 原代码: s_suppressed = s * (1.0 - oversat_mask.float() * 0.5)
        # 这可能导致颜色失真，移除它

        out = safe_hsv_to_rgb(torch.cat([h, s, v_new], dim=1))

        return out


# =============================================================================
# DunhuangStyleAwareDecoder - 修复版
# =============================================================================

class DunhuangStyleAwareDecoder(nn.Module):
    """敦煌风格感知解码器 - 修复版"""

    def __init__(
            self,
            dim: int = 96,
            depth: int = 2,
            ssm_dim: int = 16,
            representation_dim: int = 64,
            patch_size: int = 8,
            use_hsv_modulator: bool = True,
            modulate_dt: bool = True,
            use_freq_aware: bool = True,
            use_cross_mamba: bool = True,
            use_color_skip: bool = True,
            use_color_correction: bool = True,
            color_correction_strength: float = 0.3,
            strict_numerical: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.use_freq_aware = use_freq_aware
        self.use_cross_mamba = use_cross_mamba
        self.use_color_skip = use_color_skip
        self.use_color_correction = use_color_correction
        self.strict = strict_numerical

        if patch_size <= 0:
            patch_size = 1
        self.num_upsamples = int(math.log2(patch_size)) if patch_size > 1 else 0

        # CrossMamba
        if use_cross_mamba:
            self.cross_mamba = CrossMambaBlock(
                dim=dim,
                d_state=ssm_dim,
                expand=2,
                mlp_ratio=2.0,
                use_bidirectional=True,
            )
            self.style_adapter = StyleFeatureAdapter(dim, dim)
        else:
            self.cross_mamba = None
            self.style_adapter = None

        # 频率感知风格迁移
        if use_freq_aware:
            self.freq_style_transfer = FrequencyAwareStyleTransfer(
                channels=dim,
                style_dim=representation_dim,
                levels=1,
            )
        else:
            self.freq_style_transfer = None

        # 风格调制块
        self.style_blocks = nn.ModuleList([
            DunhuangS7Block(
                dim=dim,
                ssm_dim=ssm_dim,
                representation_dim=representation_dim,
                use_hsv_modulator=use_hsv_modulator,
                modulate_dt=modulate_dt,
                strict_numerical=strict_numerical,
            )
            for _ in range(depth)
        ])

        # 上采样路径
        self.up_blocks = nn.ModuleList()
        current_dim = dim
        for i in range(self.num_upsamples):
            next_dim = max(current_dim // 2, 24)
            self.up_blocks.append(UpBlock(current_dim, next_dim))
            current_dim = next_dim

        # 输出层
        self.output_conv = nn.Conv2d(current_dim, 3, kernel_size=3, padding=1, padding_mode='reflect')

        # 结构引导层
        if use_color_skip:
            self.structure_skip = StructureSkip()
            self.skip_weight = nn.Parameter(torch.tensor(-2.0))

        # 颜色校正
        if use_color_correction:
            self.color_correction = ColorCorrection(strength=color_correction_strength)
        else:
            self.color_correction = None

    def forward(
            self,
            x: torch.Tensor,
            style_code: torch.Tensor,
            content_img: Optional[torch.Tensor] = None,
            style_spatial_feat: Optional[torch.Tensor] = None,
            style_img: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        check_tensor(x, "DunhuangStyleAwareDecoder_input", strict=self.strict)

        # CrossMamba
        if self.use_cross_mamba and self.cross_mamba is not None and style_spatial_feat is not None:
            style_adapted = self.style_adapter(style_spatial_feat, x.shape[2:])
            x = self.cross_mamba(x, style_adapted)

        # 频率感知
        if self.use_freq_aware and self.freq_style_transfer is not None:
            x = self.freq_style_transfer(x, style_code)

        # 风格调制
        for block in self.style_blocks:
            x = block(x, style_code)

        # 上采样
        for up_block in self.up_blocks:
            x = up_block(x)

        # 输出
        out = self.output_conv(x)
        out = (torch.tanh(out) + 1) / 2

        # 结构引导
        if self.use_color_skip and content_img is not None:
            out = self._apply_color_skip_fixed(out, content_img)

        # 颜色校正
        if self.color_correction is not None and style_img is not None:
            if style_img.shape[2:] != out.shape[2:]:
                style_img_resized = F.interpolate(
                    style_img, size=out.shape[2:],
                    mode='bilinear', align_corners=False
                )
            else:
                style_img_resized = style_img
            out = self.color_correction(out, style_img_resized)

        check_tensor(out, "DunhuangStyleAwareDecoder_output", strict=self.strict)
        return out.clamp(0, 1)

    def _apply_color_skip_fixed(self, out: torch.Tensor, content_img: torch.Tensor) -> torch.Tensor:
        """修复版结构跳跃"""
        content_gray = (
                content_img[:, 0:1] * 0.299 +
                content_img[:, 1:2] * 0.587 +
                content_img[:, 2:3] * 0.114
        )

        structure_residual = self.structure_skip(content_gray)

        if structure_residual.shape[2:] != out.shape[2:]:
            structure_residual = F.interpolate(
                structure_residual, size=out.shape[2:],
                mode='bilinear', align_corners=False
            )

        out_hsv = safe_rgb_to_hsv(out)
        h, s, v = out_hsv.chunk(3, dim=1)

        w = torch.sigmoid(self.skip_weight) * 0.2
        soft_residual = torch.tanh(structure_residual) * 0.5
        v_new = (v + w * soft_residual).clamp(0, 1)

        out = safe_hsv_to_rgb(torch.cat([h, s, v_new], dim=1))
        return out


# =============================================================================
# CNNDecoder（保持不变）
# =============================================================================

class CNNDecoder(nn.Module):
    """简单 CNN 解码器"""

    def __init__(self, in_dim: int, out_dim: int = 3, patch_size: int = 8):
        super().__init__()
        if patch_size <= 0:
            patch_size = 1
        num_upsamples = int(math.log2(patch_size)) if patch_size > 1 else 0
        layers = []
        current_dim = in_dim
        for i in range(num_upsamples):
            next_dim = max(current_dim // 2, out_dim * 4)
            layers.append(UpBlock(current_dim, next_dim))
            current_dim = next_dim
        layers.append(nn.Conv2d(current_dim, out_dim, 3, padding=1, padding_mode='reflect'))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, style_code: torch.Tensor = None,
                content_img: torch.Tensor = None, style_spatial_feat: torch.Tensor = None,
                style_img: torch.Tensor = None) -> torch.Tensor:
        x = self.layers(x)
        return (torch.tanh(x) + 1) / 2


def create_decoder(decoder_type: str = 'multiscale', **kwargs):
    """创建解码器"""
    if decoder_type == 'multiscale':
        return MultiScaleDecoder(**kwargs)
    elif decoder_type == 'style_aware':
        return DunhuangStyleAwareDecoder(**kwargs)
    elif decoder_type == 'cnn':
        return CNNDecoder(**kwargs)
    else:
        return MultiScaleDecoder(**kwargs)