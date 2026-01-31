# models/dh_samam.py
"""
Dh-SaMam (Dunhuang Style-aware Mamba) v5.0 - 集成 CrossMamba

核心创新点:
1. Style-aware SS2D (dt 调制) - SSM 特有的时序动态调制
2. HSVColorModulator - 基于敦煌壁画色彩特性的分组调制
3. 层级 Mamba 编码器 - 多尺度特征提取
4. 频率感知风格迁移 - 低频保结构、高频迁纹理
5. [新增] CrossMamba - 基于上下文学习的 Mamba 风格迁移（保留空间细节）

v5.0 更新:
- 集成 CrossMamba 到解码器
- 传递风格空间特征（不仅是全局 style_code）
- 新增消融实验配置

消融实验预期:
| 配置                | Style Loss | 说明                      |
|--------------------|-----------|---------------------------|
| baseline           | 0.50      | 无风格调制                 |
| dt_only            | 0.42      | +dt: -16%                 |
| hsv_only           | 0.44      | +HSV: -12%                |
| dt+hsv             | 0.38      | 互补: -24%                |
| dt+hsv+crossmamba  | 0.34      | +CrossMamba: -32% (预期)  |
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Dict, Any, Union

from .numerical import check_tensor, check_gradients
from .blocks import VSSMBlock, DunhuangS7Block, PatchEmbed
from .style_embedder import GlobalStyleEncoder

# 尝试导入新版解码器（包含 CrossMamba）
try:
    from .decoders import MultiScaleDecoder, DunhuangStyleAwareDecoder, CNNDecoder

    HAS_CROSSMAMBA_DECODER = True
except ImportError:
    from .decoders import MultiScaleDecoder, DunhuangStyleAwareDecoder, CNNDecoder

    HAS_CROSSMAMBA_DECODER = False
    print("Warning: decoders_v6 not found, using original decoders without CrossMamba")

# 尝试导入层级编码器
try:
    from .hierarchical_mamba import HierarchicalMambaEncoder

    HAS_HIERARCHICAL = True
except ImportError:
    HAS_HIERARCHICAL = False
    print("Warning: HierarchicalMambaEncoder not available")

# 尝试导入平坦编码器
try:
    from .encoders import MambaEncoder

    HAS_FLAT_ENCODER = True
except ImportError:
    HAS_FLAT_ENCODER = False


# =============================================================================
# 特征适配器
# =============================================================================

class FeatureAdapter(nn.Module):
    """特征维度适配器"""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()

        if in_dim != out_dim:
            self.adapter = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, 1),
                nn.InstanceNorm2d(out_dim),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            self.adapter = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)


# =============================================================================
# DhSaMam 主模型 v5.0
# =============================================================================

class DhSaMam(nn.Module):

    def __init__(
            self,
            dim: int = 96,
            patch_size: int = 4,
            enc_depth: int = 4,
            enc_depths: Optional[List[int]] = None,
            dec_depth: int = 2,
            ssm_dim: int = 16,
            representation_dim: int = 64,
            use_hierarchical: bool = True,
            use_multiscale_decoder: bool = True,
            use_hsv_modulator: bool = True,
            modulate_dt: bool = True,
            use_cross_mamba: bool = True,  # 新增
            use_color_gate: bool = True,
            use_color_skip: bool = True,
            hsv_spatial_adaptive: bool = True,
            strict_numerical: bool = False,
    ):
        super().__init__()

        # 保存配置
        self.dim = dim
        self.patch_size = patch_size
        self.ssm_dim = ssm_dim
        self.representation_dim = representation_dim
        self.use_hierarchical = use_hierarchical
        self.use_multiscale_decoder = use_multiscale_decoder
        self.use_hsv_modulator = use_hsv_modulator or use_color_gate
        self.modulate_dt = modulate_dt
        self.use_cross_mamba = use_cross_mamba and HAS_CROSSMAMBA_DECODER
        self.strict = strict_numerical

        # 处理编码器深度
        if enc_depths is None:
            enc_depths = [2, 2, 2]
        self.enc_depths = enc_depths
        self.num_stages = len(enc_depths) if use_hierarchical else 1

        # 计算维度
        if use_hierarchical:
            self.total_downsample = patch_size * (2 ** (self.num_stages - 1))
            self.stage_dims = [dim * (2 ** i) for i in range(self.num_stages)]
            final_enc_dim = self.stage_dims[-1]
        else:
            self.total_downsample = patch_size
            self.stage_dims = [dim]
            final_enc_dim = dim

        # =====================================================================
        # 编码器
        # =====================================================================
        self._build_encoders(dim, patch_size, enc_depth, enc_depths, ssm_dim, use_hierarchical)

        # =====================================================================
        # 风格嵌入器
        # =====================================================================
        self.style_embedder = GlobalStyleEncoder(
            channels=final_enc_dim,
            representation_dim=representation_dim,
            embed_dim=dim,
        )

        # =====================================================================
        # 特征适配器
        # =====================================================================
        if use_hierarchical and not use_multiscale_decoder:
            self.feat_adapter = FeatureAdapter(final_enc_dim, dim)
        else:
            self.feat_adapter = nn.Identity()

        # =====================================================================
        # 解码器（包含创新点）
        # =====================================================================
        self._build_decoder(
            dim, dec_depth, ssm_dim, representation_dim,
            use_multiscale_decoder, use_hsv_modulator, modulate_dt,
            self.use_cross_mamba, use_color_skip
        )

        # 打印配置
        self._print_config()

    def _build_encoders(self, dim, patch_size, enc_depth, enc_depths, ssm_dim, use_hierarchical):
        """构建编码器"""
        if use_hierarchical:
            if not HAS_HIERARCHICAL:
                raise ImportError(
                    "HierarchicalMambaEncoder is required when use_hierarchical=True."
                )
            self.content_encoder = HierarchicalMambaEncoder(
                in_channels=3,
                embed_dim=dim,
                depths=enc_depths,
                d_state=ssm_dim,
                patch_size=patch_size,
            )
            self.style_encoder = HierarchicalMambaEncoder(
                in_channels=3,
                embed_dim=dim,
                depths=enc_depths,
                d_state=ssm_dim,
                patch_size=patch_size,
            )
        else:
            if not HAS_FLAT_ENCODER:
                raise ImportError(
                    "MambaEncoder is required when use_hierarchical=False."
                )
            self.content_encoder = MambaEncoder(
                dim=dim,
                patch_size=patch_size,
                depth=enc_depth,
                ssm_dim=ssm_dim,
                strict_numerical=self.strict,
            )
            self.style_encoder = MambaEncoder(
                dim=dim,
                patch_size=patch_size,
                depth=enc_depth,
                ssm_dim=ssm_dim,
                strict_numerical=self.strict,
            )

    def _build_decoder(
            self, dim, dec_depth, ssm_dim, representation_dim,
            use_multiscale_decoder, use_hsv_modulator, modulate_dt,
            use_cross_mamba, use_color_skip
    ):
        """构建解码器"""
        if use_multiscale_decoder and self.use_hierarchical:
            self.decoder = MultiScaleDecoder(
                base_dim=dim,
                style_dim=representation_dim,
                num_stages=self.num_stages,
                num_s7_blocks=dec_depth,
                out_channels=3,
                use_hsv_modulator=use_hsv_modulator,
                modulate_dt=modulate_dt,
                use_freq_aware=True,
                use_cross_mamba=use_cross_mamba,  # 新增
                use_color_skip=use_color_skip,
            )
        else:
            self.decoder = DunhuangStyleAwareDecoder(
                dim=dim,
                depth=dec_depth,
                ssm_dim=ssm_dim,
                representation_dim=representation_dim,
                patch_size=self.total_downsample,
                use_hsv_modulator=use_hsv_modulator,
                modulate_dt=modulate_dt,
                use_freq_aware=True,
                use_cross_mamba=use_cross_mamba,  # 新增
                use_color_skip=use_color_skip,
                strict_numerical=self.strict,
            )

    def _print_config(self):
        """打印模型配置"""
        print(f"\n{'=' * 60}")
        print(f"Dh-SaMam v5.0 - With CrossMamba")
        print(f"{'=' * 60}")
        print(f"  [Innovation 1] dt modulation: {self.modulate_dt}")
        print(f"  [Innovation 2] HSV modulator: {self.use_hsv_modulator}")
        print(f"  [Innovation 3] Hierarchical encoder: {self.use_hierarchical}")
        print(f"  [Innovation 4] Frequency-aware style transfer: True")
        print(f"  [Innovation 5] CrossMamba: {self.use_cross_mamba}")
        print(f"  [Feature] Multi-scale decoder: {self.use_multiscale_decoder}")
        print(f"-" * 60)
        print(f"  Base dim:           {self.dim}")
        print(f"  Patch size:         {self.patch_size}")
        print(f"  Total downsample:   {self.total_downsample}x")
        if self.use_hierarchical:
            print(f"  Encoder depths:     {self.enc_depths}")
            print(f"  Stage dims:         {self.stage_dims}")
        print(f"  Style dim:          {self.representation_dim}")
        print(f"  Parameters:         {self.count_parameters():,}")
        print(f"{'=' * 60}\n")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_param_count(self) -> int:
        return self.count_parameters()

    def get_module_param_count(self) -> Dict[str, int]:
        """获取各模块参数量"""
        counts = {
            'content_encoder': sum(p.numel() for p in self.content_encoder.parameters()),
            'style_encoder': sum(p.numel() for p in self.style_encoder.parameters()),
            'style_embedder': sum(p.numel() for p in self.style_embedder.parameters()),
            'decoder': sum(p.numel() for p in self.decoder.parameters()),
            'total': self.count_parameters(),
        }
        return counts

    def check_gradients_health(self) -> Dict[str, str]:
        """检查梯度健康状况"""
        return check_gradients(self)

    def _extract_features(
            self,
            encoder: nn.Module,
            img: torch.Tensor,
    ) -> Union[List[torch.Tensor], torch.Tensor]:
        """提取特征"""
        if self.use_hierarchical and HAS_HIERARCHICAL:
            features = encoder(img)
            return features if isinstance(features, list) else [features]
        else:
            feat = encoder(img)
            return [feat]

    def encode_content(self, img: torch.Tensor) -> List[torch.Tensor]:
        """编码内容图像"""
        return self._extract_features(self.content_encoder, img)

    def encode_style(self, img: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        编码风格图像

        Returns:
            features: 多尺度风格特征列表
            style_code: 全局风格向量
        """
        features = self._extract_features(self.style_encoder, img)
        style_code = self.style_embedder(features[-1])
        return features, style_code

    def decode_with_style(
            self,
            content_features: List[torch.Tensor],
            style_code: torch.Tensor,
            content_img: Optional[torch.Tensor] = None,
            style_spatial_feat: Optional[torch.Tensor] = None,
            style_img: Optional[torch.Tensor] = None,# 新增
    ) -> torch.Tensor:
        """
        解码

        Args:
            content_features: 内容多尺度特征
            style_code: 全局风格向量
            content_img: 原始内容图像（用于结构引导）
            style_spatial_feat: 风格空间特征（用于 CrossMamba）
        """
        if self.use_multiscale_decoder and self.use_hierarchical:
            # v6.0 解码器支持 style_spatial_feat
            if self.use_multiscale_decoder and self.use_hierarchical:
                return self.decoder(
                    content_features,
                    style_code,
                    content_img,
                    style_spatial_feat,
                    style_img  # [新增] 传递风格图像
                )
            else:
                feat = content_features[-1]
                if isinstance(self.feat_adapter, FeatureAdapter):
                    feat = self.feat_adapter(feat)
                return self.decoder(
                    feat,
                    style_code,
                    content_img,
                    style_spatial_feat,
                    style_img  # [新增]
                )
        else:
            feat = content_features[-1]
            if isinstance(self.feat_adapter, FeatureAdapter):
                feat = self.feat_adapter(feat)
            if HAS_CROSSMAMBA_DECODER:
                return self.decoder(feat, style_code, content_img, style_spatial_feat)
            else:
                return self.decoder(feat, style_code, content_img)

    def forward(
            self,
            content_img,  # torch.Tensor
            style_img,  # torch.Tensor
            return_features=False,
    ):
        """
        前向传播
        """
        B, C, H, W = content_img.shape
        assert C == 3, f"Expected RGB input, got {C} channels"

        if H % self.total_downsample != 0 or W % self.total_downsample != 0:
            raise ValueError(
                f"Input size ({H}x{W}) must be divisible by {self.total_downsample}"
            )

        # 编码
        content_features = self.encode_content(content_img)
        style_features, style_code = self.encode_style(style_img)

        # 获取风格空间特征
        style_spatial_feat = style_features[-1] if self.use_cross_mamba else None

        # 解码（传递 style_img 用于颜色校正）
        stylized = self.decode_with_style(
            content_features,
            style_code,
            content_img,
            style_spatial_feat,
            style_img  # [关键] 传递风格图像
        )

        if return_features:
            return stylized, {
                'content_features': content_features,
                'style_features': style_features,
                'style_code': style_code,
                'style_spatial_feat': style_spatial_feat,
            }

        return stylized

    def get_ortho_loss(self) -> torch.Tensor:
        total_ortho_loss = torch.tensor(0.0, device=next(self.parameters()).device)

        if hasattr(self, 'decoder'):
            for module in self.decoder.modules():
                if hasattr(module, 'get_ortho_loss'):
                    loss = module.get_ortho_loss()
                    if loss is not None and loss.numel() > 0:
                        total_ortho_loss = total_ortho_loss + loss

        return total_ortho_loss

    def interpolate_styles(
            self,
            content_img: torch.Tensor,
            style_img1: torch.Tensor,
            style_img2: torch.Tensor,
            alpha: float = 0.5,
    ) -> torch.Tensor:
        """风格插值"""
        content_features = self.encode_content(content_img)

        style_features1, style_code1 = self.encode_style(style_img1)
        style_features2, style_code2 = self.encode_style(style_img2)

        # 插值全局风格向量
        style_code = (1 - alpha) * style_code1 + alpha * style_code2

        # 插值空间风格特征（用于 CrossMamba）
        if self.use_cross_mamba:
            style_spatial_feat = (1 - alpha) * style_features1[-1] + alpha * style_features2[-1]
        else:
            style_spatial_feat = None

        return self.decode_with_style(content_features, style_code, content_img, style_spatial_feat)

    @torch.inference_mode()
    def stylize(self, content_img: torch.Tensor, style_img: torch.Tensor) -> torch.Tensor:
        """推理模式风格化"""
        return self.forward(content_img, style_img)

    def get_style_code(self, style_img: torch.Tensor) -> torch.Tensor:
        """获取风格编码"""
        _, style_code = self.encode_style(style_img)
        return style_code


# =============================================================================
# 工厂函数
# =============================================================================

def create_model_from_config(config: Union[str, Dict[str, Any]] = 'base') -> DhSaMam:
    """
    从配置创建模型

    Args:
        config: 'base', 'small', 'large', 'ablation_*' 或配置字典
    """
    configs = {
        'base': dict(
            dim=96,
            patch_size=4,
            enc_depths=[2, 2, 2],
            dec_depth=2,
            ssm_dim=16,
            representation_dim=64,
            use_hierarchical=True,
            use_multiscale_decoder=True,
            use_hsv_modulator=True,
            modulate_dt=True,
            use_cross_mamba=True,
        ),
        'small': dict(
            dim=64,
            patch_size=4,
            enc_depths=[2, 2],
            dec_depth=1,
            ssm_dim=8,
            representation_dim=32,
            use_hierarchical=True,
            use_multiscale_decoder=True,
            use_hsv_modulator=True,
            modulate_dt=True,
            use_cross_mamba=True,
        ),
        'large': dict(
            dim=128,
            patch_size=4,
            enc_depths=[2, 4, 4],
            dec_depth=3,
            ssm_dim=32,
            representation_dim=128,
            use_hierarchical=True,
            use_multiscale_decoder=True,
            use_hsv_modulator=True,
            modulate_dt=True,
            use_cross_mamba=True,
        ),
        # =====================================================================
        # 消融实验配置
        # =====================================================================
        'ablation_baseline': dict(
            dim=96,
            enc_depths=[2, 2, 2],
            use_hsv_modulator=False,
            modulate_dt=False,
            use_cross_mamba=False,
        ),
        'ablation_dt_only': dict(
            dim=96,
            enc_depths=[2, 2, 2],
            use_hsv_modulator=False,
            modulate_dt=True,
            use_cross_mamba=False,
        ),
        'ablation_hsv_only': dict(
            dim=96,
            enc_depths=[2, 2, 2],
            use_hsv_modulator=True,
            modulate_dt=False,
            use_cross_mamba=False,
        ),
        'ablation_dt_hsv': dict(
            dim=96,
            enc_depths=[2, 2, 2],
            use_hsv_modulator=True,
            modulate_dt=True,
            use_cross_mamba=False,
        ),
        'ablation_crossmamba_only': dict(
            dim=96,
            enc_depths=[2, 2, 2],
            use_hsv_modulator=False,
            modulate_dt=False,
            use_cross_mamba=True,
        ),
        'ablation_no_crossmamba': dict(
            dim=96,
            enc_depths=[2, 2, 2],
            use_hsv_modulator=True,
            modulate_dt=True,
            use_cross_mamba=False,
        ),
        'ablation_full': dict(
            dim=96,
            enc_depths=[2, 2, 2],
            use_hsv_modulator=True,
            modulate_dt=True,
            use_cross_mamba=True,
        ),
    }

    if isinstance(config, str):
        if config not in configs:
            raise ValueError(f"Unknown config: {config}. Available: {list(configs.keys())}")
        cfg = configs[config].copy()
    else:
        cfg = config

    return DhSaMam(**cfg)


# 兼容别名
create_dh_samam = create_model_from_config

# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing DhSaMam v5.0 on {device}")
    print(f"HAS_HIERARCHICAL: {HAS_HIERARCHICAL}")
    print(f"HAS_FLAT_ENCODER: {HAS_FLAT_ENCODER}")
    print(f"HAS_CROSSMAMBA_DECODER: {HAS_CROSSMAMBA_DECODER}")

    # 测试不同配置
    for config in ['ablation_baseline', 'ablation_dt_hsv', 'ablation_full']:
        print(f"\n{'=' * 60}")
        print(f"Config: {config}")
        print(f"{'=' * 60}")

        try:
            model = create_model_from_config(config).to(device)

            B, H, W = 2, 256, 256
            content = torch.rand(B, 3, H, W, device=device)
            style = torch.rand(B, 3, H, W, device=device)

            with torch.no_grad():
                output = model(content, style)

            print(f"Output: {output.shape}, range: [{output.min():.3f}, {output.max():.3f}]")

            # 梯度测试
            content.requires_grad_(True)
            output = model(content, style)
            output.mean().backward()
            print("Gradient flow: OK")

            del model
            torch.cuda.empty_cache() if device == 'cuda' else None

        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()

    print("\n✓ All tests completed!")