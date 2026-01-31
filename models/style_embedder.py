# models/style_embedder.py
"""
Style Embedding Modules

将风格特征压缩为紧凑的风格向量。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalStyleEncoder(nn.Module):
    """
    全局风格编码器
    
    将风格特征图压缩为单个全局风格向量。
    
    Args:
        channels: 输入特征通道数
        representation_dim: 输出风格向量维度
        embed_dim: 中间层维度
    """
    
    def __init__(
        self,
        channels: int = 96,
        representation_dim: int = 64,
        embed_dim: int = 96,
        patch_size: int = 8,  # 保留参数以兼容
    ):
        super().__init__()
        
        self.project_in = nn.Sequential(
            nn.Linear(channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        
        self.project_out = nn.Linear(embed_dim, representation_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 风格特征
               - (B, C, H, W): 空间特征图
               - (B, L, C): 序列特征
        Returns:
            style_code: (B, representation_dim)
        """
        # 统一处理为 (B, C) 的全局特征
        if x.dim() == 4:
            # Global Average Pooling
            x = x.mean(dim=[-2, -1])
        elif x.dim() == 3:
            x = x.mean(dim=1)
        else:
            raise ValueError(f"Expected 3D or 4D input, got {x.dim()}D")
        
        x = self.project_in(x)
        style_code = self.project_out(x)
        
        return style_code


class MultiScaleStyleEncoder(nn.Module):
    """
    多尺度风格编码器
    
    同时考虑均值和标准差，类似 AdaIN。
    
    Args:
        channels: 输入特征通道数
        representation_dim: 输出风格向量维度
    """
    
    def __init__(
        self,
        channels: int = 96,
        representation_dim: int = 64,
    ):
        super().__init__()
        
        # 输入维度翻倍：mean + std
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(),
            nn.Linear(channels, representation_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) 或 (B, L, C)
        Returns:
            style_code: (B, representation_dim)
        """
        if x.dim() == 3:
            x = x.transpose(1, 2)  # (B, C, L)
        elif x.dim() == 4:
            B, C, H, W = x.shape
            x = x.view(B, C, -1)  # (B, C, N)
        
        # 计算统计量
        feat_mean = x.mean(dim=2)  # (B, C)
        feat_std = x.std(dim=2)    # (B, C)
        
        style_stats = torch.cat([feat_mean, feat_std], dim=1)  # (B, 2C)
        
        return self.mlp(style_stats)


class AdaptiveStyleEncoder(nn.Module):
    """
    自适应风格编码器
    
    结合全局统计和局部特征。
    """
    
    def __init__(
        self,
        channels: int = 96,
        representation_dim: int = 64,
    ):
        super().__init__()
        
        # 全局分支
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, representation_dim // 2),
        )
        
        # 局部分支
        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1, padding_mode='reflect'),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear((channels // 2) * 16, representation_dim // 2),
        )
        
        # 融合
        self.fusion = nn.Sequential(
            nn.Linear(representation_dim, representation_dim),
            nn.LayerNorm(representation_dim),
            nn.ReLU(),
            nn.Linear(representation_dim, representation_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            style_code: (B, representation_dim)
        """
        if x.dim() == 3:
            B, L, C = x.shape
            H = W = int(L ** 0.5)
            x = x.transpose(1, 2).view(B, C, H, W)
        
        global_feat = self.global_branch(x)
        local_feat = self.local_branch(x)
        
        combined = torch.cat([global_feat, local_feat], dim=1)
        style_code = self.fusion(combined)
        
        return style_code


# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing Style Embedders on {device}")
    
    B, C, H, W = 2, 96, 32, 32
    rep_dim = 64
    
    x = torch.randn(B, C, H, W).to(device)
    
    # GlobalStyleEncoder
    global_enc = GlobalStyleEncoder(channels=C, representation_dim=rep_dim).to(device)
    out1 = global_enc(x)
    print(f"GlobalStyleEncoder: {x.shape} -> {out1.shape}")
    
    # MultiScaleStyleEncoder
    ms_enc = MultiScaleStyleEncoder(channels=C, representation_dim=rep_dim).to(device)
    out2 = ms_enc(x)
    print(f"MultiScaleStyleEncoder: {x.shape} -> {out2.shape}")
    
    # AdaptiveStyleEncoder
    ada_enc = AdaptiveStyleEncoder(channels=C, representation_dim=rep_dim).to(device)
    out3 = ada_enc(x)
    print(f"AdaptiveStyleEncoder: {x.shape} -> {out3.shape}")
    
    print("All tests passed!")
