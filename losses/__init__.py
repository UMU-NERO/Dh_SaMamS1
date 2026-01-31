# losses/__init__.py
"""
Dh-SaMam Loss Functions

v3.2 - 包含:
1. VGG 感知损失 (内容 + 风格)
2. 敦煌颜色损失 (亮度感知)
3. 敦煌纹理损失 (支持小波分解)
4. 边缘感知损失 (软 Canny + 晕染)
5. 低频结构损失 (边缘加权)
6. 全变分损失
"""

# VGG 感知损失
from .loss_network import VGGPerceptualLoss

# 敦煌特定损失
from .dh_loss import DunhuangColorLoss

# 低频结构损失
from .ll_structure_loss import LowFreqStructureLoss

# 纹理和边缘损失
from .dunhuang_texture_loss import (
    DunhuangTextureLoss,
    EdgeAwareLoss,
    TotalVariationLoss,
    MultiScaleTextureLoss,
    WaveletTextureLoss,
    GramStyleLoss,
    MeanStdStyleLoss,
)

__all__ = [
    # VGG 损失
    'VGGPerceptualLoss',

    # 敦煌特定损失
    'DunhuangColorLoss',

    # 低频结构损失
    'LowFreqStructureLoss',

    # 纹理损失
    'DunhuangTextureLoss',
    'MultiScaleTextureLoss',
    'WaveletTextureLoss',

    # 边缘和正则化
    'EdgeAwareLoss',
    'TotalVariationLoss',

    # 风格损失 (可选使用，VGGPerceptualLoss 内部已有类似功能)
    'GramStyleLoss',
    'MeanStdStyleLoss',
]