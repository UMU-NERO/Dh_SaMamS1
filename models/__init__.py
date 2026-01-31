# models/__init__.py
"""
Dh-SaMam: Dunhuang Style-aware Mamba for Artistic Style Transfer

v5.0 - 核心改进:
1. Style-aware SS2D (dt 调制) - SSM 特有的时序动态调制
2. HSVColorModulator - 基于敦煌壁画色彩特性的分组调制
3. 层级 Mamba 编码器 - 多尺度特征提取，显存优化 57%
4. 多尺度解码器 - U-Net 风格，完整利用层级特征
5. 频率感知风格迁移 - 小波分解，解决频谱混叠问题
6. [新增] CrossMamba - 基于上下文学习的 Mamba 风格迁移（保留空间细节）

移除的冗余:
- SimpleMixer/SimpleFallbackEncoder (移除所有 fallback)
- D 调制 (与 dt 调制功能重复)
- DominantToneAwareAttention (与 HSVMod 功能重叠)
"""

__version__ = "5.0.0"

# =============================================================================
# 主模型
# =============================================================================
from .dh_samam import DhSaMam, create_model_from_config

# =============================================================================
# 编码器
# =============================================================================
from .encoders import MambaEncoder

from .hierarchical_mamba import (
    HierarchicalMambaEncoder,
    HierarchicalMambaDecoder,
    HierarchicalMambaStage,
)

# =============================================================================
# 解码器
# =============================================================================
from .decoders import (
    DunhuangStyleAwareDecoder,
    MultiScaleDecoder,
    CNNDecoder,
    create_decoder,
)

# =============================================================================
# CrossMamba (新增)
# =============================================================================
try:
    from .cross_mamba import (
        CrossMamba,
        CrossMambaBlock,
    )

    HAS_CROSSMAMBA = True
except ImportError:
    HAS_CROSSMAMBA = False
    CrossMamba = None
    CrossMambaBlock = None

# =============================================================================
# 核心块
# =============================================================================
from .blocks import DunhuangS7Block, VSSMBlock

# =============================================================================
# HSV 调制器 (合并后)
# =============================================================================
from .hsv_modulator import (
    HSVColorModulator,
    DunhuangHSVModulator,
    DifferentiableRGB2HSV,
    DifferentiableHSV2RGB,
    HueModulator,
    SaturationValueModulator,
)

# =============================================================================
# 风格编码
# =============================================================================
from .style_embedder import (
    GlobalStyleEncoder,
    MultiScaleStyleEncoder,
    AdaptiveStyleEncoder,
)

# =============================================================================
# Mamba 核心
# =============================================================================
from .zigzag import SS2D, ZigzagScan

# =============================================================================
# 小波分解
# =============================================================================
from .wavelet_decompose import (
    DWT_Haar,
    IDWT_Haar,
    WaveletFrequencyDecompose,
    MultiScaleWaveletDecompose,
    FrequencyAwareStyleTransfer,
)

# =============================================================================
# 配置
# =============================================================================
from .config import (
    DhSaMamConfig,
    SSMConfig,
    EncoderConfig,
    DecoderConfig,
    HSVModulatorConfig,
    StyleConfig,
    NumericalConfig,
    DebugConfig,
    CrossMambaConfig,  # 新增
    get_config,
    get_base_config,
    get_small_config,
    get_large_config,
    get_debug_config,
)

# =============================================================================
# 数值工具
# =============================================================================
from .numerical import (
    check_tensor,
    check_gradients,
    NaNDetectedError,
    InfDetectedError,
    SSMNumericalGuard,
    TensorMonitor,
    enable_monitoring,
    get_monitor,
    safe_rgb_to_hsv,
    safe_rgb_to_hsv_atan2,
    safe_hsv_to_rgb,
)

# =============================================================================
# 导出列表
# =============================================================================
__all__ = [
    # 版本
    '__version__',

    # 特性标志
    'HAS_CROSSMAMBA',

    # 主模型
    'DhSaMam',
    'create_model_from_config',

    # 编码器
    'MambaEncoder',
    'HierarchicalMambaEncoder',
    'HierarchicalMambaDecoder',
    'HierarchicalMambaStage',

    # 解码器
    'DunhuangStyleAwareDecoder',
    'MultiScaleDecoder',
    'CNNDecoder',
    'create_decoder',

    # CrossMamba (新增)
    'CrossMamba',
    'CrossMambaBlock',

    # 核心块
    'DunhuangS7Block',
    'VSSMBlock',

    # HSV 调制器
    'HSVColorModulator',
    'DunhuangHSVModulator',
    'DifferentiableRGB2HSV',
    'DifferentiableHSV2RGB',
    'HueModulator',
    'SaturationValueModulator',

    # 风格编码
    'GlobalStyleEncoder',
    'MultiScaleStyleEncoder',
    'AdaptiveStyleEncoder',

    # Mamba 核心
    'SS2D',
    'ZigzagScan',

    # 小波分解
    'DWT_Haar',
    'IDWT_Haar',
    'WaveletFrequencyDecompose',
    'MultiScaleWaveletDecompose',
    'FrequencyAwareStyleTransfer',

    # 配置
    'DhSaMamConfig',
    'SSMConfig',
    'EncoderConfig',
    'DecoderConfig',
    'HSVModulatorConfig',
    'StyleConfig',
    'NumericalConfig',
    'DebugConfig',
    'CrossMambaConfig',  # 新增
    'get_config',
    'get_base_config',
    'get_small_config',
    'get_large_config',
    'get_debug_config',

    # 数值工具
    'check_tensor',
    'check_gradients',
    'NaNDetectedError',
    'InfDetectedError',
    'SSMNumericalGuard',
    'TensorMonitor',
    'enable_monitoring',
    'get_monitor',
    'safe_rgb_to_hsv',
    'safe_rgb_to_hsv_atan2',
    'safe_hsv_to_rgb',
]