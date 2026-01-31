# models/config.py
"""
Dh-SaMam Configuration System v5.0

集中管理所有超参数，便于消融实验和复现。

v5.0 更新:
- 新增 CrossMambaConfig
- 新增消融实验配置 (ablation_*)
"""

from dataclasses import dataclass, field
from typing import Optional, List
import json


@dataclass
class SSMConfig:
    """State Space Model 配置"""
    d_state: int = 16  # SSM 状态维度
    d_conv: int = 3  # 卷积核大小
    expand: int = 2  # 扩展因子
    dt_min: float = 0.001  # dt 最小值
    dt_max: float = 0.1  # dt 最大值
    dt_init: str = "random"  # dt 初始化方式: "random" 或 "constant"
    dt_scale: float = 1.0  # dt 缩放因子


@dataclass
class EncoderConfig:
    """编码器配置"""
    dim: int = 96  # 特征维度
    patch_size: int = 4  # Patch 大小
    depth: int = 2  # 块数量（非层级模式）
    depths: List[int] = field(default_factory=lambda: [2, 2, 2])  # 各层级深度
    use_hierarchical: bool = True  # 是否使用层级编码器
    ssm: SSMConfig = field(default_factory=SSMConfig)


@dataclass
class DecoderConfig:
    """解码器配置"""
    dim: int = 96  # 特征维度
    depth: int = 2  # 块数量
    use_multiscale: bool = True  # 是否使用多尺度解码器
    use_color_gate: bool = True  # 是否使用颜色门控
    use_color_skip: bool = True  # 是否使用颜色跳跃连接
    use_freq_aware: bool = True  # 是否使用频率感知风格迁移
    ssm: SSMConfig = field(default_factory=SSMConfig)


@dataclass
class CrossMambaConfig:
    """CrossMamba 配置 (新增)"""
    enabled: bool = True  # 是否启用 CrossMamba
    d_state: int = 16  # SSM 状态维度
    d_conv: int = 4  # 卷积核大小
    expand: int = 2  # 扩展因子
    use_bidirectional: bool = True  # 是否使用双向扫描
    mlp_ratio: float = 2.0  # MLP 扩展比例
    dropout: float = 0.0  # Dropout 率

    # 数值稳定性
    dt_min: float = 0.001
    dt_max: float = 0.1


@dataclass
class HSVModulatorConfig:
    """HSV 调制器配置"""
    enabled: bool = True  # 是否启用
    num_target_hues: int = 5  # 目标色相数量
    use_spatial_adaptive: bool = True  # 是否空间自适应

    # 调制强度上界 (用于稳定训练)
    max_hue_shift: float = 0.1  # 最大色相偏移
    max_hue_attraction: float = 0.3  # 最大色相吸引强度
    max_sat_gamma: float = 0.5  # 最大饱和度 gamma
    max_sat_beta: float = 0.2  # 最大饱和度 beta
    max_val_gamma: float = 0.3  # 最大亮度 gamma
    max_val_beta: float = 0.1  # 最大亮度 beta

    # 初始门控值 (sigmoid 前)
    init_global_gate: float = -2.0  # sigmoid(-2) ≈ 0.12


@dataclass
class StyleConfig:
    """风格编码配置"""
    representation_dim: int = 64  # 风格向量维度


@dataclass
class NumericalConfig:
    """数值稳定性配置"""
    eps: float = 1e-6  # 通用 epsilon

    # 严格模式: 遇到 NaN 时抛出异常而非静默替换
    strict_mode: bool = False

    # 梯度裁剪
    max_grad_norm: float = 1.0

    # A 矩阵约束 (确保 SSM 稳定)
    a_log_min: float = -10.0  # exp(-10) ≈ 4.5e-5
    a_log_max: float = 2.0  # exp(2) ≈ 7.4


@dataclass
class DebugConfig:
    """调试配置"""
    # 日志级别
    log_level: str = "WARNING"  # DEBUG, INFO, WARNING, ERROR

    # 是否打印中间统计信息
    print_stats: bool = False

    # 是否检查每层输出
    check_outputs: bool = False

    # NaN 检测回调
    nan_callback: Optional[str] = None  # "raise", "warn", "ignore"


@dataclass
class DhSaMamConfig:
    """Dh-SaMam 完整配置"""
    # 模型名称
    name: str = "DhSaMam-Base"

    # 子模块配置
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    style: StyleConfig = field(default_factory=StyleConfig)
    hsv_modulator: HSVModulatorConfig = field(default_factory=HSVModulatorConfig)
    cross_mamba: CrossMambaConfig = field(default_factory=CrossMambaConfig)  # 新增

    # 创新点开关
    use_dt_modulation: bool = True  # dt 调制
    use_hsv_modulator: bool = True  # HSV 调制
    use_cross_mamba: bool = True  # CrossMamba (新增)

    # 数值稳定性配置
    numerical: NumericalConfig = field(default_factory=NumericalConfig)

    # 调试配置
    debug: DebugConfig = field(default_factory=DebugConfig)

    def to_dict(self) -> dict:
        """转换为字典"""

        def dataclass_to_dict(obj):
            if hasattr(obj, '__dataclass_fields__'):
                return {k: dataclass_to_dict(v) for k, v in obj.__dict__.items()}
            elif isinstance(obj, list):
                return [dataclass_to_dict(v) for v in obj]
            else:
                return obj

        return dataclass_to_dict(self)

    def save(self, path: str):
        """保存配置到 JSON"""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'DhSaMamConfig':
        """从 JSON 加载配置"""
        with open(path, 'r') as f:
            data = json.load(f)

        config = cls()
        config.name = data.get('name', config.name)
        # 递归加载其他配置...
        return config

    def to_model_kwargs(self) -> dict:
        """转换为 DhSaMam 构造函数参数"""
        return {
            'dim': self.encoder.dim,
            'patch_size': self.encoder.patch_size,
            'enc_depth': self.encoder.depth,
            'enc_depths': self.encoder.depths,
            'dec_depth': self.decoder.depth,
            'ssm_dim': self.encoder.ssm.d_state,
            'representation_dim': self.style.representation_dim,
            'use_hierarchical': self.encoder.use_hierarchical,
            'use_multiscale_decoder': self.decoder.use_multiscale,
            'use_hsv_modulator': self.use_hsv_modulator,
            'modulate_dt': self.use_dt_modulation,
            'use_cross_mamba': self.use_cross_mamba,
            'use_color_skip': self.decoder.use_color_skip,
            'strict_numerical': self.numerical.strict_mode,
        }


# =============================================================================
# 预定义配置
# =============================================================================

def get_base_config() -> DhSaMamConfig:
    """基础配置 (全部启用)"""
    return DhSaMamConfig(name="DhSaMam-Base")


def get_small_config() -> DhSaMamConfig:
    """小型配置 (用于快速实验)"""
    config = DhSaMamConfig(name="DhSaMam-Small")
    config.encoder.dim = 64
    config.encoder.depth = 1
    config.encoder.depths = [2, 2]
    config.decoder.dim = 64
    config.decoder.depth = 1
    config.style.representation_dim = 32
    return config


def get_large_config() -> DhSaMamConfig:
    """大型配置 (用于最终训练)"""
    config = DhSaMamConfig(name="DhSaMam-Large")
    config.encoder.dim = 128
    config.encoder.depth = 4
    config.encoder.depths = [2, 4, 4]
    config.decoder.dim = 128
    config.decoder.depth = 3
    config.style.representation_dim = 128
    return config


def get_debug_config() -> DhSaMamConfig:
    """调试配置"""
    config = get_small_config()
    config.name = "DhSaMam-Debug"
    config.debug.log_level = "DEBUG"
    config.debug.print_stats = True
    config.debug.check_outputs = True
    config.numerical.strict_mode = True
    return config


# =============================================================================
# 消融实验配置 (新增)
# =============================================================================

def get_ablation_baseline_config() -> DhSaMamConfig:
    """消融实验: 基线 (无任何风格调制)"""
    config = DhSaMamConfig(name="DhSaMam-Ablation-Baseline")
    config.use_dt_modulation = False
    config.use_hsv_modulator = False
    config.use_cross_mamba = False
    config.hsv_modulator.enabled = False
    config.cross_mamba.enabled = False
    return config


def get_ablation_dt_only_config() -> DhSaMamConfig:
    """消融实验: 仅 dt 调制"""
    config = DhSaMamConfig(name="DhSaMam-Ablation-DtOnly")
    config.use_dt_modulation = True
    config.use_hsv_modulator = False
    config.use_cross_mamba = False
    config.hsv_modulator.enabled = False
    config.cross_mamba.enabled = False
    return config


def get_ablation_hsv_only_config() -> DhSaMamConfig:
    """消融实验: 仅 HSV 调制"""
    config = DhSaMamConfig(name="DhSaMam-Ablation-HSVOnly")
    config.use_dt_modulation = False
    config.use_hsv_modulator = True
    config.use_cross_mamba = False
    config.cross_mamba.enabled = False
    return config


def get_ablation_crossmamba_only_config() -> DhSaMamConfig:
    """消融实验: 仅 CrossMamba"""
    config = DhSaMamConfig(name="DhSaMam-Ablation-CrossMambaOnly")
    config.use_dt_modulation = False
    config.use_hsv_modulator = False
    config.use_cross_mamba = True
    config.hsv_modulator.enabled = False
    return config


def get_ablation_dt_hsv_config() -> DhSaMamConfig:
    """消融实验: dt + HSV (无 CrossMamba)"""
    config = DhSaMamConfig(name="DhSaMam-Ablation-DtHSV")
    config.use_dt_modulation = True
    config.use_hsv_modulator = True
    config.use_cross_mamba = False
    config.cross_mamba.enabled = False
    return config


def get_ablation_no_crossmamba_config() -> DhSaMamConfig:
    """消融实验: 无 CrossMamba (dt + HSV)"""
    return get_ablation_dt_hsv_config()


def get_ablation_full_config() -> DhSaMamConfig:
    """消融实验: 全部启用 (dt + HSV + CrossMamba)"""
    config = DhSaMamConfig(name="DhSaMam-Ablation-Full")
    config.use_dt_modulation = True
    config.use_hsv_modulator = True
    config.use_cross_mamba = True
    return config


def get_ablation_no_freq_aware_config() -> DhSaMamConfig:
    """消融实验: 无频率感知"""
    config = get_ablation_full_config()
    config.name = "DhSaMam-Ablation-NoFreqAware"
    config.decoder.use_freq_aware = False
    return config


# =============================================================================
# 配置注册表
# =============================================================================

CONFIG_REGISTRY = {
    # 标准配置
    'base': get_base_config,
    'small': get_small_config,
    'large': get_large_config,
    'debug': get_debug_config,

    # 消融实验配置
    'ablation_baseline': get_ablation_baseline_config,
    'ablation_dt_only': get_ablation_dt_only_config,
    'ablation_hsv_only': get_ablation_hsv_only_config,
    'ablation_crossmamba_only': get_ablation_crossmamba_only_config,
    'ablation_dt_hsv': get_ablation_dt_hsv_config,
    'ablation_no_crossmamba': get_ablation_no_crossmamba_config,
    'ablation_full': get_ablation_full_config,
    'ablation_no_freq_aware': get_ablation_no_freq_aware_config,
}


def get_config(name: str) -> DhSaMamConfig:
    """根据名称获取配置"""
    if name not in CONFIG_REGISTRY:
        available = list(CONFIG_REGISTRY.keys())
        raise ValueError(f"Unknown config: {name}. Available: {available}")
    return CONFIG_REGISTRY[name]()


def list_configs() -> List[str]:
    """列出所有可用配置"""
    return list(CONFIG_REGISTRY.keys())


# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Dh-SaMam Configuration System v5.0")
    print("=" * 60)

    print("\n可用配置:")
    for name in list_configs():
        config = get_config(name)
        print(f"  - {name}: {config.name}")
        print(f"      dt={config.use_dt_modulation}, "
              f"hsv={config.use_hsv_modulator}, "
              f"crossmamba={config.use_cross_mamba}")

    print("\n" + "=" * 60)
    print("示例: base 配置详情")
    print("=" * 60)

    config = get_base_config()
    print(f"\n模型名称: {config.name}")
    print(f"\n编码器配置:")
    print(f"  dim: {config.encoder.dim}")
    print(f"  depths: {config.encoder.depths}")
    print(f"  use_hierarchical: {config.encoder.use_hierarchical}")

    print(f"\n解码器配置:")
    print(f"  depth: {config.decoder.depth}")
    print(f"  use_multiscale: {config.decoder.use_multiscale}")
    print(f"  use_freq_aware: {config.decoder.use_freq_aware}")

    print(f"\nCrossMamba 配置:")
    print(f"  enabled: {config.cross_mamba.enabled}")
    print(f"  d_state: {config.cross_mamba.d_state}")
    print(f"  use_bidirectional: {config.cross_mamba.use_bidirectional}")

    print(f"\n创新点开关:")
    print(f"  use_dt_modulation: {config.use_dt_modulation}")
    print(f"  use_hsv_modulator: {config.use_hsv_modulator}")
    print(f"  use_cross_mamba: {config.use_cross_mamba}")

    print(f"\n转换为模型参数:")
    kwargs = config.to_model_kwargs()
    for k, v in kwargs.items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 60)
    print("✓ 配置系统测试完成!")
    print("=" * 60)