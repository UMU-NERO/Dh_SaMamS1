# models/numerical.py
"""
Dh-SaMam Numerical Stability Tools v4.1 - 修复 HSV 数学定义错误

修正内容:
1. [致命错误修复] safe_rgb_to_hsv_atan2: 移除了错误的 +0.5 偏移。
   原代码将 Red(0) 映射为 Cyan(0.5)，导致 R=G=B 的灰度区域全部变成青绿色。
2. [增强] 增加了对低饱和度区域的 Hue 强制置零，防止数值噪声。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
from typing import Optional, Dict, Any, Tuple, Callable

logger = logging.getLogger("DhSaMam.numerical")


# =============================================================================
# 异常类
# =============================================================================

class NumericalError(Exception):
    pass


class NaNDetectedError(NumericalError):
    def __init__(self, message: str, tensor_name: str = "", location: str = ""):
        self.tensor_name = tensor_name
        self.location = location
        super().__init__(message)


class InfDetectedError(NumericalError):
    def __init__(self, message: str, tensor_name: str = "", location: str = ""):
        self.tensor_name = tensor_name
        self.location = location
        super().__init__(message)


# =============================================================================
# 核心检查函数
# =============================================================================

def check_tensor(x: torch.Tensor, name: str = "tensor", strict: bool = False, check_inf: bool = False,
                 location: str = ""):
    if not strict:
        return x
    has_nan = torch.isnan(x).any().item()
    has_inf = torch.isinf(x).any().item() if check_inf else False
    if has_nan:
        nan_count = torch.isnan(x).sum().item()
        total = x.numel()
        msg = f"NaN detected in '{name}': {nan_count}/{total} elements, shape={list(x.shape)}"
        if location: msg += f", location={location}"
        raise NaNDetectedError(msg, tensor_name=name, location=location)
    if has_inf:
        inf_count = torch.isinf(x).sum().item()
        total = x.numel()
        msg = f"Inf detected in '{name}': {inf_count}/{total} elements, shape={list(x.shape)}"
        if location: msg += f", location={location}"
        raise InfDetectedError(msg, tensor_name=name, location=location)
    return x


def check_gradients(model: nn.Module, threshold: float = 1e6, log_stats: bool = False):
    issues = {}
    stats = {} if log_stats else None
    for name, param in model.named_parameters():
        if param.grad is None: continue
        grad = param.grad
        if torch.isnan(grad).any():
            issues[name] = 'nan'
        elif torch.isinf(grad).any():
            issues[name] = 'inf'
        elif grad.abs().max().item() > threshold:
            issues[name] = f'exploding: {grad.abs().max().item():.2e}'
        if log_stats:
            stats[name] = {'mean': grad.mean().item(), 'std': grad.std().item(), 'max': grad.abs().max().item(),
                           'norm': grad.norm().item()}
    if log_stats: return {'issues': issues, 'stats': stats}
    return issues


# =============================================================================
# SSM 数值约束
# =============================================================================

class SSMNumericalGuard:
    def __init__(self, a_log_min: float = -6.0, a_log_max: float = 2.0, dt_min: float = 1e-4, dt_max: float = 0.1,
                 strict: bool = False):
        self.a_log_min = a_log_min
        self.a_log_max = a_log_max
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.strict = strict

    def constrain_A_log(self, A_log: torch.Tensor) -> torch.Tensor:
        return A_log.clamp(self.a_log_min, self.a_log_max)

    def constrain_dt(self, dt: torch.Tensor) -> torch.Tensor:
        return dt.clamp(self.dt_min, self.dt_max)


# =============================================================================
# 安全数学运算
# =============================================================================

def safe_exp(x: torch.Tensor, max_val: float = 20.0) -> torch.Tensor:
    return torch.exp(x.clamp(max=max_val))


def safe_log(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.log(x.clamp(min=eps))


def safe_div(numerator: torch.Tensor, denominator: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return numerator / (denominator + eps)


def safe_atan2(y: torch.Tensor, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # 给 x 添加微小偏移避免 (0,0) 点的梯度问题
    # 但我们现在的逻辑主要靠 mask 处理 (0,0)
    return torch.atan2(y, x + eps)


# =============================================================================
# HSV 色彩空间转换 (修正版)
# =============================================================================

def safe_rgb_to_hsv_atan2(rgb: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    安全的 RGB → HSV 转换（atan2 版本）- 修正了坐标系定义错误

    修正点：
    1. 移除了 + 0.5 的偏移，恢复红=0的定义。
    2. 对低饱和度区域进行 Hue 置零，防止灰度变为 Cyan。
    """
    rgb = rgb.clamp(0.0, 1.0)
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

    max_c, _ = rgb.max(dim=1, keepdim=True)
    min_c, _ = rgb.min(dim=1, keepdim=True)
    diff = max_c - min_c

    # Value
    v = max_c

    # Saturation
    s = safe_div(diff, max_c, eps)
    s = s.clamp(0, 1)

    # Hue (使用 atan2 方法)
    # 投影到色相平面
    # Red 向量方向: (1, 0) -> Angle 0
    sqrt3_2 = 0.8660254037844386
    hue_x = r - 0.5 * (g + b)
    hue_y = sqrt3_2 * (g - b)

    # 计算色相角度 (-pi 到 pi)
    h_rad = safe_atan2(hue_y, hue_x, eps)

    # [修正 1] 归一化到 [0, 1]
    # 原始 atan2: Red=0, Green=2pi/3, Blue=-2pi/3
    # 除以 2pi -> [-0.5, 0.5]
    # 取模 1.0 -> [0, 1.0] (Red=0, Green=0.33, Blue=0.66)
    h = (h_rad / (2 * math.pi)) % 1.0

    # [修正 2] 灰度保护
    # 当 R=G=B 时，hue_x=0, hue_y=0，atan2=0，导致 h=0 (Red)。
    # 之前的 bug 是 +0.5 导致 h=0.5 (Cyan)。
    # 这里我们进一步增强：如果 Saturation 很小，强制 Hue 为 0。
    # 这样可以防止数值噪声导致的随机色相，确保灰度就是纯粹的“红相灰”（H=0, S=0）。

    # 软 Mask：当 S < 0.05 时，Hue 的权重迅速降为 0
    hue_weight = torch.sigmoid((s - 0.05) * 50)
    h = h * hue_weight

    return torch.cat([h, s, v], dim=1)


def safe_hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """HSV → RGB 转换"""
    hsv = hsv.clamp(0.0, 1.0)
    h, s, v = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]

    h6 = h * 6.0
    i = torch.floor(h6)
    f = h6 - i
    i = i.long() % 6

    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    i_float = i.float()

    r = torch.where(i_float == 0, v,
                    torch.where(i_float == 1, q,
                                torch.where(i_float == 2, p,
                                            torch.where(i_float == 3, p,
                                                        torch.where(i_float == 4, t, v)))))

    g = torch.where(i_float == 0, t,
                    torch.where(i_float == 1, v,
                                torch.where(i_float == 2, v,
                                            torch.where(i_float == 3, q,
                                                        torch.where(i_float == 4, p, p)))))

    b = torch.where(i_float == 0, p,
                    torch.where(i_float == 1, p,
                                torch.where(i_float == 2, t,
                                            torch.where(i_float == 3, v,
                                                        torch.where(i_float == 4, v, q)))))

    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


# 兼容性别名
safe_rgb_to_hsv = safe_rgb_to_hsv_atan2


# =============================================================================
# 监控工具
# =============================================================================

class TensorMonitor:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.stats = {}
        self.history = {}

    def record(self, name: str, x: torch.Tensor, track_history: bool = False):
        if not self.enabled: return
        with torch.no_grad():
            stats = {
                'mean': x.mean().item(), 'std': x.std().item(),
                'min': x.min().item(), 'max': x.max().item(),
                'has_nan': torch.isnan(x).any().item()
            }
            self.stats[name] = stats


_global_monitor = TensorMonitor(enabled=False)


def get_monitor(): return _global_monitor


def enable_monitoring(enabled: bool = True): _global_monitor.enabled = enabled