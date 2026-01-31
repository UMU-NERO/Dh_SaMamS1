# losses/ll_structure_loss.py
"""
Low-Frequency Structure Loss - 低频结构损失

用于保持风格化图像与内容图像在低频（结构）层面的一致性。
主要约束大尺度的明暗分布和边缘位置。

v2.0 更新:
- 修复小波分解模块的导入路径
- 添加边缘加权机制
- 支持多种损失函数类型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# [修复] 正确的导入路径，添加 fallback
try:
    from models.wavelet_decompose import WaveletFrequencyDecompose

    HAS_WAVELET = True
except ImportError:
    HAS_WAVELET = False
    WaveletFrequencyDecompose = None

# 尝试从本地导入 SobelEdgeDetector
try:
    from .dh_loss import SobelEdgeDetector
except ImportError:
    # Fallback: 内联定义
    class SobelEdgeDetector(nn.Module):
        """Sobel edge detector (fallback version)"""

        def __init__(self):
            super().__init__()
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
            self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
            self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

        def forward(self, x):
            if x.shape[1] == 1:
                sobel_x = self.sobel_x[:1]
                sobel_y = self.sobel_y[:1]
                groups = 1
            else:
                sobel_x = self.sobel_x
                sobel_y = self.sobel_y
                groups = 3
            edge_x = F.conv2d(x, sobel_x, padding=1, groups=groups)
            edge_y = F.conv2d(x, sobel_y, padding=1, groups=groups)
            edge = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)
            return edge.mean(dim=1, keepdim=True)


def rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    """RGB to Luminance (Y channel)"""
    if x.shape[1] == 1:
        return x
    return x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114


class SimpleFrequencyDecompose(nn.Module):
    """
    简单的频率分解 (Fallback)

    当小波模块不可用时使用平均池化作为低通滤波器
    """

    def __init__(self, levels: int = 1):
        super().__init__()
        self.levels = levels

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            low_freq: (B, C, H, W)
            high_freq: (B, C, H, W)
        """
        low_freq = x
        for _ in range(self.levels):
            low_freq = F.avg_pool2d(low_freq, kernel_size=3, stride=1, padding=1)
        high_freq = x - low_freq
        return low_freq, high_freq


class LowFreqStructureLoss(nn.Module):
    """
    低频结构损失

    核心思想：
    - 风格化图像的低频分量（大尺度明暗）应与内容图像一致
    - 在边缘区域施加更强的约束

    Args:
        wavelet: 小波类型（目前仅支持 'haar'）
        levels: 小波分解级数
        use_luma: 是否只比较亮度通道
        loss_type: 损失函数类型 ('l1' 或 'charbonnier')
        eps: Charbonnier 损失的 epsilon
        use_edge_weight: 是否使用边缘加权
        edge_thresh: 边缘阈值
        edge_dilate: 边缘膨胀大小
        base_weight: 非边缘区域的基础权重
    """

    def __init__(
            self,
            wavelet: str = "haar",
            levels: int = 1,
            use_luma: bool = True,
            loss_type: str = "charbonnier",
            eps: float = 1e-3,
            use_edge_weight: bool = True,
            edge_thresh: float = 0.2,
            edge_dilate: int = 3,
            base_weight: float = 0.2,
    ):
        super().__init__()

        # 选择频率分解模块
        if HAS_WAVELET and WaveletFrequencyDecompose is not None:
            self.decomp = WaveletFrequencyDecompose(levels=levels)
            self._decomp_type = "wavelet"
        else:
            print("[LowFreqStructureLoss] Warning: Wavelet module not available, using simple frequency decompose")
            self.decomp = SimpleFrequencyDecompose(levels=levels)
            self._decomp_type = "simple"

        self.use_luma = use_luma
        self.loss_type = loss_type
        self.eps = eps

        self.use_edge_weight = use_edge_weight
        self.edge_thresh = edge_thresh
        self.edge_dilate = edge_dilate
        self.base_weight = base_weight

        self.edge_detector = SobelEdgeDetector()

    @torch.no_grad()
    def _edge_mask(self, content: torch.Tensor) -> torch.Tensor:
        """
        生成边缘掩码

        Args:
            content: (B, C, H, W) 内容图像

        Returns:
            mask: (B, 1, H, W) 边缘区域掩码，值域 [0, 1]
        """
        e = self.edge_detector(content)  # (B, 1, H, W)

        # 归一化到 [0, 1]
        e_min = e.amin(dim=[2, 3], keepdim=True)
        e_max = e.amax(dim=[2, 3], keepdim=True)
        e = (e - e_min) / (e_max - e_min + 1e-6)

        # 阈值化
        m = (e > self.edge_thresh).float()

        # 膨胀
        if self.edge_dilate and self.edge_dilate > 0:
            k = 2 * self.edge_dilate + 1
            m = F.max_pool2d(m, kernel_size=k, stride=1, padding=self.edge_dilate)

        # 平滑
        m = F.avg_pool2d(m, kernel_size=3, stride=1, padding=1)

        return m.clamp(0, 1)

    def _pointwise_loss(self, x: torch.Tensor) -> torch.Tensor:
        """逐点损失计算"""
        if self.loss_type == "l1":
            return x.abs()
        else:  # charbonnier
            return torch.sqrt(x * x + self.eps * self.eps)

    def forward(self, output: torch.Tensor, content: torch.Tensor) -> torch.Tensor:
        """
        计算低频结构损失

        Args:
            output: (B, 3, H, W) 风格化输出图像
            content: (B, 3, H, W) 内容图像

        Returns:
            loss: 标量损失值
        """
        # 频率分解
        low_out, _ = self.decomp(output)
        low_con, _ = self.decomp(content)

        # 可选：只比较亮度
        if self.use_luma:
            low_out = rgb_to_luma(low_out)
            low_con = rgb_to_luma(low_con)

        # 计算差异
        diff = low_out - low_con

        # 边缘加权
        if self.use_edge_weight:
            m = self._edge_mask(content)  # (B, 1, H, W)

            # 权重：边缘区域权重高，非边缘区域保留基础权重
            w = self.base_weight + (1.0 - self.base_weight) * m

            # 确保通道数匹配
            if diff.shape[1] != 1:
                w = w.repeat(1, diff.shape[1], 1, 1)

            return (w * self._pointwise_loss(diff)).mean()

        return self._pointwise_loss(diff).mean()


# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing LowFreqStructureLoss on {device}")
    print(f"Wavelet available: {HAS_WAVELET}")

    # 创建损失函数
    loss_fn = LowFreqStructureLoss(
        levels=1,
        use_luma=True,
        loss_type="charbonnier",
        use_edge_weight=True,
    ).to(device)

    print(f"Decomposition type: {loss_fn._decomp_type}")

    # 测试数据
    output = torch.rand(2, 3, 256, 256, device=device)
    content = torch.rand(2, 3, 256, 256, device=device)

    # 前向传播
    loss = loss_fn(output, content)
    print(f"Loss: {loss.item():.6f}")

    # 测试梯度
    output.requires_grad_(True)
    loss = loss_fn(output, content)
    loss.backward()
    print(f"Gradient exists: {output.grad is not None}")
    print(f"Gradient norm: {output.grad.norm().item():.4f}")

    print("\n✓ All tests passed!")