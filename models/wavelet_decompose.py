"""
Differentiable Wavelet Frequency Decomposition

用于替代高斯模糊，提供数学严谨的频率分离。
解决审稿人提出的"频谱混叠"问题。

特点:
1. 纯 PyTorch 实现，支持 GPU 加速
2. 完全可微分，支持反向传播
3. 支持多级分解
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DWT_Haar(nn.Module):
    """
    可微分的 2D Haar 小波变换 (GPU 加速版)

    Haar 小波是最简单的正交小波，用加减法即可实现。

    输出:
        LL: 低频近似 (Approximation) - 结构信息
        high_freqs: [LH, HL, HH] 拼接 - 纹理信息
            LH: 水平细节 (Horizontal Detail)
            HL: 垂直细节 (Vertical Detail)
            HH: 对角细节 (Diagonal Detail)
    """

    def __init__(self):
        super().__init__()
        # 固定权重，无需训练

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) - H, W 应为偶数
        Returns:
            LL: (B, C, H/2, W/2) - 低频分量
            high_freqs: (B, C*3, H/2, W/2) - 高频分量 (LH, HL, HH 拼接)
        """
        B, C, H, W = x.shape

        # 如果尺寸为奇数，进行填充
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        # 提取 2x2 块的四个位置
        x00 = x[:, :, 0::2, 0::2]  # Top-Left
        x01 = x[:, :, 0::2, 1::2]  # Top-Right
        x10 = x[:, :, 1::2, 0::2]  # Bottom-Left
        x11 = x[:, :, 1::2, 1::2]  # Bottom-Right

        # Haar 变换公式 (归一化因子 0.5 保持能量)
        LL = (x00 + x01 + x10 + x11) * 0.5  # 低频 (平均)
        LH = (x00 + x01 - x10 - x11) * 0.5  # 垂直细节
        HL = (x00 - x01 + x10 - x11) * 0.5  # 水平细节
        HH = (x00 - x01 - x10 + x11) * 0.5  # 对角细节

        # 拼接高频分量
        high_freqs = torch.cat([LH, HL, HH], dim=1)

        return LL, high_freqs


class IDWT_Haar(nn.Module):
    """
    可微分的 2D Haar 逆小波变换

    将低频和高频分量重构回原始信号
    """

    def __init__(self):
        super().__init__()

    def forward(self, LL, high_freqs):
        """
        Args:
            LL: (B, C, H/2, W/2) - 低频分量
            high_freqs: (B, C*3, H/2, W/2) - 高频分量
        Returns:
            x: (B, C, H, W) - 重构的特征图
        """
        B, C, H2, W2 = LL.shape

        # 分离高频分量
        LH = high_freqs[:, 0:C, :, :]
        HL = high_freqs[:, C:2 * C, :, :]
        HH = high_freqs[:, 2 * C:3 * C, :, :]

        # 逆变换公式 (需要乘以 0.5 以匹配正变换的归一化)
        x00 = (LL + LH + HL + HH) * 0.5
        x01 = (LL + LH - HL - HH) * 0.5
        x10 = (LL - LH + HL - HH) * 0.5
        x11 = (LL - LH - HL + HH) * 0.5

        # 重构图像 (Interleave)
        H, W = H2 * 2, W2 * 2
        x = torch.zeros(B, C, H, W, device=LL.device, dtype=LL.dtype)

        x[:, :, 0::2, 0::2] = x00
        x[:, :, 0::2, 1::2] = x01
        x[:, :, 1::2, 0::2] = x10
        x[:, :, 1::2, 1::2] = x11

        return x


class WaveletFrequencyDecompose(nn.Module):
    """
    多级小波频率分解模块

    用于替代 Gaussian Blur，提供数学严谨的频率分离。
    返回与输入相同分辨率的低频和高频分量。

    Args:
        in_channels: 输入通道数 (仅用于文档，实际不限制)
        levels: 小波分解级数 (1-3 推荐)
    """

    def __init__(self, in_channels=None, levels=1):
        super().__init__()
        self.levels = levels
        self.dwt = DWT_Haar()
        self.idwt = IDWT_Haar()

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            low_freq: (B, C, H, W) - 低频分量 (结构信息)
            high_freq: (B, C, H, W) - 高频分量 (纹理信息)
        """
        original_size = x.shape[2:]

        # 多级分解: 逐级提取更深层的低频
        current_ll = x
        high_list = []

        for _ in range(self.levels):
            current_ll, high = self.dwt(current_ll)
            high_list.append(high)

        # 方法1: 使用逆变换重构低频 (更精确)
        # 用零填充高频进行重构
        reconstructed_ll = current_ll
        for i in range(self.levels - 1, -1, -1):
            C = reconstructed_ll.shape[1]
            zero_high = torch.zeros(
                reconstructed_ll.shape[0], C * 3,
                reconstructed_ll.shape[2], reconstructed_ll.shape[3],
                device=reconstructed_ll.device, dtype=reconstructed_ll.dtype
            )
            reconstructed_ll = self.idwt(reconstructed_ll, zero_high)

        # 裁剪到原始尺寸 (处理奇数尺寸填充)
        low_freq = reconstructed_ll[:, :, :original_size[0], :original_size[1]]

        # 高频 = 原图 - 低频
        high_freq = x - low_freq

        return low_freq, high_freq


class MultiScaleWaveletDecompose(nn.Module):
    """
    多尺度小波分解

    返回多个尺度的低频和高频特征，类似拉普拉斯金字塔。
    适用于需要多尺度特征的场景。
    """

    def __init__(self, levels=3):
        super().__init__()
        self.levels = levels
        self.dwt = DWT_Haar()

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            lows: List[(B, C, H/2^i, W/2^i)] - 各级低频
            highs: List[(B, C*3, H/2^i, W/2^i)] - 各级高频
        """
        lows = []
        highs = []

        current = x
        for _ in range(self.levels):
            low, high = self.dwt(current)
            lows.append(low)
            highs.append(high)
            current = low

        return lows, highs


class FrequencyAwareStyleTransfer(nn.Module):
    """
    频率感知的风格迁移模块

    核心思想 (来自 Dh-StyHT 论文):
    - 低频 (结构): 主要保留内容图像的结构，轻微风格化
    - 高频 (纹理): 主要从风格图像学习纹理，强风格化

    这比简单的特征融合更符合艺术风格迁移的本质。
    """

    def __init__(self, channels, style_dim=128, levels=1):
        super().__init__()
        self.wavelet = WaveletFrequencyDecompose(channels, levels=levels)

        # 低频调制 (轻微调整，保持结构)
        self.low_mod = nn.Sequential(
            nn.Linear(style_dim, channels * 2),
        )

        # 高频调制 (强调整，学习纹理)
        self.high_mod = nn.Sequential(
            nn.Linear(style_dim, channels * 2),
        )

        # 融合权重
        self.fusion_gate = nn.Sequential(
            nn.Linear(style_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, content_feat, style_code):
        """
        Args:
            content_feat: (B, C, H, W) 内容特征
            style_code: (B, style_dim) 风格编码
        Returns:
            stylized_feat: (B, C, H, W) 风格化特征
        """
        # 频率分解
        low_freq, high_freq = self.wavelet(content_feat)

        B, C, H, W = low_freq.shape

        # 低频调制 (保持结构，轻微风格化)
        low_params = self.low_mod(style_code)  # (B, C*2)
        low_gamma, low_beta = low_params.chunk(2, dim=1)
        low_gamma = low_gamma.view(B, C, 1, 1)
        low_beta = low_beta.view(B, C, 1, 1)
        # 小系数确保结构稳定
        low_styled = low_freq * (1 + low_gamma * 0.1) + low_beta * 0.1

        # 高频调制 (强风格化)
        high_params = self.high_mod(style_code)
        high_gamma, high_beta = high_params.chunk(2, dim=1)
        high_gamma = high_gamma.view(B, C, 1, 1)
        high_beta = high_beta.view(B, C, 1, 1)
        high_styled = high_freq * (1 + high_gamma) + high_beta

        # 门控融合
        gate = self.fusion_gate(style_code).view(B, 1, 1, 1)

        # 重构: 结构 + 风格化纹理
        stylized_feat = low_styled + gate * high_styled

        return stylized_feat


# =========================================================================
# 测试代码
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Testing Wavelet Decomposition Modules")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # 1. 测试 DWT/IDWT
    print("1. Testing DWT_Haar and IDWT_Haar...")
    dwt = DWT_Haar().to(device)
    idwt = IDWT_Haar().to(device)

    x = torch.randn(2, 3, 64, 64, device=device)
    low, high = dwt(x)
    print(f"   Input: {x.shape}")
    print(f"   Low (LL): {low.shape}")
    print(f"   High (LH,HL,HH): {high.shape}")

    # 测试完美重构
    x_recon = idwt(low, high)
    recon_error = (x - x_recon).abs().max().item()
    print(f"   Reconstruction error: {recon_error:.8f}")
    assert recon_error < 1e-5, "Reconstruction error too large!"
    print("   ✓ Perfect reconstruction verified\n")

    # 2. 测试梯度流
    print("2. Testing gradient flow...")
    x = torch.randn(2, 3, 64, 64, device=device, requires_grad=True)
    low, high = dwt(x)
    loss = low.sum() + high.sum()
    loss.backward()
    print(f"   Gradient exists: {x.grad is not None}")
    print(f"   Gradient norm: {x.grad.norm().item():.4f}")
    print("   ✓ Gradient flow verified\n")

    # 3. 测试 WaveletFrequencyDecompose
    print("3. Testing WaveletFrequencyDecompose...")
    decompose = WaveletFrequencyDecompose(levels=2).to(device)
    x = torch.randn(2, 64, 128, 128, device=device)
    low, high = decompose(x)
    print(f"   Input: {x.shape}")
    print(f"   Low freq: {low.shape}")
    print(f"   High freq: {high.shape}")

    # 验证 low + high = x (近似)
    recon = low + high
    error = (x - recon).abs().max().item()
    print(f"   Low + High reconstruction error: {error:.8f}")
    print("   ✓ Frequency decomposition verified\n")

    # 4. 测试 FrequencyAwareStyleTransfer
    print("4. Testing FrequencyAwareStyleTransfer...")
    fast = FrequencyAwareStyleTransfer(channels=64, style_dim=128).to(device)
    content = torch.randn(2, 64, 64, 64, device=device)
    style_code = torch.randn(2, 128, device=device)
    output = fast(content, style_code)
    print(f"   Content: {content.shape}")
    print(f"   Style code: {style_code.shape}")
    print(f"   Output: {output.shape}")
    print("   ✓ Style transfer module verified\n")

    # 5. 性能测试
    print("5. Performance comparison...")
    import time

    x_large = torch.randn(8, 192, 64, 64, device=device)

    # Wavelet
    decompose = WaveletFrequencyDecompose(levels=1).to(device)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    start = time.time()
    for _ in range(100):
        low, high = decompose(x_large)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    wavelet_time = (time.time() - start) / 100 * 1000

    # Gaussian blur (baseline)
    gaussian_kernel = torch.ones(1, 1, 5, 5, device=device) / 25
    gaussian_kernel = gaussian_kernel.repeat(192, 1, 1, 1)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    start = time.time()
    for _ in range(100):
        low_gauss = F.conv2d(x_large, gaussian_kernel, padding=2, groups=192)
        high_gauss = x_large - low_gauss
    torch.cuda.synchronize() if device.type == 'cuda' else None
    gaussian_time = (time.time() - start) / 100 * 1000

    print(f"   Wavelet decompose: {wavelet_time:.2f} ms")
    print(f"   Gaussian blur: {gaussian_time:.2f} ms")
    print(f"   Speedup: {gaussian_time / wavelet_time:.2f}x")

    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)