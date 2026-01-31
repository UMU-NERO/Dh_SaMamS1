# losses/dh_loss.py
"""
Dunhuang Color Loss - 敦煌壁画颜色损失 (Luminance Aware Version v4.3)

v4.3 改进:
引入亮度感知颜色匹配 (Luminance-Aware Color Matching)。
解决壁画中深色氧化层（如孔雀绿）错误地填充到内容图高光区域（如天空）的问题。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_hsv(rgb):
    """RGB to HSV conversion (differentiable)"""
    rgb = rgb.clamp(0, 1)
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

    max_c, _ = rgb.max(dim=1, keepdim=True)
    min_c, _ = rgb.min(dim=1, keepdim=True)
    diff = (max_c - min_c).clamp(min=1e-6)

    v = max_c
    s = torch.where(max_c > 1e-6, diff / (max_c + 1e-6), torch.zeros_like(max_c))

    h_r = ((g - b) / (diff + 1e-6)) % 6.0
    h_g = 2.0 + (b - r) / (diff + 1e-6)
    h_b = 4.0 + (r - g) / (diff + 1e-6)

    is_max_r = (max_c == r).float()
    is_max_g = (max_c == g).float() * (1 - is_max_r)
    is_max_b = 1 - is_max_r - is_max_g

    h = is_max_r * h_r + is_max_g * h_g + is_max_b * h_b
    h = ((h / 6.0) % 1.0).clamp(0, 1)

    return torch.cat([h, s, v], dim=1)


class SobelEdgeDetector(nn.Module):
    """Sobel edge detector"""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def forward(self, x):
        edge_x = F.conv2d(x, self.sobel_x, padding=1, groups=3)
        edge_y = F.conv2d(x, self.sobel_y, padding=1, groups=3)
        edge = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)
        return edge.mean(dim=1, keepdim=True)


class DunhuangColorLoss(nn.Module):
    """
    Dunhuang Color Loss - Luminance Aware Version

    包含：
    1. 全局颜色分布损失 (保留整体风格)
    2. 亮度感知统计损失 (核心修正：防止暗部颜色溢出到亮部)
    """

    def __init__(self, num_bins=64):
        super().__init__()
        self.num_bins = num_bins
        self.eps = 1e-6

    def get_luminance(self, img):
        """计算亮度 (Y通道)"""
        return img[:, 0:1] * 0.299 + img[:, 1:2] * 0.587 + img[:, 2:3] * 0.114

    def soft_histogram(self, x, num_bins, min_val=0.0, max_val=1.0, mask=None):
        """
        支持 Mask 的可微软直方图
        Args:
            mask: (B, 1, H, W) 或 (B, 1, N) 的布尔/浮点掩码
        """
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1)  # (B, C, N)

        if mask is not None:
            mask_flat = mask.view(B, 1, -1)  # (B, 1, N)
            # 鲁棒性检查：如果 mask 区域太小(如没有高光像素)，返回均匀分布避免 NaN
            valid_pixels = mask_flat.sum()
            if valid_pixels < 10:
                # 返回一个对 Loss 贡献为 0 的均匀分布 (假设目标也是均匀的)
                return torch.ones(B, C, num_bins).to(x.device) / num_bins

        bin_width = (max_val - min_val) / num_bins
        bin_centers = torch.linspace(min_val + bin_width / 2, max_val - bin_width / 2,
                                     num_bins, device=x.device)

        # Soft assignment
        x_expanded = x_flat.unsqueeze(-1)
        centers_expanded = bin_centers.view(1, 1, 1, -1)

        # Gaussian kernel
        sigma = bin_width
        weights = torch.exp(-0.5 * ((x_expanded - centers_expanded) / sigma) ** 2)

        # Apply mask weighting
        if mask is not None:
            weights = weights * mask_flat.unsqueeze(-1)

        hist = weights.sum(dim=2)  # Sum over spatial dimensions

        # Normalize
        hist = hist / (hist.sum(dim=-1, keepdim=True) + self.eps)

        return hist

    def luminance_aware_stats_loss(self, output, style):
        """
        基于亮度分区的颜色统计损失
        将图片分为：阴影(Low), 中调(Mid), 高光(High)
        分别匹配颜色均值。
        """
        out_lum = self.get_luminance(output)
        style_lum = self.get_luminance(style)

        loss = 0.0
        # 定义三个亮度区间：[0, 0.35], [0.35, 0.65], [0.65, 1.0]
        # 适当放宽区间以保证统计量更稳定
        thresholds = [(0.0, 0.35), (0.35, 0.65), (0.65, 1.0)]

        for low, high in thresholds:
            # 生成 Mask
            out_mask = (out_lum >= low) & (out_lum < high)
            style_mask = (style_lum >= low) & (style_lum < high)

            # 如果某一方在这个亮度区间像素极少，跳过该区间
            if out_mask.sum() < 50 or style_mask.sum() < 50:
                continue

            # 转换为 float 以进行计算
            out_mask_f = out_mask.float()
            style_mask_f = style_mask.float()

            # 计算该亮度区间内的颜色均值
            out_mean = (output * out_mask_f).sum(dim=[2, 3]) / (out_mask_f.sum(dim=[2, 3]) + self.eps)
            style_mean = (style * style_mask_f).sum(dim=[2, 3]) / (style_mask_f.sum(dim=[2, 3]) + self.eps)

            # 计算该亮度区间内的颜色标准差 (可选，增强质感匹配)
            # 为了数值稳定，这里简化为只匹配均值，或使用简单的方差估计
            out_var = ((output - out_mean.unsqueeze(-1).unsqueeze(-1)) ** 2 * out_mask_f).sum(dim=[2, 3]) / (
                        out_mask_f.sum(dim=[2, 3]) + self.eps)
            style_var = ((style - style_mean.unsqueeze(-1).unsqueeze(-1)) ** 2 * style_mask_f).sum(dim=[2, 3]) / (
                        style_mask_f.sum(dim=[2, 3]) + self.eps)

            loss += F.mse_loss(out_mean, style_mean) + 0.5 * F.mse_loss(torch.sqrt(out_var + self.eps),
                                                                        torch.sqrt(style_var + self.eps))

        return loss

    def forward(self, output, style, weights=None):
        """
        Args:
            output: (B, 3, H, W) stylized image
            style: (B, 3, H, W) style image
            weights: dict with loss weights
        """
        if weights is None:
            # 默认权重：降低全局分布权重，提高亮度感知权重
            weights = {'dist': 0.5, 'lum_stats': 2.0}

        # 1. 全局直方图 (保留，作为基础约束，但权重降低)
        loss_dist = F.mse_loss(self.soft_histogram(output, self.num_bins),
                               self.soft_histogram(style, self.num_bins))

        # 2. 亮度感知统计损失 (核心：纠正颜色位置)
        loss_lum = self.luminance_aware_stats_loss(output, style)

        total = (weights.get('dist', 0.5) * loss_dist +
                 weights.get('lum_stats', 2.0) * loss_lum)

        return total, {
            'color_dist': loss_dist.item(),
            'color_lum': loss_lum.item()
        }


class HSVTextureLoss(nn.Module):
    """HSV space texture loss with edge weighting"""

    def __init__(self):
        super().__init__()
        self.edge_detector = SobelEdgeDetector()

    def forward(self, output, style):
        """Edge-weighted texture loss in HSV space"""
        output_hsv = rgb_to_hsv(output)
        style_hsv = rgb_to_hsv(style)

        # Edge weights from style
        edge_weights = self.edge_detector(style)
        edge_weights = (edge_weights - edge_weights.min()) / (edge_weights.max() - edge_weights.min() + 1e-6)
        edge_weights = edge_weights + 0.1  # baseline weight

        # Weighted MSE loss
        diff = (output_hsv - style_hsv) ** 2
        weighted_diff = diff * edge_weights

        return weighted_diff.mean()