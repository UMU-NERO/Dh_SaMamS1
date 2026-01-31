# losses/dunhuang_texture_loss.py
"""
Dunhuang Texture Loss - 完整版 v3.2

包含:
1. DunhuangTextureLoss - 纹理损失 (支持小波分解)
2. EdgeAwareLoss - 边缘感知损失 (v2.0: 软 Canny + 晕染感)
3. TotalVariationLoss - 全变分损失
4. MultiScaleTextureLoss - 多尺度纹理损失
5. WaveletTextureLoss - 小波纹理损失

v3.2 更新:
- EdgeAwareLoss 重写为可微分软 Canny
- 支持边缘容忍度（晕染感）
- 和内容图比较而非风格图
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

# 导入小波分解模块
try:
    from models.wavelet_decompose import WaveletFrequencyDecompose

    HAS_WAVELET = True
except ImportError:
    HAS_WAVELET = False


class DunhuangTextureLoss(nn.Module):
    """
    敦煌纹理损失

    使用小波变换或高斯模糊进行频率分离，分别处理结构和纹理。

    Args:
        use_wavelet: 是否使用小波分解 (推荐 True)
        wavelet_levels: 小波分解级数
        use_multiscale: 是否使用多尺度
        structure_weight: 结构损失权重
        texture_weight: 纹理损失权重
        use_gram: 是否使用 Gram 矩阵
    """

    def __init__(
            self,
            use_wavelet: bool = True,
            wavelet_levels: int = 1,
            use_multiscale: bool = True,
            structure_weight: float = 1.0,
            texture_weight: float = 1.0,
            use_gram: bool = True,
    ):
        super().__init__()

        self.use_wavelet = use_wavelet and HAS_WAVELET
        self.use_multiscale = use_multiscale
        self.structure_weight = structure_weight
        self.texture_weight = texture_weight
        self.use_gram = use_gram

        if self.use_wavelet:
            self.wavelet = WaveletFrequencyDecompose(levels=wavelet_levels)
        else:
            self.wavelet = None

        # 多尺度下采样
        self.scales = [1.0, 0.5, 0.25] if use_multiscale else [1.0]

    def frequency_separation(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """频率分离"""
        if self.use_wavelet and self.wavelet is not None:
            low_freq, high_freq = self.wavelet(x)
        else:
            # 回退: avg_pool
            low_freq = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
            high_freq = x - low_freq
        return low_freq, high_freq

    def gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """计算 Gram 矩阵"""
        B, C, H, W = x.shape
        features = x.view(B, C, -1)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (C * H * W)

    def texture_loss_single_scale(self, pred: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """单尺度纹理损失"""
        _, pred_high = self.frequency_separation(pred)
        _, style_high = self.frequency_separation(style)

        if self.use_gram:
            pred_gram = self.gram_matrix(pred_high)
            style_gram = self.gram_matrix(style_high)
            return F.mse_loss(pred_gram, style_gram)
        else:
            return F.l1_loss(pred_high, style_high)

    def forward(
            self,
            pred: torch.Tensor,
            style: torch.Tensor,
            content: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        前向传播

        Args:
            pred: (B, C, H, W) 预测图像/特征
            style: (B, C, H, W) 风格图像/特征
            content: (B, C, H, W) 内容图像/特征 (可选)

        Returns:
            total_loss: 总损失
            loss_dict: 详细损失字典
        """
        total_loss = 0.0
        loss_dict = {}

        for i, scale in enumerate(self.scales):
            if scale != 1.0:
                pred_scaled = F.interpolate(pred, scale_factor=scale, mode='bilinear', align_corners=False)
                style_scaled = F.interpolate(style, scale_factor=scale, mode='bilinear', align_corners=False)
            else:
                pred_scaled = pred
                style_scaled = style

            tex_loss = self.texture_loss_single_scale(pred_scaled, style_scaled)
            total_loss = total_loss + tex_loss / len(self.scales)
            loss_dict[f'texture_scale_{i}'] = tex_loss.item()

        loss_dict['texture_total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss

        return total_loss, loss_dict


class EdgeAwareLoss(nn.Module):
        """
        EdgeAwareLoss v2.1
        在 v2.0 基础上新增：
        1) 边缘梯度一致性（Sobel gx/gy 对齐）
        2) 仅在“强边缘区域”施加约束（mask 由 content 的边缘强度分位数阈值生成）

        目的：长期禁用 skip 时，补足结构信息传递，同时降低内容泄露风险（不做像素级复制）。
        """

        def __init__(
                self,
                weight: float = 1.0,
                blur_sigma: float = 1.2,
                edge_tolerance: int = 2,
                soft_threshold: float = 0.1,
                use_soft_nms: bool = True,
                grad_weight: float = 1.0,
                strong_edge_only: bool = True,
                strong_edge_quantile: float = 0.90,
        ):
            super().__init__()
            self.weight = weight
            self.blur_sigma = blur_sigma
            self.edge_tolerance = edge_tolerance
            self.soft_threshold = soft_threshold
            self.use_soft_nms = use_soft_nms

            self.grad_weight = grad_weight
            self.strong_edge_only = strong_edge_only
            self.strong_edge_quantile = strong_edge_quantile

            # Sobel 算子（4 方向：水平、垂直、对角线）
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
            sobel_45 = torch.tensor([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=torch.float32)
            sobel_135 = torch.tensor([[0, -1, -2], [1, 0, -1], [2, 1, 0]], dtype=torch.float32)

            self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
            self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
            self.register_buffer('sobel_45', sobel_45.view(1, 1, 3, 3))
            self.register_buffer('sobel_135', sobel_135.view(1, 1, 3, 3))

            self._create_gaussian_kernel()

        def _create_gaussian_kernel(self):
            size = self.edge_tolerance * 2 + 1
            sigma = self.edge_tolerance / 2.0 + 0.5

            x = torch.arange(size, dtype=torch.float32) - size // 2
            gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
            gauss_2d = gauss_1d.unsqueeze(0) * gauss_1d.unsqueeze(1)
            gauss_2d = gauss_2d / gauss_2d.sum()

            self.register_buffer('dilate_kernel', gauss_2d.view(1, 1, size, size))

        def _gaussian_blur(self, img: torch.Tensor) -> torch.Tensor:
            if self.blur_sigma <= 0:
                return img

            kernel_size = 5
            sigma = self.blur_sigma

            x = torch.arange(kernel_size, device=img.device, dtype=torch.float32) - kernel_size // 2
            gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
            gauss_1d = gauss_1d / gauss_1d.sum()

            gauss_h = gauss_1d.view(1, 1, 1, -1)
            gauss_v = gauss_1d.view(1, 1, -1, 1)

            padding = kernel_size // 2
            blurred = F.conv2d(
                img,
                gauss_h.expand(img.shape[1], -1, -1, -1),
                padding=(0, padding),
                groups=img.shape[1],
            )
            blurred = F.conv2d(
                blurred,
                gauss_v.expand(img.shape[1], -1, -1, -1),
                padding=(padding, 0),
                groups=img.shape[1],
            )
            return blurred

        def _compute_gradient(self, gray: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            gx = F.conv2d(gray, self.sobel_x, padding=1)
            gy = F.conv2d(gray, self.sobel_y, padding=1)
            g45 = F.conv2d(gray, self.sobel_45, padding=1)
            g135 = F.conv2d(gray, self.sobel_135, padding=1)

            magnitude = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
            magnitude_diag = torch.sqrt(g45 ** 2 + g135 ** 2 + 1e-8) * 0.707
            magnitude = torch.max(magnitude, magnitude_diag)

            direction = torch.atan2(gy, gx)
            return magnitude, direction

        def _soft_nms(self, magnitude: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
            if not self.use_soft_nms:
                return magnitude

            mag_pad = F.pad(magnitude, (1, 1, 1, 1), mode='replicate')
            left = mag_pad[:, :, 1:-1, :-2]
            right = mag_pad[:, :, 1:-1, 2:]
            top = mag_pad[:, :, :-2, 1:-1]
            bottom = mag_pad[:, :, 2:, 1:-1]

            temperature = 5.0
            suppress_h = torch.sigmoid((magnitude - torch.max(left, right)) * temperature)
            suppress_v = torch.sigmoid((magnitude - torch.max(top, bottom)) * temperature)

            suppressed = magnitude * (suppress_h + suppress_v) / 2
            return suppressed

        def _soft_threshold(self, magnitude: torch.Tensor) -> torch.Tensor:
            mag_norm = magnitude / (magnitude.max() + 1e-8)
            edge_map = torch.sigmoid((mag_norm - self.soft_threshold) * 10)
            return edge_map * mag_norm

        def extract_edges(self, img: torch.Tensor) -> torch.Tensor:
            if img.shape[1] == 3:
                gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
            else:
                gray = img.mean(dim=1, keepdim=True)

            gray = self._gaussian_blur(gray)
            magnitude, direction = self._compute_gradient(gray)
            magnitude = self._soft_nms(magnitude, direction)
            edges = self._soft_threshold(magnitude)
            return edges

        def _dilate_edges(self, edges: torch.Tensor) -> torch.Tensor:
            if self.edge_tolerance <= 0:
                return edges

            padding = self.edge_tolerance
            dilated = F.conv2d(edges, self.dilate_kernel, padding=padding)
            dilated = dilated / (dilated.max() + 1e-8)
            return dilated

        @torch.no_grad()
        def _strong_edge_mask(self, edge_strength: torch.Tensor) -> torch.Tensor:
            """
            edge_strength: (B,1,H,W) 已归一化到 [0,1]
            用 content 的边缘强度分位数生成 mask，只在强边缘区域约束。
            """
            if not self.strong_edge_only:
                return torch.ones_like(edge_strength)

            q = float(self.strong_edge_quantile)
            q = max(0.0, min(1.0, q))

            B = edge_strength.shape[0]
            flat = edge_strength.view(B, -1)
            thr = torch.quantile(flat, q, dim=1, keepdim=True).view(B, 1, 1, 1)
            return (edge_strength >= thr).float()

        def forward(
                self,
                pred: torch.Tensor,
                content: torch.Tensor,
                return_edges: bool = False,
        ) -> torch.Tensor:
            # 1) 软 Canny 边缘
            pred_edges = self.extract_edges(pred)
            content_edges = self.extract_edges(content)

            # 2) 内容边缘膨胀：容忍度 / 晕染感
            content_edges_dilated = self._dilate_edges(content_edges)

            # 3) 归一化
            pred_edges_norm = pred_edges / (pred_edges.max() + 1e-8)
            content_edges_norm = content_edges_dilated / (content_edges_dilated.max() + 1e-8)

            # 4) 强边缘 mask（仅依赖 content）
            strong_mask = self._strong_edge_mask(content_edges_norm)  # (B,1,H,W)
            mask_sum = strong_mask.sum().clamp_min(1.0)

            # 5) Edge-map 一致性（仅强边缘区域）
            edge_diff = torch.abs(pred_edges_norm - content_edges_norm)
            edge_map_loss = (edge_diff * strong_mask).sum() / mask_sum

            # 6) 梯度一致性（Sobel gx/gy，仅强边缘区域）
            def _to_gray(x: torch.Tensor) -> torch.Tensor:
                if x.shape[1] == 3:
                    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                return x.mean(dim=1, keepdim=True)

            pred_gray = self._gaussian_blur(_to_gray(pred))
            cont_gray = self._gaussian_blur(_to_gray(content))

            pred_gx = F.conv2d(pred_gray, self.sobel_x, padding=1)
            pred_gy = F.conv2d(pred_gray, self.sobel_y, padding=1)
            cont_gx = F.conv2d(cont_gray, self.sobel_x, padding=1)
            cont_gy = F.conv2d(cont_gray, self.sobel_y, padding=1)

            grad_diff = (pred_gx - cont_gx).abs() + (pred_gy - cont_gy).abs()
            grad_loss = (grad_diff * strong_mask).sum() / mask_sum

            # 7) 伪边缘惩罚：pred 不应产生 content（膨胀后）不存在的边缘
            spurious_edge_penalty = (pred_edges_norm * (1 - content_edges_norm)).mean()

            total_loss = self.weight * (edge_map_loss + self.grad_weight * grad_loss + 0.25 * spurious_edge_penalty)

            if return_edges:
                return total_loss, {
                    'pred_edges': pred_edges_norm,
                    'content_edges': content_edges_norm,
                    'content_edges_dilated': content_edges_dilated,
                    'strong_mask': strong_mask,
                    'edge_map_loss': float(edge_map_loss.detach().cpu()),
                    'grad_loss': float(grad_loss.detach().cpu()),
                    'spurious': float(spurious_edge_penalty.detach().cpu()),
                }

            return total_loss


class TotalVariationLoss(nn.Module):
    """
    全变分损失 (Total Variation Loss)

    用于平滑图像，减少噪声和伪影。
    """

    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        计算 TV 损失

        Args:
            img: (B, C, H, W) 输入图像

        Returns:
            tv_loss: TV 损失
        """
        # 水平差分
        diff_h = img[:, :, :, 1:] - img[:, :, :, :-1]
        # 垂直差分
        diff_v = img[:, :, 1:, :] - img[:, :, :-1, :]

        # L1 范数
        tv_h = torch.abs(diff_h).mean()
        tv_v = torch.abs(diff_v).mean()

        return self.weight * (tv_h + tv_v)


class MultiScaleTextureLoss(nn.Module):
    """
    多尺度纹理损失

    在多个尺度上计算纹理损失，更好地捕获不同粒度的纹理特征。
    """

    def __init__(
            self,
            scales: list = [1.0, 0.5, 0.25],
            use_wavelet: bool = True,
            wavelet_levels: int = 1,
    ):
        super().__init__()

        self.scales = scales
        self.texture_losses = nn.ModuleList([
            DunhuangTextureLoss(
                use_wavelet=use_wavelet,
                wavelet_levels=wavelet_levels,
                use_multiscale=False,  # 每个子模块不再使用多尺度
            )
            for _ in scales
        ])

    def forward(
            self,
            pred: torch.Tensor,
            style: torch.Tensor,
            content: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """多尺度计算"""
        total_loss = 0.0
        loss_dict = {}

        for i, (scale, loss_fn) in enumerate(zip(self.scales, self.texture_losses)):
            if scale != 1.0:
                pred_scaled = F.interpolate(pred, scale_factor=scale, mode='bilinear', align_corners=False)
                style_scaled = F.interpolate(style, scale_factor=scale, mode='bilinear', align_corners=False)
                content_scaled = F.interpolate(content, scale_factor=scale, mode='bilinear',
                                               align_corners=False) if content is not None else None
            else:
                pred_scaled = pred
                style_scaled = style
                content_scaled = content

            loss, _ = loss_fn(pred_scaled, style_scaled, content_scaled)
            total_loss = total_loss + loss / len(self.scales)
            loss_dict[f'scale_{scale}'] = loss.item()

        loss_dict['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss

        return total_loss, loss_dict


class WaveletTextureLoss(nn.Module):
    """
    小波纹理损失 (专用版)

    直接在小波域计算损失，更精确地匹配纹理。
    """

    def __init__(self, levels: int = 2, use_gram: bool = True):
        super().__init__()
        self.use_gram = use_gram

        if HAS_WAVELET:
            self.wavelet = WaveletFrequencyDecompose(levels=levels)
        else:
            self.wavelet = None

    def gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        features = x.view(B, C, -1)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (C * H * W)

    def forward(self, pred: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """
        在小波域计算纹理损失
        """
        if self.wavelet is not None:
            _, pred_high = self.wavelet(pred)
            _, style_high = self.wavelet(style)
        else:
            # 回退
            pred_low = F.avg_pool2d(pred, 3, 1, 1)
            style_low = F.avg_pool2d(style, 3, 1, 1)
            pred_high = pred - pred_low
            style_high = style - style_low

        if self.use_gram:
            pred_gram = self.gram_matrix(pred_high)
            style_gram = self.gram_matrix(style_high)
            return F.mse_loss(pred_gram, style_gram)
        else:
            # 统计量匹配
            pred_mean = pred_high.mean(dim=[2, 3])
            pred_std = pred_high.std(dim=[2, 3]) + 1e-6
            style_mean = style_high.mean(dim=[2, 3])
            style_std = style_high.std(dim=[2, 3]) + 1e-6

            mean_loss = F.mse_loss(pred_mean, style_mean)
            std_loss = F.mse_loss(pred_std, style_std)

            return mean_loss + std_loss


class GramStyleLoss(nn.Module):
    """
    Gram 矩阵风格损失

    经典的风格损失，用于匹配特征图的 Gram 矩阵。
    """

    def __init__(self):
        super().__init__()

    def gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        features = x.view(B, C, -1)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (C * H * W)

    def forward(self, pred_features: torch.Tensor, style_features: torch.Tensor) -> torch.Tensor:
        pred_gram = self.gram_matrix(pred_features)
        style_gram = self.gram_matrix(style_features)
        return F.mse_loss(pred_gram, style_gram)


class MeanStdStyleLoss(nn.Module):
    """
    均值-标准差风格损失

    匹配特征图的均值和标准差，类似 AdaIN。
    """

    def __init__(self):
        super().__init__()

    def forward(self, pred_features: torch.Tensor, style_features: torch.Tensor) -> torch.Tensor:
        pred_mean = pred_features.mean(dim=[2, 3])
        pred_std = pred_features.std(dim=[2, 3]) + 1e-6

        style_mean = style_features.mean(dim=[2, 3])
        style_std = style_features.std(dim=[2, 3]) + 1e-6

        mean_loss = F.mse_loss(pred_mean, style_mean)
        std_loss = F.mse_loss(pred_std, style_std)

        return mean_loss + std_loss


# =============================================================================
# 测试
# =============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing DunhuangTextureLoss on {device}")

    # 测试数据
    pred = torch.rand(2, 64, 64, 64, device=device)
    style = torch.rand(2, 64, 64, 64, device=device)

    # 测试 DunhuangTextureLoss
    print("\n1. Testing DunhuangTextureLoss...")
    loss_fn = DunhuangTextureLoss(use_wavelet=HAS_WAVELET).to(device)
    loss_val, loss_dict = loss_fn(pred, style)
    print(f"   Loss: {loss_val.item():.4f}")
    print(f"   Details: {loss_dict}")

    # 测试 EdgeAwareLoss (软 Canny + 晕染感)
    print("\n2. Testing EdgeAwareLoss (Soft Canny + Blur Effect)...")
    edge_loss = EdgeAwareLoss(
        weight=1.0,
        blur_sigma=1.0,
        edge_tolerance=2,  # 允许 2 像素偏移
        soft_threshold=0.1,
        use_soft_nms=True,
    ).to(device)

    pred_img = torch.rand(2, 3, 64, 64, device=device)
    content_img = torch.rand(2, 3, 64, 64, device=device)  # 和内容图比较

    loss_val, edge_maps = edge_loss(pred_img, content_img, return_edges=True)
    print(f"   Loss: {loss_val.item():.4f}")
    print(f"   Pred edges shape: {edge_maps['pred_edges'].shape}")
    print(f"   Content edges shape: {edge_maps['content_edges'].shape}")

    # 测试 TotalVariationLoss
    print("\n3. Testing TotalVariationLoss...")
    tv_loss = TotalVariationLoss().to(device)
    loss_val = tv_loss(pred_img)
    print(f"   Loss: {loss_val.item():.4f}")

    # 测试梯度
    print("\n4. Testing gradient flow...")
    pred.requires_grad = True
    loss, _ = loss_fn(pred, style)
    loss.backward()
    print(f"   Gradient exists: {pred.grad is not None}")

    # 测试 EdgeAwareLoss 梯度
    print("\n5. Testing EdgeAwareLoss gradient flow...")
    pred_img_grad = torch.rand(2, 3, 64, 64, device=device, requires_grad=True)
    content_img_grad = torch.rand(2, 3, 64, 64, device=device)
    loss_edge = edge_loss(pred_img_grad, content_img_grad)
    loss_edge.backward()
    print(f"   EdgeAwareLoss gradient exists: {pred_img_grad.grad is not None}")
    print(f"   Gradient norm: {pred_img_grad.grad.norm().item():.4f}")

    print("\n✓ All tests passed!")