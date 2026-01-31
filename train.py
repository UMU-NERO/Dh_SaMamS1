"""
Dh-SaMam 训练脚本 v2.12 - 固定权重版本

改进说明:
1. 移除 Phase 1/2/3 分阶段机制
2. 使用固定权重，避免训练过程中优化目标突变
3. 消除 Phase 切换时的伪影和结构混乱问题
4. 保留 v2.11 的 Gram matrix 归一化修复
"""

import os
import sys
import argparse
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms, models
from PIL import Image
import random
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import DhSaMam, create_model_from_config
from models.numerical import check_tensor, NaNDetectedError

from losses import (
    VGGPerceptualLoss,
    DunhuangTextureLoss,
    EdgeAwareLoss,
    TotalVariationLoss,
    LowFreqStructureLoss,
)
from losses.dh_loss import DunhuangColorLoss
from data.transforms import DunhuangAgingAugment, get_train_transforms, get_style_transforms


def setup_logger(log_dir: str, name: str = "train") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


class DunhuangStyleTransferDataset(Dataset):
    MAX_RETRY = 10

    def __init__(self, content_dir: str, style_dir: str, image_size: int = 256,
                 crop_size: int = 256, use_aging: bool = True, augment: bool = True,limit: Optional[int] = None):
        self.content_dir = Path(content_dir)
        self.style_dir = Path(style_dir)
        self.image_size = image_size

        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.content_images = sorted([x for x in self.content_dir.glob("*.*") if x.suffix.lower() in valid_extensions])
        self.style_images = sorted([x for x in self.style_dir.glob("*.*") if x.suffix.lower() in valid_extensions])
        if limit is not None:
            self.content_images = self.content_images[:limit]  # <--- 添加这一行

        if len(self.content_images) == 0:
            raise ValueError(f"No images in content: {content_dir}")
        if len(self.style_images) == 0:
            raise ValueError(f"No images in style: {style_dir}")

        print(f"[Dataset] Content: {len(self.content_images)}, Style: {len(self.style_images)}")

        if augment:
            self.content_transform = transforms.Compose([
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop(crop_size),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05),
                transforms.ToTensor(),
            ])
            style_list = [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop(crop_size),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            ]
            if use_aging:
                style_list.append(DunhuangAgingAugment(prob=0.3))
            style_list.append(transforms.ToTensor())
            self.style_transform = transforms.Compose(style_list)
        else:
            self.content_transform = transforms.Compose([
                transforms.Resize((image_size, image_size)), transforms.ToTensor(),
            ])
            self.style_transform = self.content_transform

    def __len__(self):
        return len(self.content_images)

    def _load_image(self, path: Path, transform) -> torch.Tensor:
        for _ in range(self.MAX_RETRY):
            try:
                return transform(Image.open(path).convert('RGB'))
            except:
                continue
        return torch.rand(3, self.image_size, self.image_size)

    def __getitem__(self, idx):
        content = self._load_image(self.content_images[idx], self.content_transform)
        style = self._load_image(self.style_images[random.randint(0, len(self.style_images) - 1)], self.style_transform)
        return {'content': content, 'style': style}


# =============================================================================
# Style Loss (保留 v2.11 的修复)
# =============================================================================

class MultiScaleStyleLossV2(nn.Module):
    """
    修复版 Style Loss
    Gram matrix 归一化: gram / (H * W) 而非 gram / (C * H * W)
    """

    def __init__(self, normalize_gram: bool = True):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        for p in vgg.parameters():
            p.requires_grad = False

        self.slice1 = nn.Sequential(*list(vgg.children())[:2])   # relu1_1
        self.slice2 = nn.Sequential(*list(vgg.children())[2:7])  # relu2_1
        self.slice3 = nn.Sequential(*list(vgg.children())[7:12]) # relu3_1
        self.slice4 = nn.Sequential(*list(vgg.children())[12:21])# relu4_1
        self.slice5 = nn.Sequential(*list(vgg.children())[21:30])# relu5_1

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.layer_weights = [1.0, 1.0, 1.0, 1.0, 0.5]
        self.normalize_gram = normalize_gram

    def normalize(self, x):
        return (x - self.mean) / self.std

    def gram_matrix(self, x):
        B, C, H, W = x.shape
        f = x.view(B, C, -1)
        gram = torch.bmm(f, f.transpose(1, 2))
        if self.normalize_gram:
            gram = gram / (H * W)
        return gram

    def forward(self, output, style):
        output = self.normalize(output)
        style = self.normalize(style)

        total = 0.0
        x_out, x_sty = output, style

        for s, w in zip([self.slice1, self.slice2, self.slice3, self.slice4, self.slice5],
                        self.layer_weights):
            x_out = s(x_out)
            x_sty = s(x_sty)
            if w > 0:
                out_gram = self.gram_matrix(x_out)
                sty_gram = self.gram_matrix(x_sty)
                total += w * F.mse_loss(out_gram, sty_gram)

        return total


class MeanStdStyleLossV2(nn.Module):
    """AdaIN 风格损失"""

    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        for p in vgg.parameters():
            p.requires_grad = False

        self.slice1 = nn.Sequential(*list(vgg.children())[:2])
        self.slice2 = nn.Sequential(*list(vgg.children())[2:7])
        self.slice3 = nn.Sequential(*list(vgg.children())[7:12])
        self.slice4 = nn.Sequential(*list(vgg.children())[12:21])

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def normalize(self, x):
        return (x - self.mean) / self.std

    def calc_mean_std(self, f):
        return f.mean(dim=[2, 3]), f.std(dim=[2, 3]) + 1e-6

    def forward(self, output, style):
        output = self.normalize(output)
        style = self.normalize(style)

        total = 0.0
        x_out, x_sty = output, style

        for s in [self.slice1, self.slice2, self.slice3, self.slice4]:
            x_out = s(x_out)
            x_sty = s(x_sty)
            om, os = self.calc_mean_std(x_out)
            sm, ss = self.calc_mean_std(x_sty)
            total += F.mse_loss(om, sm) + F.mse_loss(os, ss)

        return total


# =============================================================================
# 其他损失函数
# =============================================================================

class SoftHistogramLoss(nn.Module):
    def __init__(self, num_bins: int = 64, sigma: float = 0.02):
        super().__init__()
        self.num_bins = num_bins
        self.sigma = sigma
        self.register_buffer('bin_centers', torch.linspace(0, 1, num_bins))

    def soft_histogram(self, x):
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1, 1)
        centers = self.bin_centers.view(1, 1, 1, -1)
        weights = torch.exp(-(x_flat - centers) ** 2 / (2 * self.sigma ** 2))
        hist = weights.sum(dim=2)
        return hist / (hist.sum(dim=2, keepdim=True) + 1e-8)

    def forward(self, output, style):
        out_hist = self.soft_histogram(output)
        sty_hist = self.soft_histogram(style)
        out_cdf = torch.cumsum(out_hist, dim=2)
        sty_cdf = torch.cumsum(sty_hist, dim=2)
        return torch.abs(out_cdf - sty_cdf).mean() + 0.5 * F.mse_loss(out_hist, sty_hist)


class LocalColorConsistencyLoss(nn.Module):
    def __init__(self, patch_size: int = 32, stride: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride

    def forward(self, output, style):
        B, C, H, W = output.shape
        patch_area = self.patch_size * self.patch_size

        out_unfold = F.unfold(output, self.patch_size, stride=self.stride)
        sty_unfold = F.unfold(style, self.patch_size, stride=self.stride)
        num_patches = out_unfold.shape[2]

        out_patches = out_unfold.view(B, C, patch_area, num_patches).permute(0, 3, 1, 2)
        sty_patches = sty_unfold.view(B, C, patch_area, num_patches).permute(0, 3, 1, 2)

        out_mean, sty_mean = out_patches.mean(dim=3), sty_patches.mean(dim=3)
        out_std, sty_std = out_patches.std(dim=3) + 1e-6, sty_patches.std(dim=3) + 1e-6

        sty_mean_g = sty_mean.mean(dim=1, keepdim=True)
        sty_std_g = sty_mean.std(dim=1, keepdim=True) + 1e-6

        range_pen = F.relu(((out_mean - sty_mean_g) / (sty_std_g * 2)).abs() - 1.5).mean()
        return F.mse_loss(out_mean.mean(1), sty_mean.mean(1)) + F.mse_loss(out_std.mean(1), sty_std.mean(1)) + 2.0 * range_pen


class ColorGradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('sobel_x', torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3))
        self.register_buffer('sobel_y', torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3))

    def forward(self, output, style):
        def grad_mag(x):
            gx = torch.cat([F.conv2d(x[:,c:c+1], self.sobel_x, padding=1) for c in range(3)], 1)
            gy = torch.cat([F.conv2d(x[:,c:c+1], self.sobel_y, padding=1) for c in range(3)], 1)
            return torch.sqrt(gx**2 + gy**2 + 1e-8)
        out_m, sty_m = grad_mag(output), grad_mag(style)
        return F.mse_loss(out_m.mean(dim=[2,3]), sty_m.mean(dim=[2,3])) + F.relu(out_m - sty_m.max() * 1.5).mean()


class ChannelRatioLoss(nn.Module):
    def forward(self, output, style):
        eps = 1e-6
        om, sm = output.mean(dim=[2,3]), style.mean(dim=[2,3])
        loss = (F.mse_loss(om[:,0]/(om[:,1]+eps), sm[:,0]/(sm[:,1]+eps)) +
                F.mse_loss(om[:,0]/(om[:,2]+eps), sm[:,0]/(sm[:,2]+eps)) +
                F.mse_loss(om[:,1]/(om[:,2]+eps), sm[:,1]/(sm[:,2]+eps)))
        green_ex = F.relu(om[:,1]/(om[:,0]+eps) - sm[:,1]/(sm[:,0]+eps) * 1.2)
        return loss + 2.0 * green_ex.mean()


class ColorStatisticsLoss(nn.Module):
    def forward(self, output, style):
        B, C, H, W = output.shape
        of, sf = output.view(B,C,-1), style.view(B,C,-1)
        om, sm = of.mean(2), sf.mean(2)
        os, ss = of.std(2)+1e-6, sf.std(2)+1e-6
        oc = torch.bmm(of - om.unsqueeze(2), (of - om.unsqueeze(2)).transpose(1,2)) / (H*W-1)
        sc = torch.bmm(sf - sm.unsqueeze(2), (sf - sm.unsqueeze(2)).transpose(1,2)) / (H*W-1)
        return F.mse_loss(om, sm) + F.mse_loss(os, ss) + 0.5 * F.mse_loss(oc, sc)


class ColorRangeConstraintLoss(nn.Module):
    def __init__(self, margin: float = 0.05):
        super().__init__()
        self.margin = margin

    def forward(self, output, style):
        B, C, H, W = output.shape
        sf = style.view(B, C, -1)
        smin = (sf.min(2)[0] - self.margin).view(B, C, 1, 1)
        smax = (sf.max(2)[0] + self.margin).view(B, C, 1, 1)
        return F.relu(smin - output).mean() + F.relu(output - smax).mean()


class ChannelCorrelationLoss(nn.Module):
    def forward(self, output, style):
        B, C, H, W = output.shape
        of, sf = output.view(B,C,-1), style.view(B,C,-1)
        def corr(x):
            xc = x - x.mean(2, keepdim=True)
            xn = xc / (xc.std(2, keepdim=True) + 1e-6)
            return torch.bmm(xn, xn.transpose(1,2)) / (H*W)
        return F.mse_loss(corr(of), corr(sf))


class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        gauss = torch.Tensor([math.exp(-(x - window_size//2)**2 / (2*sigma**2)) for x in range(window_size)])
        gauss = gauss / gauss.sum()
        _2D = gauss.unsqueeze(1).mm(gauss.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        self.window = _2D.expand(3, 1, window_size, window_size).contiguous()

    def forward(self, output, target):
        if self.window.device != output.device:
            self.window = self.window.to(output.device)
        C = output.shape[1]
        mu1 = F.conv2d(output, self.window, padding=self.window_size//2, groups=C)
        mu2 = F.conv2d(target, self.window, padding=self.window_size//2, groups=C)
        s1 = F.conv2d(output*output, self.window, padding=self.window_size//2, groups=C) - mu1*mu1
        s2 = F.conv2d(target*target, self.window, padding=self.window_size//2, groups=C) - mu2*mu2
        s12 = F.conv2d(output*target, self.window, padding=self.window_size//2, groups=C) - mu1*mu2
        C1, C2 = 0.01**2, 0.03**2
        ssim = ((2*mu1*mu2+C1)*(2*s12+C2)) / ((mu1*mu1+mu2*mu2+C1)*(s1+s2+C2))
        return 1 - ssim.mean()


# =============================================================================
# [v2.12] Loss Manager - 固定权重版本
# =============================================================================

class LossManager:
    """
    [v2.12] 固定权重版本

    移除 Phase 机制，使用固定权重训练全程
    避免权重切换导致的伪影和结构混乱
    """

    def __init__(self, device: torch.device, vgg_weights_path: Optional[str] = None):
        self.device = device

        # Style Losses
        self.style_loss = MultiScaleStyleLossV2(normalize_gram=True).to(device)
        self.mean_std_loss = MeanStdStyleLossV2().to(device)

        # Color Losses
        self.histogram_loss = SoftHistogramLoss(num_bins=64).to(device)
        self.local_color_loss = LocalColorConsistencyLoss(patch_size=32).to(device)
        self.color_gradient_loss = ColorGradientLoss().to(device)
        self.channel_ratio_loss = ChannelRatioLoss().to(device)
        self.color_stats_loss = ColorStatisticsLoss().to(device)
        self.color_range_loss = ColorRangeConstraintLoss(margin=0.05).to(device)
        self.channel_corr_loss = ChannelCorrelationLoss().to(device)

        # Content/Structure
        self.ssim_loss = SSIMLoss(window_size=11).to(device)
        self.vgg_loss = VGGPerceptualLoss(resize=True, weights_path=vgg_weights_path).to(device)
        self.ll_loss = LowFreqStructureLoss(
            levels=2, use_luma=True, loss_type="charbonnier",
            use_edge_weight=True, edge_thresh=0.15, edge_dilate=5, base_weight=0.3,
        ).to(device)

        # Other
        self.color_loss = DunhuangColorLoss(num_bins=64).to(device)
        self.texture_loss = DunhuangTextureLoss(
            use_wavelet=True, wavelet_levels=1, use_multiscale=True, use_gram=True
        ).to(device)
        self.edge_loss = EdgeAwareLoss().to(device)
        self.tv_loss = TotalVariationLoss(weight=1.0).to(device)

        # =====================================================================
        # [v2.12] 固定权重 - 全程不变
        #
        # 基于 Phase 2 的平衡权重，略微调整
        # =====================================================================
        self.weights = {
            # Content/Structure (保护结构)
            'content': 10.0,
            'ssim': 1.0,
            'll': 5.0,
            'edge': 1.0,

            # Style (风格迁移)
            'style_gram': 35.0,
            'style_mean_std': 6.0,
            'texture': 8.0,

            # Color (颜色匹配)
            'color_stats': 3.0,
            'histogram': 0.5,
            'channel_ratio': 0.5,
            'color_range': 2.0,
            'local_color': 1.0,
            'color_gradient': 0.3,
            'channel_corr': 0.2,
            'color': 1.0,

            # Regularization
            'tv': 2.0,
            'ortho': 0.05,
        }

    def compute_losses(self, output, content, style, model=None):
        loss_dict = {}
        total = torch.tensor(0.0, device=self.device)

        def add_loss(name, loss_fn, *args):
            nonlocal total
            w = self.weights.get(name, 0)
            if w > 0:
                l = loss_fn(*args)
                if isinstance(l, tuple):
                    l = l[0]
                loss_dict[name] = l.item()
                loss_dict[name + "_w"] = (w * l).item()
                total += w * l

        # Content
        add_loss('content', lambda: self.vgg_loss.content_loss(output, content, layers=[2, 3]))
        add_loss('ssim', self.ssim_loss, output, content)
        add_loss('ll', self.ll_loss, output, content)
        add_loss('edge', self.edge_loss, output, content)

        # Style
        add_loss('style_gram', self.style_loss, output, style)
        add_loss('style_mean_std', self.mean_std_loss, output, style)
        add_loss('texture', self.texture_loss, output, style)

        # Color
        add_loss('histogram', self.histogram_loss, output, style)
        add_loss('channel_ratio', self.channel_ratio_loss, output, style)
        add_loss('color_stats', self.color_stats_loss, output, style)
        add_loss('color_range', self.color_range_loss, output, style)
        add_loss('local_color', self.local_color_loss, output, style)
        add_loss('color_gradient', self.color_gradient_loss, output, style)
        add_loss('channel_corr', self.channel_corr_loss, output, style)
        add_loss('color', self.color_loss, output, style)

        # Reg
        add_loss('tv', self.tv_loss, output)
        if self.weights.get('ortho', 0) > 0 and model and hasattr(model, 'get_ortho_loss'):
            l = model.get_ortho_loss()
            loss_dict['ortho'] = l.item()
            total += self.weights['ortho'] * l

        loss_dict['total'] = total.item()
        return total, loss_dict


# =============================================================================
# Trainer v2.12 - 简化版
# =============================================================================

class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        self.output_dir = Path(args.output_dir)
        self.ckpt_dir = self.output_dir / 'checkpoints'
        self.sample_dir = self.output_dir / 'samples'
        self.log_dir = self.output_dir / 'logs'

        for d in [self.ckpt_dir, self.sample_dir, self.log_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.logger = setup_logger(str(self.log_dir), "train")

        self.logger.info("=" * 70)
        self.logger.info("Dh-SaMam Training v2.12 - Fixed Weights")
        self.logger.info("=" * 70)
        self.logger.info("[v2.12] 改进:")
        self.logger.info("  - 移除 Phase 1/2/3 分阶段机制")
        self.logger.info("  - 使用固定权重，避免优化目标突变")
        self.logger.info("  - 消除 Phase 切换时的伪影问题")
        self.logger.info("=" * 70)

        self.model = create_model_from_config(args.model_config).to(self.device)
        self.logger.info(f"Model: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M params")

        self.loss_manager = LossManager(self.device, args.vgg_weights)

        # 打印固定权重
        self.logger.info("\n[Fixed Weights]")
        w = self.loss_manager.weights
        self.logger.info(f"  Content: content={w['content']}, ssim={w['ssim']}, ll={w['ll']}, edge={w['edge']}")
        self.logger.info(f"  Style:   style_gram={w['style_gram']}, style_mean_std={w['style_mean_std']}, texture={w['texture']}")
        self.logger.info(f"  Color:   color_stats={w['color_stats']}, histogram={w['histogram']}, channel_ratio={w['channel_ratio']}")
        self.logger.info(f"  Reg:     tv={w['tv']}, ortho={w['ortho']}")

        self.train_dataset = DunhuangStyleTransferDataset(
            content_dir=args.content_dir, style_dir=args.style_dir,
            image_size=args.image_size,
            use_aging=args.use_aging,
            augment=True,
            limit = 5000
        )
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True
        )

        self.optimizer = AdamW(self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # 简化学习率调度: warmup + cosine annealing
        warmup_iters = args.warmup_epochs * len(self.train_loader)
        total_iters = args.epochs * len(self.train_loader)

        warmup = LinearLR(self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_iters)
        cosine = CosineAnnealingLR(self.optimizer, T_max=total_iters - warmup_iters, eta_min=1e-6)
        self.scheduler = SequentialLR(self.optimizer, [warmup, cosine], milestones=[warmup_iters])

        self.scaler = GradScaler() if args.amp else None
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')

        if args.resume:
            self._load_checkpoint(args.resume)

    def train_epoch(self, epoch):
        self.model.train()

        w = self.loss_manager.weights
        self.logger.info(f"\nEpoch {epoch+1}/{self.args.epochs} | LR: {self.optimizer.param_groups[0]['lr']:.2e}")

        epoch_losses = {}
        num_batches = 0
        start = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            content = batch['content'].to(self.device)
            style = batch['style'].to(self.device)

            self.optimizer.zero_grad()

            with autocast(enabled=self.args.amp):
                output = self.model(content, style)
                loss, loss_dict = self.loss_manager.compute_losses(output, content, style, self.model)

            if torch.isnan(loss):
                self.logger.warning(f"NaN at batch {batch_idx}")
                continue

            if self.args.amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            self.scheduler.step()

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0) + v
            num_batches += 1
            self.global_step += 1

            if (batch_idx + 1) % self.args.log_interval == 0:
                eta = (time.time() - start) / (batch_idx + 1) * (len(self.train_loader) - batch_idx - 1)
                self.logger.info(
                    f"  [{batch_idx+1}/{len(self.train_loader)}] "
                    f"total={loss_dict['total']:.2f} "
                    f"style_gram={loss_dict.get('style_gram', 0):.4f} "
                    f"content={loss_dict.get('content', 0):.2f} "
                    f"ssim={loss_dict.get('ssim', 0):.3f} "
                    f"ETA: {eta:.0f}s"
                )

        return {k: v / max(1, num_batches) for k, v in epoch_losses.items()}

    def save_samples(self, epoch):
        self.model.eval()
        with torch.no_grad():
            batch = next(iter(self.train_loader))
            c, s = batch['content'][:4].to(self.device), batch['style'][:4].to(self.device)
            o = self.model(c, s)
            from torchvision.utils import save_image, make_grid
            grid = make_grid(torch.cat([c, s, o], 0), nrow=4, padding=2, normalize=True)
            save_image(grid, self.sample_dir / f"epoch_{epoch+1:04d}.png")

    def save_checkpoint(self, epoch, loss, is_best=False):
        ckpt = {
            'epoch': epoch,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'loss': loss,
            'best_loss': self.best_loss,
            'weights': self.loss_manager.weights,  # 保存权重配置
        }
        torch.save(ckpt, self.ckpt_dir / 'latest.pth')
        if is_best:
            torch.save(ckpt, self.ckpt_dir / 'best.pth')
            self.logger.info(f"  ★ Best: {loss:.4f}")
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, self.ckpt_dir / f'epoch_{epoch+1:04d}.pth')

    def _load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            self.optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt:
            self.scheduler.load_state_dict(ckpt['scheduler'])
        if 'epoch' in ckpt:
            self.current_epoch = ckpt['epoch'] + 1
        if 'best_loss' in ckpt:
            self.best_loss = ckpt['best_loss']
        self.logger.info(f"Resumed from epoch {self.current_epoch}")

    def train(self):
        self.logger.info(f"\nStarting from epoch {self.current_epoch + 1}")
        t0 = time.time()

        for epoch in range(self.current_epoch, self.args.epochs):
            avg = self.train_epoch(epoch)

            self.logger.info(
                f"Epoch {epoch+1}: total={avg.get('total',0):.2f} | "
                f"style_gram={avg.get('style_gram',0):.4f} | "
                f"content={avg.get('content',0):.2f} | "
                f"ssim={avg.get('ssim',0):.3f}"
            )

            if (epoch + 1) % self.args.sample_interval == 0:
                self.save_samples(epoch)

            curr = avg.get('total', float('inf'))
            is_best = curr < self.best_loss
            if is_best:
                self.best_loss = curr
            if (epoch + 1) % self.args.save_interval == 0 or is_best:
                self.save_checkpoint(epoch, curr, is_best)

        self.logger.info(f"\nDone in {(time.time()-t0)/3600:.2f}h, best: {self.best_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="v2.12 - Fixed Weights Training")
    parser.add_argument('--content_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainA')
    parser.add_argument('--style_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainB')
    parser.add_argument('--output_dir', type=str, default='/root/autodl-tmp/DHmamba/Checkpoints/test_vlastXW')
    parser.add_argument('--model_config', type=str, default='base')
    parser.add_argument('--vgg_weights', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--use_aging', action='store_true', default=False)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--sample_interval', type=int, default=5)
    parser.add_argument('--save_interval', type=int, default=10)
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()


    Trainer(args).train()


if __name__ == '__main__':
    main()