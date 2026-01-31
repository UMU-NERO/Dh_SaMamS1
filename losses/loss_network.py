# losses/loss_network.py
"""
VGG Perceptual Loss - Fixed Version v5

修复内容:
1. Gram 矩阵统一归一化 (C * H * W)
2. 支持 Mean/Std 和 Gram 两种风格损失
3. Identity Loss 支持
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class VGGPerceptualLoss(nn.Module):
    """
    VGG19-based Perceptual Loss
    """

    def __init__(self, resize=True, weights_path=None):
        super(VGGPerceptualLoss, self).__init__()

        # Load VGG19
        if weights_path is not None:
            print(f"Loading VGG weights from: {weights_path}")
            vgg = torchvision.models.vgg19(pretrained=False)
            state_dict = torch.load(weights_path, map_location='cpu')
            vgg.load_state_dict(state_dict)
        else:
            try:
                vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
            except:
                vgg = torchvision.models.vgg19(pretrained=True)

        # Extract feature layers
        blocks = []
        blocks.append(vgg.features[:4].eval())   # relu1_1
        blocks.append(vgg.features[4:9].eval())  # relu2_1
        blocks.append(vgg.features[9:18].eval()) # relu3_1
        blocks.append(vgg.features[18:27].eval())# relu4_1

        for bl in blocks:
            for p in bl.parameters():
                p.requires_grad = False

        self.blocks = nn.ModuleList(blocks)
        self.resize = resize

        # ImageNet normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def extract_features(self, x):
        """Extract features from all layers"""
        if x.shape[1] != 3:
            x = x.repeat(1, 3, 1, 1)

        x = (x - self.mean) / self.std

        if self.resize:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)

        return features

    def calc_mean_std(self, feat, eps=1e-5):
        """Calculate feature mean and std"""
        B, C, H, W = feat.shape
        feat_flat = feat.view(B, C, -1)
        mean = feat_flat.mean(dim=2)
        std = feat_flat.std(dim=2) + eps
        return mean, std

    def gram_matrix(self, feat):
        """Calculate Gram matrix with full normalization"""
        B, C, H, W = feat.shape
        feat_flat = feat.view(B, C, -1)
        gram = torch.bmm(feat_flat, feat_flat.transpose(1, 2))
        gram = gram / (C * H * W)  # Full normalization
        return gram

    def forward(self, input, target, feature_layers=[0, 1, 2, 3], style_layers=[0, 1, 2, 3],
                style_loss_type='mean_std'):
        """
        Calculate perceptual loss

        Args:
            input: Generated image
            target: Target image
            feature_layers: Layers for content loss
            style_layers: Layers for style loss
            style_loss_type: 'mean_std' or 'gram'
        """
        input_features = self.extract_features(input)
        target_features = self.extract_features(target)

        loss_content = 0.0
        loss_style = 0.0

        for i, (feat_in, feat_tar) in enumerate(zip(input_features, target_features)):
            # Content loss
            if i in feature_layers:
                loss_content += F.mse_loss(feat_in, feat_tar)

            # Style loss
            if i in style_layers:
                if style_loss_type == 'mean_std':
                    mean_in, std_in = self.calc_mean_std(feat_in)
                    mean_tar, std_tar = self.calc_mean_std(feat_tar)
                    loss_style += F.mse_loss(mean_in, mean_tar)
                    loss_style += F.mse_loss(std_in, std_tar)
                else:
                    gram_in = self.gram_matrix(feat_in)
                    gram_tar = self.gram_matrix(feat_tar)
                    loss_style += F.mse_loss(gram_in, gram_tar)

        return loss_content, loss_style

    def content_loss(self, input, target, layers=[2, 3]):
        """Calculate content loss only"""
        input_features = self.extract_features(input)
        target_features = self.extract_features(target)

        loss = 0.0
        for i in layers:
            loss += F.mse_loss(input_features[i], target_features[i])

        return loss


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    loss_fn = VGGPerceptualLoss(weights_path=None).to(device)

    x = torch.rand(2, 3, 256, 256).to(device)
    y = torch.rand(2, 3, 256, 256).to(device)

    loss_c, loss_s = loss_fn(x, y, style_loss_type='mean_std')
    print(f"[Mean/Std] Content: {loss_c.item():.4f}, Style: {loss_s.item():.4f}")

    loss_c, loss_s = loss_fn(x, y, style_loss_type='gram')
    # 改成 .8f 或科学计数法
    print(f"[Gram] Content: {loss_c.item():.4f}, Style: {loss_s.item():.2e}")
