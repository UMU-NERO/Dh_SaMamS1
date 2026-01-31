import os
import sys
import argparse
import shutil
import time
import math
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.utils import save_image
from PIL import Image
from scipy import linalg
from tqdm import tqdm

# 尝试导入 LPIPS
try:
    import lpips

    HAS_LPIPS = True
except ImportError:
    print("Warning: 'lpips' library not found. LPIPS metric will be skipped.")
    print("Install via: pip install lpips")
    HAS_LPIPS = False

# 确保项目根目录在 path 中
sys.path.append(os.getcwd())

# 导入项目模块
try:
    from models.dh_samam import DhSaMam
    from models.numerical import check_tensor
except ImportError:
    print("Error: Could not import project modules. Please run this script from the project root directory.")
    sys.exit(1)


# =========================================================
# 自然排序函数
# =========================================================
def natural_sort_key(s):
    """
    自然排序键函数，正确处理文件名中的数字
    例如: Train (1), Train (8), Train (10) -> 按 1, 8, 10 排序
    而不是字典序: Train (1), Train (10), Train (8)
    """
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r'(\d+)', s)]


# =========================================================
# 1. 数据集定义
# =========================================================
class EvaluationDataset(Dataset):
    def __init__(self, content_dir, style_dir, image_size=256):
        self.content_paths = self._get_images(content_dir)
        self.style_paths = self._get_images(style_dir)
        self.image_size = image_size

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

        if not self.content_paths:
            raise ValueError(f"No images found in {content_dir}")
        if not self.style_paths:
            raise ValueError(f"No images found in {style_dir}")

    def _get_images(self, path):
        """获取并自然排序图片文件"""
        exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        files = [f for f in os.listdir(path) if os.path.splitext(f)[1].lower() in exts]

        # 使用自然排序，确保 Train (1), Train (8), Train (10) 按数字顺序排列
        return sorted(
            [os.path.join(path, f) for f in files],
            key=lambda x: natural_sort_key(os.path.basename(x))
        )

    def __len__(self):
        # 以内容图数量为准，风格图随机或循环匹配
        return len(self.content_paths)

    def __getitem__(self, idx):
        c_path = self.content_paths[idx]
        # 按索引顺序配对
        s_path = self.style_paths[idx % len(self.style_paths)]

        c_img = Image.open(c_path).convert('RGB')
        s_img = Image.open(s_path).convert('RGB')

        return {
            'content': self.transform(c_img),
            'style': self.transform(s_img),
            'name': os.path.splitext(os.path.basename(c_path))[0]
        }

    def print_pairing_check(self, num_samples=10):
        """打印配对情况供检查"""
        print("\n" + "=" * 60)
        print("  Image Pairing Verification")
        print("=" * 60)
        print(f"  Total Content Images: {len(self.content_paths)}")
        print(f"  Total Style Images:   {len(self.style_paths)}")
        print("-" * 60)
        print(f"  {'Index':<8} {'Content':<25} {'Style':<25}")
        print("-" * 60)

        for i in range(min(num_samples, len(self.content_paths))):
            c_name = os.path.basename(self.content_paths[i])
            s_name = os.path.basename(self.style_paths[i % len(self.style_paths)])
            print(f"  [{i:<5}]  {c_name:<25} <--> {s_name:<25}")

        if len(self.content_paths) > num_samples:
            print(f"  ... and {len(self.content_paths) - num_samples} more pairs")

        print("=" * 60 + "\n")


# =========================================================
# 2. FID 计算器 (独立实现，不依赖 pytorch-fid)
# =========================================================
class FIDCalculator:
    def __init__(self, device, unified_size=None):
        """
        Args:
            device: torch device
            unified_size: 统一的图片尺寸，确保公平比较。如果为None则不预先resize
        """
        self.device = device
        self.unified_size = unified_size

        # 使用 torchvision 的 InceptionV3
        self.inception = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        self.inception.fc = nn.Identity()  # 移除分类层
        self.inception.eval().to(device)

        # Inception 需要特定的预处理
        self.transform = transforms.Compose([
            transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 如果指定了统一尺寸，先resize到该尺寸
        if unified_size:
            self.pre_resize = transforms.Resize(
                (unified_size, unified_size),
                interpolation=transforms.InterpolationMode.BILINEAR
            )
        else:
            self.pre_resize = None

    @torch.no_grad()
    def extract_features(self, img_tensor):
        """img_tensor: (B, 3, H, W) range [0, 1]"""
        # 先统一尺寸（如果指定）
        if self.pre_resize:
            img_tensor = self.pre_resize(img_tensor)
        # 再Resize到299和Normalize
        x = self.transform(img_tensor)
        return self.inception(x)

    def calculate_stats_from_folder(self, folder_path):
        """计算文件夹内图片的均值和协方差"""
        features = []
        files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

        if not files:
            return None, None

        # 打印尺寸信息
        sample_img = Image.open(files[0])
        print(f"    Source image size: {sample_img.size}")
        if self.unified_size:
            print(f"    Unified to: {self.unified_size}x{self.unified_size}")

        batch_size = 32
        for i in range(0, len(files), batch_size):
            batch_files = files[i:i + batch_size]
            batch_imgs = []
            for f in batch_files:
                img = Image.open(f).convert('RGB')
                batch_imgs.append(transforms.ToTensor()(img))

            batch_tensor = torch.stack(batch_imgs).to(self.device)
            feat = self.extract_features(batch_tensor)
            features.append(feat.cpu().numpy())

        features = np.concatenate(features, axis=0)
        mu = np.mean(features, axis=0)
        sigma = np.cov(features, rowvar=False)
        return mu, sigma

    def calculate_fid_score(self, mu1, sigma1, mu2, sigma2, eps=1e-6):
        """Numpy implementation of Frechet Distance"""
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)

        diff = mu1 - mu2

        # Product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            print("FID calculation: adding eps to diagonal of cov estimates")
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                print(f"Imaginary component {m}")
            covmean = covmean.real

        tr_covmean = np.trace(covmean)
        return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)



# =========================================================
# 2.5. CFSD 计算器 (Content Feature Structural Distance)
# =========================================================
class CFSDCalculator(nn.Module):
    """
    Content Feature Structural Distance (CFSD)
    Ref: "Style Injection in Diffusion" (CVPR 2024), Eq.(7).

    Steps:
      1) Extract feature map from VGG19 conv3_1 (after ReLU) -> F in R^{B x (HW) x C}
      2) Similarity map M = F @ F^T  (per image)  -> R^{B x HW x HW}
      3) Correlation map S = softmax(M, dim=-1)
      4) CFSD = (1/HW) * sum_i KL(S_c[i] || S_cs[i])
    """
    def __init__(self, device, eps=1e-8):
        super().__init__()
        self.device = device
        self.eps = eps

        # VGG19 conv3_1 feature (after ReLU). torchvision vgg19.features[:12] ends at relu3_1.
        self.vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:12].eval().to(device)
        for p in self.vgg.parameters():
            p.requires_grad_(False)

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    @torch.no_grad()
    def extract_patch_features(self, x):
        """
        x: (B,3,H,W) in [0,1]
        return: (B, HW, C)
        """
        mean = self.mean.to(x.device)
        std  = self.std.to(x.device)
        x = (x - mean) / std
        feat = self.vgg(x)  # (B, C, Hf, Wf)
        b, c, hf, wf = feat.shape
        feat = feat.view(b, c, hf * wf).transpose(1, 2).contiguous()  # (B, HW, C)
        return feat

    @torch.no_grad()
    def forward(self, content, stylized):
        """
        StyleID-compatible CFSD:
          - Use cosine similarity between patch features (L2-normalized)
          - Convert each row to a probability distribution with softmax
          - CFSD = mean over rows of KL(P_content || P_stylized), returned per image (B,)
        content, stylized: (B,3,H,W) in [0,1]
        """
        Fc = self.extract_patch_features(content)   # (B, N, C)
        Fs = self.extract_patch_features(stylized)  # (B, N, C)

        # Cosine similarity: normalize per patch over channel dim
        Fc = F.normalize(Fc, p=2, dim=-1)
        Fs = F.normalize(Fs, p=2, dim=-1)

        Mc = torch.bmm(Fc, Fc.transpose(1, 2))  # (B, N, N), in [-1, 1]
        Ms = torch.bmm(Fs, Fs.transpose(1, 2))  # (B, N, N), in [-1, 1]

        # Optional: remove trivial self-correlation to better reflect structure
        n = Mc.shape[-1]
        eye = torch.eye(n, device=Mc.device, dtype=torch.bool).unsqueeze(0)
        Mc = Mc.masked_fill(eye, -1e4)
        Ms = Ms.masked_fill(eye, -1e4)

        # Row-wise distributions
        Pc = F.softmax(Mc, dim=-1)
        Ps = F.softmax(Ms, dim=-1)

        logPc = torch.log(Pc.clamp_min(self.eps))
        logPs = torch.log(Ps.clamp_min(self.eps))

        # KL per row, then mean over rows -> per-image CFSD
        kl_rows = (Pc * (logPc - logPs)).sum(dim=-1)  # (B, N)
        return kl_rows.mean(dim=-1)  # (B,)




# =========================================================
# 3. 模型加载 (复用 test.py 逻辑)
# =========================================================
def load_model(checkpoint_path, device):
    print(f"Loading checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    # 1. 尝试提取配置
    if 'model_config' in ckpt:
        config = ckpt['model_config']
        print(f"Loaded config from checkpoint: dim={config.get('dim')}")
    else:
        print("Warning: No config found in checkpoint. Using default config.")
        config = {
            'dim': 96, 'patch_size': 4, 'enc_depths': [2, 2, 2], 'dec_depth': 2,
            'ssm_dim': 16, 'representation_dim': 64,
            'use_hierarchical': True, 'use_multiscale_decoder': True,
            'use_hsv_modulator': True, 'modulate_dt': True
        }

    # 2. 实例化模型
    model = DhSaMam(
        dim=config.get('dim', 96),
        patch_size=config.get('patch_size', 4),
        enc_depths=config.get('enc_depths', [2, 2, 2]),
        dec_depth=config.get('dec_depth', 2),
        ssm_dim=config.get('ssm_dim', 16),
        representation_dim=config.get('representation_dim', 64),
        use_hierarchical=config.get('use_hierarchical', True),
        use_multiscale_decoder=config.get('use_multiscale_decoder', True),
        use_hsv_modulator=config.get('use_hsv_modulator', True),
        modulate_dt=config.get('modulate_dt', True),
        # 兼容性参数
        use_color_skip=config.get('use_color_skip', True)
    ).to(device)

    # 3. 加载权重
    state_dict = None
    if 'ema_state_dict' in ckpt:
        print("Using EMA weights.")
        state_dict = ckpt['ema_state_dict']
    elif 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt

    # 处理前缀 (module. 或 shadow.)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[7:]
        elif k.startswith('shadow.'):
            k = k[7:]
        new_state_dict[k] = v

    try:
        model.load_state_dict(new_state_dict, strict=True)
    except Exception as e:
        print(f"Strict loading failed ({e}), trying non-strict...")
        model.load_state_dict(new_state_dict, strict=False)

    model.eval()
    return model


# =========================================================
# 4. 主评估流程
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="Dh-SaMam Evaluation")
    parser.add_argument('--checkpoint', type=str,
                        default='/root/autodl-tmp/DHmamba/Checkpoints/test_vlastXW/checkpoints/best.pth',
                        help='Path to .pth file')
    parser.add_argument('--content_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainA',
                        help='Path to content images')
    parser.add_argument('--style_dir', type=str, default='/root/autodl-tmp/DunHuangDataset-S5/trainB',
                        help='Path to style images')
    parser.add_argument('--output_dir', type=str, default='/root/autodl-tmp/DHmamba/Ablation',
                        help='Path to save outputs')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--image_size', type=int, default=256, help='Model input size')
    parser.add_argument('--fid_size', type=int, default=None,
                        help='Unified size for FID calculation. If not set, uses --image_size')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--verify_only', action='store_true',
                        help='Only verify image pairing without running evaluation')
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    temp_gen_dir = os.path.join(args.output_dir, "generated_images")
    os.makedirs(temp_gen_dir, exist_ok=True)

    # 1. 准备数据
    dataset = EvaluationDataset(args.content_dir, args.style_dir, args.image_size)

    # 打印配对验证信息
    dataset.print_pairing_check(num_samples=15)

    # 如果只是验证配对，到此结束
    if args.verify_only:
        print("Verification complete. Use without --verify_only to run full evaluation.")
        return

    # 2. 加载模型
    model = load_model(args.checkpoint, device)

    # 3. 准备数据加载器
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"Evaluating on {len(dataset)} pairs...")

    # 4. 初始化指标工具
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval() if HAS_LPIPS else None

    # FID统一尺寸：默认使用模型输入尺寸
    fid_size = args.fid_size if args.fid_size else args.image_size
    print(f"\n[FID Config] Unified size for FID calculation: {fid_size}x{fid_size}")
    fid_calc = FIDCalculator(device, unified_size=fid_size)

    # CFSD: additional content fidelity metric (lower is better)
    cfsd_calc = CFSDCalculator(device).to(device).eval()

    # 5. 生成图像并计算逐图指标 (LPIPS)
    lpips_scores = []
    cfsd_scores = []

    print("\n[Phase 1] Generating Images & Calculating LPIPS...")
    with torch.no_grad():
        for batch in tqdm(loader):
            content = batch['content'].to(device)
            style = batch['style'].to(device)
            names = batch['name']

            # 推理
            output = model(content, style).clamp(0, 1)

            # LPIPS: Output vs Content
            if lpips_fn:
                # LPIPS 需要 [-1, 1]
                val = lpips_fn(output * 2 - 1, content * 2 - 1).flatten()
                lpips_scores.extend(val.cpu().numpy().tolist())

            # CFSD: Output vs Content (spatial correlation distance)
            # Returns per-image values; lower is better
            cfsd_val = cfsd_calc(content, output)
            cfsd_scores.extend(cfsd_val.cpu().numpy().tolist())

            # 保存图片 (用于 FID 计算)
            for i in range(len(output)):
                save_path = os.path.join(temp_gen_dir, f"{names[i]}.png")
                save_image(output[i], save_path)

    avg_lpips = np.mean(lpips_scores) if lpips_scores else 0.0
    avg_cfsd = np.mean(cfsd_scores) if cfsd_scores else 0.0
    print(f"  > Average LPIPS (Content Distance): {avg_lpips:.4f}")
    print(f"  > Average CFSD (Content Structure Distance): {avg_cfsd:.4f}")

    # 6. 计算 FID (Output vs Style)
    print("\n[Phase 2] Calculating FID (Style Consistency)...")
    print("  Computing statistics for Style directory...")
    mu_style, sigma_style = fid_calc.calculate_stats_from_folder(args.style_dir)

    print("  Computing statistics for Generated directory...")
    mu_gen, sigma_gen = fid_calc.calculate_stats_from_folder(temp_gen_dir)

    if mu_style is not None and mu_gen is not None:
        fid_score = fid_calc.calculate_fid_score(mu_gen, sigma_gen, mu_style, sigma_style)
        print(f"  > FID (Generated vs Style): {fid_score:.4f}")
    else:
        fid_score = float('nan')
        print("  > FID Calculation failed (empty directories?)")

    # 7. 计算 ArtFID (综合指标)
    # 您的项目中使用的定义: ArtFID = FID_style * (1 + LPIPS)
    # 含义: 结合了风格相似度(FID)和内容保留度(LPIPS)
    art_fid = fid_score * (1 + avg_lpips)

    # 8. 输出报告
    report = [
        "\n" + "=" * 60,
        "  Dh-SaMam Evaluation Report",
        "=" * 60,
        f"Checkpoint:    {os.path.basename(args.checkpoint)}",
        f"Images:        {len(dataset)}",
        f"Model Size:    {args.image_size}x{args.image_size}",
        f"FID Calc Size: {fid_size}x{fid_size}",
        "-" * 60,
        f"{'Metric':<20} | {'Value':<10} | {'Description'}",
        "-" * 60,
        f"{'FID (Style) ↓':<20} | {fid_score:<10.4f} | Style Distribution Distance",
        f"{'LPIPS (Content) ↓':<20} | {avg_lpips:<10.4f} | Perceptual Distance to Content",
        f"{'CFSD (Content) ↓':<20} | {avg_cfsd:<10.4f} | Patch Correlation KL Distance",
        f"{'ArtFID ↓':<20} | {art_fid:<10.4f} | FID * (1 + LPIPS)",
        "=" * 60
    ]

    print('\n'.join(report))

    # 保存报告
    with open(os.path.join(args.output_dir, "metrics.txt"), "w") as f:
        f.write('\n'.join(report))

    # 清理临时文件 (可选)
    # shutil.rmtree(temp_gen_dir)
    print(f"\nGenerated images saved to: {temp_gen_dir}")


if __name__ == '__main__':
    main()
