# data/transforms.py
"""
Data transforms for Dh-SaMam training
"""

import random
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
import numpy as np


class DunhuangAgingAugment:
    """
    Simulate aging effects on Dunhuang murals
    """

    def __init__(self, prob=0.3):
        self.prob = prob

    def __call__(self, img):
        if random.random() > self.prob:
            return img

        # Random aging effect
        effect = random.choice(['fade', 'noise', 'blur', 'sepia'])

        if effect == 'fade':
            # Reduce saturation
            factor = random.uniform(0.5, 0.9)
            img = TF.adjust_saturation(img, factor)

        elif effect == 'noise':
            # Add slight noise
            img_tensor = TF.to_tensor(img)
            noise = torch.randn_like(img_tensor) * random.uniform(0.02, 0.05)
            img_tensor = (img_tensor + noise).clamp(0, 1)
            img = TF.to_pil_image(img_tensor)

        elif effect == 'blur':
            # Slight blur
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

        elif effect == 'sepia':
            # Sepia tone
            img_array = np.array(img).astype(np.float32)
            sepia_filter = np.array([
                [0.393, 0.769, 0.189],
                [0.349, 0.686, 0.168],
                [0.272, 0.534, 0.131]
            ])
            sepia_img = img_array @ sepia_filter.T
            sepia_img = np.clip(sepia_img, 0, 255).astype(np.uint8)

            # Blend with original
            alpha = random.uniform(0.3, 0.6)
            blended = (1 - alpha) * img_array + alpha * sepia_img
            img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))

        return img


class AdaptiveContentAbstraction:
    """
    Structure-guided content abstraction
    """

    def __init__(self, prob=0.2, abstraction_level=0.5):
        self.prob = prob
        self.abstraction_level = abstraction_level

    def __call__(self, img):
        if random.random() > self.prob:
            return img

        # Simple abstraction via bilateral-like filtering
        img_array = np.array(img).astype(np.float32)

        # Use PIL's built-in filters
        level = random.uniform(0.3, self.abstraction_level)

        # Median filter for abstraction
        for _ in range(int(level * 3) + 1):
            img = img.filter(ImageFilter.MedianFilter(size=3))

        return img


def get_train_transforms(image_size=512, crop_size=256, size=None, use_aging=True, is_content=False):
    """
    Get training transforms

    Args:
        image_size: resize size (alternative name)
        crop_size: random crop size
        size: resize size (alias for image_size)
        use_aging: whether to apply aging augmentation
        is_content: whether this is for content images
    """
    # Support both 'size' and 'image_size' parameters
    if size is not None:
        image_size = size

    transforms_list = [
        T.Resize(image_size),
        T.RandomCrop(crop_size),
        T.RandomHorizontalFlip(),
    ]

    # Add aging augmentation for style images (not content)
    if use_aging and not is_content:
        transforms_list.append(DunhuangAgingAugment(prob=0.2))

    transforms_list.append(T.ToTensor())

    return T.Compose(transforms_list)


def get_test_transforms(image_size=256):
    """Get test transforms"""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
    ])


def get_style_transforms(image_size=512, crop_size=256, size=None, use_aging=True):
    """
    Get style image transforms

    Args:
        image_size: resize size (alternative name)
        crop_size: random crop size
        size: resize size (alias for image_size)
        use_aging: whether to apply aging augmentation
    """
    # Support both 'size' and 'image_size' parameters
    if size is not None:
        image_size = size

    transforms_list = [
        T.Resize(image_size),
        T.RandomCrop(crop_size),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    ]

    if use_aging:
        transforms_list.append(DunhuangAgingAugment(prob=0.3))

    transforms_list.append(T.ToTensor())

    return T.Compose(transforms_list)