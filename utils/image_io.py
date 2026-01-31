# utils/image_io.py
"""
Image I/O utilities
"""

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T


def load_image(path, size=None):
    """
    Load image from path

    Args:
        path: image file path
        size: resize to (H, W) or int for square

    Returns:
        tensor: (1, 3, H, W)
    """
    img = Image.open(path).convert('RGB')

    if size is not None:
        if isinstance(size, int):
            size = (size, size)
        img = img.resize((size[1], size[0]), Image.LANCZOS)

    tensor = T.ToTensor()(img).unsqueeze(0)
    return tensor


def save_image(tensor, path):
    """
    Save tensor as image

    Args:
        tensor: (B, 3, H, W) or (3, H, W)
        path: output path
    """
    if tensor.dim() == 4:
        tensor = tensor[0]

    tensor = tensor.clamp(0, 1)
    img = T.ToPILImage()(tensor.cpu())
    img.save(path)


def tensor_to_numpy(tensor):
    """
    Convert tensor to numpy array for visualization

    Args:
        tensor: (B, 3, H, W) or (3, H, W)

    Returns:
        numpy array: (H, W, 3) uint8
    """
    if tensor.dim() == 4:
        tensor = tensor[0]

    tensor = tensor.clamp(0, 1)
    array = tensor.permute(1, 2, 0).cpu().numpy()
    array = (array * 255).astype(np.uint8)

    return array


def numpy_to_tensor(array):
    """
    Convert numpy array to tensor

    Args:
        array: (H, W, 3) uint8 or float

    Returns:
        tensor: (1, 3, H, W)
    """
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.0

    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor


def get_transforms(size=256, train=True):
    """
    Get image transforms for training or testing

    Args:
        size: image size (int or tuple)
        train: if True, include augmentations

    Returns:
        torchvision transforms
    """
    if isinstance(size, int):
        size = (size, size)

    if train:
        # 训练时增强
        transform = T.Compose([
            T.Resize(size),
            T.RandomCrop(size),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
        ])
    else:
        # 测试时不增强
        transform = T.Compose([
            T.Resize(size),
            T.CenterCrop(size),
            T.ToTensor(),
        ])

    return transform


def get_test_transforms(size=256):
    """
    Get transforms for testing/inference

    Args:
        size: image size

    Returns:
        torchvision transforms
    """
    return get_transforms(size=size, train=False)


def get_train_transforms(size=256):
    """
    Get transforms for training

    Args:
        size: image size

    Returns:
        torchvision transforms
    """
    return get_transforms(size=size, train=True)