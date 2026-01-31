# data/dataset.py
"""
Dataset implementations for Dh-SaMam
"""

import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
import torchvision.transforms as T


class FlatFolderDataset(Dataset):
    """
    Dataset for flat folder of images with retry mechanism
    """

    MAX_RETRY = 10

    def __init__(self, root, transform=None, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
        self.root = root
        self.transform = transform
        self.extensions = extensions

        self.images = []
        for f in os.listdir(root):
            if f.lower().endswith(extensions):
                self.images.append(os.path.join(root, f))

        self.images.sort()
        print(f"Found {len(self.images)} images in {root}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        for retry in range(self.MAX_RETRY):
            try:
                path = self.images[idx]
                img = Image.open(path).convert('RGB')

                if self.transform:
                    img = self.transform(img)

                return img
            except Exception as e:
                print(f"Error loading {path}: {e}, retry {retry + 1}/{self.MAX_RETRY}")
                idx = random.randint(0, len(self.images) - 1)

        # Return a blank image if all retries fail
        return torch.zeros(3, 256, 256)


class InfiniteSampler(Sampler):
    """
    Infinite sampler for iteration-based training
    """

    def __init__(self, dataset, shuffle=True):
        self.dataset = dataset
        self.shuffle = shuffle

    def __iter__(self):
        order = list(range(len(self.dataset)))
        while True:
            if self.shuffle:
                random.shuffle(order)
            for idx in order:
                yield idx

    def __len__(self):
        # [修复 4] 对于无限采样器，返回一个非常大的数
        # 这样 DataLoader 不会提前停止
        return 2 ** 31 - 1  # 或 float('inf')，但某些版本可能不支持


# Alias for compatibility
InfiniteSamplerWrapper = InfiniteSampler


class PairedContentStyleDataset(Dataset):
    """
    Dataset with paired content and style images
    """

    def __init__(self, content_root, style_root, transform=None):
        self.content_dataset = FlatFolderDataset(content_root, transform)
        self.style_dataset = FlatFolderDataset(style_root, transform)

    def __len__(self):
        return len(self.content_dataset)

    def __getitem__(self, idx):
        content = self.content_dataset[idx]
        style_idx = random.randint(0, len(self.style_dataset) - 1)
        style = self.style_dataset[style_idx]
        return content, style


def get_loader(content_path, style_path, batch_size=8, num_workers=4,
               image_size=256, crop_size=256):
    """
    Create data loader for training
    """
    from .transforms import get_train_transforms

    transform = get_train_transforms(image_size, crop_size)
    dataset = PairedContentStyleDataset(content_path, style_path, transform)

    sampler = InfiniteSampler(dataset)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    return loader