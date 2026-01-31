# utils/visualization.py
"""
Visualization utilities
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


def save_training_comparison(content, style, output, save_path, nrow=4):
    """
    Save comparison of content, style, and output images
    
    Args:
        content: (B, 3, H, W) content images
        style: (B, 3, H, W) style images
        output: (B, 3, H, W) output images
        save_path: output path
        nrow: number of images per row
    """
    from torchvision.utils import make_grid, save_image
    
    B = min(content.shape[0], nrow)
    
    content = content[:B].cpu()
    style = style[:B].cpu()
    output = output[:B].cpu()
    
    # Make grids
    content_grid = make_grid(content, nrow=B, normalize=True, padding=2)
    style_grid = make_grid(style, nrow=B, normalize=True, padding=2)
    output_grid = make_grid(output, nrow=B, normalize=True, padding=2)
    
    # Concatenate vertically
    combined = torch.cat([content_grid, style_grid, output_grid], dim=1)
    
    save_image(combined, save_path)


def save_structure_visualization(content, output, save_path):
    """
    Visualize structure preservation
    """
    from torchvision.utils import save_image
    import torch.nn.functional as F
    
    # Edge detection (simple Sobel)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
    
    sobel_x = sobel_x.view(1, 1, 3, 3).repeat(3, 1, 1, 1).to(content.device)
    sobel_y = sobel_y.view(1, 1, 3, 3).repeat(3, 1, 1, 1).to(content.device)
    
    content_edge_x = F.conv2d(content, sobel_x, padding=1, groups=3)
    content_edge_y = F.conv2d(content, sobel_y, padding=1, groups=3)
    content_edge = torch.sqrt(content_edge_x ** 2 + content_edge_y ** 2 + 1e-6)
    
    output_edge_x = F.conv2d(output, sobel_x, padding=1, groups=3)
    output_edge_y = F.conv2d(output, sobel_y, padding=1, groups=3)
    output_edge = torch.sqrt(output_edge_x ** 2 + output_edge_y ** 2 + 1e-6)
    
    # Normalize
    content_edge = content_edge / content_edge.max()
    output_edge = output_edge / output_edge.max()
    
    combined = torch.cat([content_edge, output_edge], dim=3)
    save_image(combined[0], save_path)


def save_style_modulation_debug(style_code, hsv_params, save_path):
    """
    Visualize style modulation parameters
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Target hues
    if 'target_hues' in hsv_params:
        ax = axes[0, 0]
        hues = hsv_params['target_hues'][0]
        colors = plt.cm.hsv(hues)
        ax.bar(range(len(hues)), hues, color=colors)
        ax.set_title('Target Hues')
        ax.set_xlabel('Hue Index')
        ax.set_ylabel('Hue Value')
    
    # Hue attraction
    if 'hue_attraction' in hsv_params:
        ax = axes[0, 1]
        attraction = hsv_params['hue_attraction'][0]
        ax.bar(range(len(attraction)), attraction)
        ax.set_title('Hue Attraction Weights')
        ax.set_xlabel('Hue Index')
        ax.set_ylabel('Weight')
    
    # Style code visualization
    ax = axes[1, 0]
    if isinstance(style_code, torch.Tensor):
        code = style_code[0].cpu().numpy()
    else:
        code = style_code[0]
    ax.bar(range(len(code)), code)
    ax.set_title('Style Code')
    ax.set_xlabel('Dimension')
    ax.set_ylabel('Value')
    
    # Global gate
    ax = axes[1, 1]
    if 'global_gate' in hsv_params:
        ax.bar(['Gate'], [hsv_params['global_gate']])
        ax.set_ylim(0, 1)
        ax.set_title('Global Gate Value')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def plot_training_curves(history, save_path):
    """
    Plot training loss curves
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Total loss
    if 'total' in history:
        axes[0, 0].plot(history['total'])
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Loss')
    
    # Content loss
    if 'content' in history:
        axes[0, 1].plot(history['content'])
        axes[0, 1].set_title('Content Loss')
        axes[0, 1].set_xlabel('Iteration')
    
    # Style loss
    if 'style' in history:
        axes[1, 0].plot(history['style'])
        axes[1, 0].set_title('Style Loss')
        axes[1, 0].set_xlabel('Iteration')
    
    # Color loss
    if 'color' in history:
        axes[1, 1].plot(history['color'])
        axes[1, 1].set_title('Color Loss')
        axes[1, 1].set_xlabel('Iteration')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()
