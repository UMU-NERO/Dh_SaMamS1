# utils/fdss_visualization.py
"""
FDSS Visualization Tools - 用于论文图表生成

功能：
1. 频率响应可视化
2. 低频/高频分支输出对比
3. 风格迁移过程可视化
4. 消融实验图表
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互模式
from matplotlib.gridspec import GridSpec
import os


class FDSSVisualizer:
    """
    FDSS 可视化工具类
    """
    
    def __init__(self, save_dir='./visualizations'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # 设置论文风格
        plt.rcParams.update({
            'font.size': 12,
            'axes.labelsize': 12,
            'axes.titlesize': 14,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.titlesize': 16
        })
    
    def plot_frequency_response(self, A_low_log, A_high_log, filename='freq_response.pdf'):
        """
        绘制低频和高频分支的频率响应
        
        用于论文 Figure: Frequency Response Analysis
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 计算特征值
        if isinstance(A_low_log, torch.Tensor):
            A_low_log = A_low_log.detach().cpu().numpy()
            A_high_log = A_high_log.detach().cpu().numpy()
        
        A_low = -np.exp(A_low_log)
        A_high = -np.exp(A_high_log)
        
        # 特征值分布
        eigenvalues_low = np.exp(A_low.mean(axis=0))  # 简化：取平均
        eigenvalues_high = np.exp(A_high.mean(axis=0))
        
        # 频率响应计算
        omega = np.linspace(0, np.pi, 256)
        
        def freq_response(eigenvalues, omega):
            response = np.zeros_like(omega)
            for lam in eigenvalues:
                # |H(e^{jω})| ∝ 1/|1 - λ·e^{-jω}|
                H = 1.0 / np.abs(1 - lam * np.exp(-1j * omega))
                response += H
            return response / len(eigenvalues)
        
        H_low = freq_response(eigenvalues_low, omega)
        H_high = freq_response(eigenvalues_high, omega)
        
        freq_normalized = omega / np.pi * 0.5  # 归一化到 [0, 0.5]
        
        # 图1: 线性坐标
        axes[0].plot(freq_normalized, H_low, 'b-', linewidth=2, label='Low-Freq Branch (Content)')
        axes[0].plot(freq_normalized, H_high, 'r-', linewidth=2, label='High-Freq Branch (Style)')
        axes[0].set_xlabel('Normalized Frequency (×π rad/sample)')
        axes[0].set_ylabel('Magnitude Response')
        axes[0].set_title('(a) Frequency Response - Linear Scale')
        axes[0].legend(loc='upper right')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xlim([0, 0.5])
        
        # 图2: 对数坐标
        axes[1].semilogy(freq_normalized, H_low, 'b-', linewidth=2, label='Low-Freq Branch')
        axes[1].semilogy(freq_normalized, H_high, 'r-', linewidth=2, label='High-Freq Branch')
        axes[1].set_xlabel('Normalized Frequency (×π rad/sample)')
        axes[1].set_ylabel('Magnitude Response (dB)')
        axes[1].set_title('(b) Frequency Response - Log Scale')
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim([0, 0.5])
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Frequency response plot saved to {save_path}")
        return save_path
    
    def plot_branch_outputs(self, low_freq_output, high_freq_output, fused_output,
                            content_img=None, style_img=None, filename='branch_outputs.pdf'):
        """
        可视化低频、高频分支输出和融合结果
        
        用于论文 Figure: Branch Output Visualization
        """
        fig = plt.figure(figsize=(16, 8))
        gs = GridSpec(2, 4, figure=fig, hspace=0.3, wspace=0.2)
        
        def tensor_to_image(t, is_feature=True):
            """将 tensor 转换为可显示的图像"""
            if isinstance(t, torch.Tensor):
                t = t.detach().cpu()
            if t.dim() == 4:
                t = t[0]  # 取第一个样本
            if is_feature and t.shape[0] > 3:
                # 特征图：取前3个通道或使用均值
                t = t[:3] if t.shape[0] >= 3 else t.mean(0, keepdim=True).repeat(3, 1, 1)
            t = t.permute(1, 2, 0).numpy()
            t = (t - t.min()) / (t.max() - t.min() + 1e-8)
            return t
        
        # 第一行：输入图像
        if content_img is not None:
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.imshow(tensor_to_image(content_img, is_feature=False))
            ax1.set_title('Content Image')
            ax1.axis('off')
            
        if style_img is not None:
            ax2 = fig.add_subplot(gs[0, 1])
            ax2.imshow(tensor_to_image(style_img, is_feature=False))
            ax2.set_title('Style Image')
            ax2.axis('off')
        
        # 第二行：分支输出
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.imshow(tensor_to_image(low_freq_output))
        ax3.set_title('Low-Freq Branch\n(Content Structure)')
        ax3.axis('off')
        
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.imshow(tensor_to_image(high_freq_output))
        ax4.set_title('High-Freq Branch\n(Style Texture)')
        ax4.axis('off')
        
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.imshow(tensor_to_image(fused_output))
        ax5.set_title('Fused Output')
        ax5.axis('off')
        
        # 差异图
        if isinstance(low_freq_output, torch.Tensor):
            diff = (high_freq_output - low_freq_output).abs()
            ax6 = fig.add_subplot(gs[1, 3])
            ax6.imshow(tensor_to_image(diff), cmap='hot')
            ax6.set_title('|High - Low|\n(Texture Difference)')
            ax6.axis('off')
        
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Branch outputs plot saved to {save_path}")
        return save_path
    
    def plot_fusion_weights(self, fusion_weights, style_codes=None, filename='fusion_weights.pdf'):
        """
        可视化融合权重分布
        
        用于论文 Figure: Style-Adaptive Fusion Weights
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        if isinstance(fusion_weights, torch.Tensor):
            fusion_weights = fusion_weights.detach().cpu().numpy()
        
        # 确保是 2D
        if fusion_weights.ndim == 3:
            fusion_weights = fusion_weights.squeeze(1)  # (B, D)
        
        # 图1: 融合权重直方图
        axes[0].hist(fusion_weights.flatten(), bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[0].axvline(x=0.5, color='r', linestyle='--', label='Equal fusion (0.5)')
        axes[0].set_xlabel('Fusion Weight')
        axes[0].set_ylabel('Count')
        axes[0].set_title('(a) Distribution of Fusion Weights')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 图2: 每个通道的融合权重
        channel_mean = fusion_weights.mean(axis=0)
        channel_std = fusion_weights.std(axis=0)
        
        x = np.arange(len(channel_mean))
        axes[1].bar(x, channel_mean, yerr=channel_std, alpha=0.7, capsize=2)
        axes[1].axhline(y=0.5, color='r', linestyle='--', label='Equal fusion')
        axes[1].set_xlabel('Channel Index')
        axes[1].set_ylabel('Mean Fusion Weight')
        axes[1].set_title('(b) Per-Channel Fusion Weights')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Fusion weights plot saved to {save_path}")
        return save_path
    
    def plot_eigenvalue_analysis(self, model, filename='eigenvalue_analysis.pdf'):
        """
        分析并可视化 SSM A 矩阵的特征值分布
        
        用于论文 Figure: Eigenvalue Distribution Analysis
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # 收集所有 FDSS 模块的 A 参数
        A_low_values = []
        A_high_values = []
        
        for name, module in model.named_modules():
            if hasattr(module, 'A_low_log'):
                A_low = torch.exp(-torch.exp(module.A_low_log.detach().cpu()))
                A_high = torch.exp(-torch.exp(module.A_high_log.detach().cpu()))
                A_low_values.append(A_low.flatten().numpy())
                A_high_values.append(A_high.flatten().numpy())
        
        if not A_low_values:
            print("No FDSS modules found in model")
            return None
        
        A_low_all = np.concatenate(A_low_values)
        A_high_all = np.concatenate(A_high_values)
        
        # 图1: 特征值直方图
        axes[0].hist(A_low_all, bins=50, alpha=0.7, label='Low-Freq Branch', color='blue')
        axes[0].hist(A_high_all, bins=50, alpha=0.7, label='High-Freq Branch', color='red')
        axes[0].set_xlabel('Eigenvalue |λ|')
        axes[0].set_ylabel('Count')
        axes[0].set_title('(a) Eigenvalue Distribution')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 图2: 复平面上的特征值（单位圆）
        theta = np.linspace(0, 2*np.pi, 100)
        axes[1].plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.5, label='Unit Circle')
        
        # 绘制特征值（假设都是实数，在实轴上）
        axes[1].scatter(A_low_all[:500], np.zeros_like(A_low_all[:500]), 
                       alpha=0.5, s=10, c='blue', label='Low-Freq')
        axes[1].scatter(A_high_all[:500], np.zeros_like(A_high_all[:500]), 
                       alpha=0.5, s=10, c='red', label='High-Freq')
        axes[1].set_xlabel('Real Part')
        axes[1].set_ylabel('Imaginary Part')
        axes[1].set_title('(b) Eigenvalues in Complex Plane')
        axes[1].legend()
        axes[1].set_xlim([-0.2, 1.2])
        axes[1].set_ylim([-0.5, 0.5])
        axes[1].set_aspect('equal')
        axes[1].grid(True, alpha=0.3)
        
        # 图3: 衰减率分析
        # 衰减率 = 1 - |λ|，越大衰减越快（高频）
        decay_low = 1 - A_low_all
        decay_high = 1 - A_high_all
        
        axes[2].boxplot([decay_low, decay_high], labels=['Low-Freq', 'High-Freq'])
        axes[2].set_ylabel('Decay Rate (1 - |λ|)')
        axes[2].set_title('(c) Decay Rate Comparison')
        axes[2].grid(True, alpha=0.3)
        
        # 添加统计信息
        axes[2].text(0.05, 0.95, f'Low: μ={decay_low.mean():.3f}, σ={decay_low.std():.3f}',
                    transform=axes[2].transAxes, fontsize=9, verticalalignment='top')
        axes[2].text(0.05, 0.88, f'High: μ={decay_high.mean():.3f}, σ={decay_high.std():.3f}',
                    transform=axes[2].transAxes, fontsize=9, verticalalignment='top')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Eigenvalue analysis plot saved to {save_path}")
        return save_path
    
    def plot_style_transfer_comparison(self, content, style, outputs_dict, filename='comparison.pdf'):
        """
        绘制风格迁移对比图
        
        Args:
            content: 内容图像
            style: 风格图像
            outputs_dict: {'method_name': output_image, ...}
        """
        n_methods = len(outputs_dict)
        fig, axes = plt.subplots(1, n_methods + 2, figsize=(4 * (n_methods + 2), 4))
        
        def show_image(ax, img, title):
            if isinstance(img, torch.Tensor):
                img = img.detach().cpu()
                if img.dim() == 4:
                    img = img[0]
                img = img.permute(1, 2, 0).numpy()
                img = np.clip(img, 0, 1)
            ax.imshow(img)
            ax.set_title(title)
            ax.axis('off')
        
        show_image(axes[0], content, 'Content')
        show_image(axes[1], style, 'Style')
        
        for i, (name, output) in enumerate(outputs_dict.items()):
            show_image(axes[i + 2], output, name)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Comparison plot saved to {save_path}")
        return save_path
    
    def create_architecture_diagram(self, filename='architecture.pdf'):
        """
        创建 FDSS 架构示意图
        
        用于论文 Figure: FDSS Architecture
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 8)
        ax.axis('off')
        
        # 定义颜色
        colors = {
            'content': '#3498db',
            'style': '#e74c3c',
            'low_freq': '#2ecc71',
            'high_freq': '#f39c12',
            'fusion': '#9b59b6',
            'output': '#1abc9c'
        }
        
        # 绘制模块
        def draw_box(x, y, w, h, color, text, fontsize=10):
            rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='black', linewidth=2, alpha=0.8)
            ax.add_patch(rect)
            ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize, fontweight='bold')
        
        def draw_arrow(x1, y1, x2, y2, color='black'):
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(arrowstyle='->', color=color, lw=2))
        
        # 输入
        draw_box(0.5, 5.5, 2, 1.5, colors['content'], 'Content\nImage')
        draw_box(0.5, 1, 2, 1.5, colors['style'], 'Style\nImage')
        
        # 编码器
        draw_box(3.5, 5.5, 2, 1.5, colors['content'], 'Content\nEncoder\n(FDSS)')
        draw_box(3.5, 1, 2, 1.5, colors['style'], 'Style\nEncoder\n(FDSS)')
        
        # 风格编码
        draw_box(3.5, 3.25, 2, 1.5, colors['style'], 'Style\nEmbedder')
        
        # FDSS 解码器（展开）
        draw_box(7, 6, 2.5, 1, colors['low_freq'], 'Low-Freq Branch\n(Structure)')
        draw_box(7, 4.5, 2.5, 1, colors['high_freq'], 'High-Freq Branch\n(Texture)')
        draw_box(7, 3, 2.5, 1, colors['fusion'], 'Adaptive\nFusion')
        
        # 输出
        draw_box(11, 4, 2, 1.5, colors['output'], 'Stylized\nOutput')
        
        # 箭头
        draw_arrow(2.5, 6.25, 3.5, 6.25)  # Content -> Encoder
        draw_arrow(2.5, 1.75, 3.5, 1.75)  # Style -> Encoder
        draw_arrow(4.5, 2.5, 4.5, 3.25)   # Style Encoder -> Embedder
        draw_arrow(5.5, 6.25, 7, 6.5)     # Content Encoder -> Low-Freq
        draw_arrow(5.5, 4, 7, 5)          # Style Embedder -> High-Freq
        draw_arrow(5.5, 4, 7, 3.5)        # Style Embedder -> Fusion
        draw_arrow(9.5, 6.5, 10, 5.5)     # Low-Freq -> Output
        draw_arrow(9.5, 5, 10, 5)         # High-Freq -> Output
        draw_arrow(9.5, 3.5, 10, 4.5)     # Fusion -> Output
        
        # 添加数学公式
        ax.text(7.5, 7.3, r'$h_{low} = \bar{A}_{low} h + \bar{B} x$', fontsize=11)
        ax.text(7.5, 2, r'$h_{high} = \bar{A}_{high}(s) h + \bar{B} x$', fontsize=11)
        ax.text(7.5, 1.3, r'$y = (1-\alpha)y_{low} + \alpha y_{high}$', fontsize=11)
        
        # 标题
        ax.text(7, 8.5, 'FDSS: Frequency-Decoupled State Space Architecture', 
               fontsize=14, ha='center', fontweight='bold')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Architecture diagram saved to {save_path}")
        return save_path


# ═══════════════════════════════════════════════════════════════════════════
# 测试
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Testing FDSS Visualization Tools")
    print("=" * 60)
    
    visualizer = FDSSVisualizer(save_dir='./test_visualizations')
    
    # 测试频率响应图
    print("\n1. Testing frequency response plot...")
    A_low = torch.randn(64, 16) * 0.01 - 0.01  # 小值，接近 1
    A_high = torch.randn(64, 16) * 0.5 - 0.5   # 较大值，远离 1
    visualizer.plot_frequency_response(A_low, A_high)
    
    # 测试融合权重图
    print("\n2. Testing fusion weights plot...")
    fusion_weights = torch.rand(8, 64) * 0.6 + 0.2  # 模拟融合权重
    visualizer.plot_fusion_weights(fusion_weights)
    
    # 测试架构图
    print("\n3. Testing architecture diagram...")
    visualizer.create_architecture_diagram()
    
    print("\n" + "=" * 60)
    print("Visualization tests completed!")
    print(f"Check outputs in: {visualizer.save_dir}")
