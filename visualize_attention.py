import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from PIL import Image
import os
from typing import Dict, List, Tuple


def visualize_and_save_attention(
    attention_storage: Dict,
    layer_counts: Dict,
    attention_masks: Dict,
    instance_hw_list: List[Tuple[int, int]] = None,
    output_dir: str = "attention_vis",
    target_steps: List[int] = [10, 15, 20],
    tokenizer = None,
    text_input_ids: Dict = None,
):
    """
    包装函数：对每个分支的累加注意力按层数取平均，过滤 padding token 后，
    将分支 image token (query) 对 text token (key) 的注意力可视化为热力图。

    text token 的注意力被整合到一张图中（每个有效 text token 一个子图）。

    Args:
        attention_storage: {step_X: {branch_Y: tensor[N_img, N_text]}} 各层累加值
        layer_counts: {step_X: {branch_Y: int}} 各层计数，用于求平均
        attention_masks: {branch_Y: mask_tensor} 标记有效 token (1=有效, 0=padding)
        instance_hw_list: [(h1, w1), ...] 每个分支的图像 token 网格尺寸；
                          若为 None 则尝试用 sqrt 推断为正方形
        output_dir: 保存目录
        target_steps: 要可视化的时间步
        tokenizer: T5 tokenizer，用于解码 token ID 为文本
        text_input_ids: {branch_Y: input_ids_tensor} 每个分支的 token IDs
    """
    import math

    os.makedirs(output_dir, exist_ok=True)

    for step in target_steps:
        step_key = f"step_{step}"
        if step_key not in attention_storage:
            continue

        step_data = attention_storage[step_key]
        step_counts = layer_counts.get(step_key, {})

        for branch_idx, branch_key in enumerate(sorted(step_data.keys())):
            attn_data = step_data[branch_key]
            if attn_data is None or attn_data.numel() == 0:
                continue

            # 按层数取平均
            count = step_counts.get(branch_key, 1)
            attn_mean = (attn_data / max(count, 1)).cpu().float().numpy()  # [N_img, N_text]

            # 过滤 padding token (key 端)
            if branch_key in attention_masks:
                mask = attention_masks[branch_key].cpu().numpy()
                valid_indices = np.where(mask > 0)[0]
            else:
                valid_indices = np.arange(attn_mean.shape[1])

            if len(valid_indices) == 0:
                continue

            attn_valid = attn_mean[:, valid_indices]  # [N_img, N_valid]
            n_img = attn_valid.shape[0]
            n_valid_tokens = attn_valid.shape[1]

            # 推断分支 image token 网格尺寸
            if instance_hw_list is not None and branch_idx < len(instance_hw_list):
                h, w = instance_hw_list[branch_idx]
            else:
                side = int(round(math.sqrt(n_img)))
                h, w = side, side
                # 若不是完全平方数，退化为 1 x n_img
                if h * w != n_img:
                    h, w = 1, n_img

            cols = min(8, n_valid_tokens)
            rows = (n_valid_tokens + cols - 1) // cols

            fig = plt.figure(figsize=(cols * 2.5, rows * 2.5))
            fig.suptitle(
                f"Step {step} - Branch {branch_idx + 1} Attention\n"
                f"Image tokens: {h}x{w}, Valid text tokens: {n_valid_tokens}",
                fontsize=14, fontweight="bold",
            )
            gs = GridSpec(rows, cols, figure=fig, hspace=0.4, wspace=0.3)

            for token_idx in range(n_valid_tokens):
                r = token_idx // cols
                c = token_idx % cols
                ax = fig.add_subplot(gs[r, c])
                attn_values = attn_valid[:, token_idx]
                attn_2d = attn_values.reshape(h, w)
                im = ax.imshow(attn_2d, cmap="viridis", interpolation="nearest",
                               vmin=0, vmax=max(attn_2d.max(), 1e-8))
                
                # 解码真实的 token 文本
                global_idx = valid_indices[token_idx]
                if tokenizer is not None and text_input_ids is not None and branch_key in text_input_ids:
                    token_ids = text_input_ids[branch_key]
                    if global_idx < len(token_ids):
                        token_text = tokenizer.decode([token_ids[global_idx]], skip_special_tokens=False)
                        # 清理特殊字符，使标题更易读
                        token_text = token_text.strip().replace('\n', ' ')
                        if len(token_text) > 15:
                            token_text = token_text[:15] + '...'
                        title = f"{token_text}"
                    else:
                        title = f"Token {global_idx}"
                else:
                    title = f"Token {global_idx}"
                
                ax.set_title(title, fontsize=9)
                ax.axis("off")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            save_file = os.path.join(output_dir, f"step{step}_branch{branch_idx + 1}.png")
            plt.savefig(save_file, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved attention visualization: {save_file}")


def visualize_branch_attention(
    attention_storage: Dict,
    attention_masks: Dict,
    instance_hw_list: List[Tuple[int, int]],
    save_path: str = "attention_vis",
    target_steps: List[int] = [10, 15, 20]
):
    """
    可视化分支注意力图
    
    Args:
        attention_storage: {step_X: {branch_Y: tensor[N_img, N_text]}}
        attention_masks: {branch_Y: mask_tensor} 标记有效token
        instance_hw_list: [(h1, w1), (h2, w2), ...] 每个分支的图像尺寸
        save_path: 保存路径
        target_steps: 要可视化的时间步
    """
    os.makedirs(save_path, exist_ok=True)
    
    for step in target_steps:
        step_key = f"step_{step}"
        if step_key not in attention_storage:
            print(f"Warning: {step_key} not found in attention_storage")
            continue
        
        step_data = attention_storage[step_key]
        
        for branch_idx, branch_key in enumerate(sorted(step_data.keys())):
            # 获取该分支的注意力数据 [N_img, N_text]
            attn_data = step_data[branch_key]  # already averaged over layers and heads
            
            if attn_data is None or attn_data.numel() == 0:
                continue
            
            # 转换为 numpy
            attn_np = attn_data.cpu().float().numpy()  # [N_img, N_text]
            
            # 获取有效 token mask
            if branch_key in attention_masks:
                mask = attention_masks[branch_key].cpu().numpy()  # [N_text]
                valid_indices = np.where(mask > 0)[0]
            else:
                # 如果没有 mask，假设所有 token 都有效
                valid_indices = np.arange(attn_np.shape[1])
            
            if len(valid_indices) == 0:
                continue
            
            # 只保留有效 token
            attn_np = attn_np[:, valid_indices]  # [N_img, N_valid]
            
            # 获取该分支的图像尺寸
            h, w = instance_hw_list[branch_idx]
            n_valid_tokens = attn_np.shape[1]
            
            # 创建大图布局
            # 每个 text token 一个热力图，排列成网格
            cols = min(8, n_valid_tokens)  # 每行最多8个
            rows = (n_valid_tokens + cols - 1) // cols
            
            fig = plt.figure(figsize=(cols * 2.5, rows * 2.5))
            fig.suptitle(f'Step {step} - Branch {branch_idx + 1} Attention\n'
                        f'Image tokens: {h}×{w}, Valid text tokens: {n_valid_tokens}',
                        fontsize=14, fontweight='bold')
            
            gs = GridSpec(rows, cols, figure=fig, hspace=0.4, wspace=0.3)
            
            for token_idx in range(n_valid_tokens):
                row = token_idx // cols
                col = token_idx % cols
                
                ax = fig.add_subplot(gs[row, col])
                
                # 获取该 text token 对所有 image token 的注意力
                attn_values = attn_np[:, token_idx]  # [N_img]
                
                # Reshape 成 2D 图像
                attn_2d = attn_values.reshape(h, w)
                
                # 绘制热力图
                im = ax.imshow(attn_2d, cmap='cividis', interpolation='nearest', 
                              vmin=0, vmax=attn_2d.max())
                ax.set_title(f'Text Token {valid_indices[token_idx]}', fontsize=9)
                ax.axis('off')
                
                # 添加 colorbar
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            # 保存图像
            save_file = os.path.join(save_path, f'step{step}_branch{branch_idx+1}.png')
            plt.savefig(save_file, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved attention visualization: {save_file}")


def visualize_branch_attention_compact(
    attention_storage: Dict,
    attention_masks: Dict,
    instance_hw_list: List[Tuple[int, int]],
    save_path: str = "attention_vis",
    target_steps: List[int] = [10, 15, 20]
):
    """
    紧凑版本：将所有 text token 的注意力合并显示
    
    每个分支生成一张图，显示所有有效 text token 的注意力热力图（横向排列）
    """
    os.makedirs(save_path, exist_ok=True)
    
    for step in target_steps:
        step_key = f"step_{step}"
        if step_key not in attention_storage:
            print(f"Warning: {step_key} not found in attention_storage")
            continue
        
        step_data = attention_storage[step_key]
        
        for branch_idx, branch_key in enumerate(sorted(step_data.keys())):
            # 获取该分支的注意力数据 [N_img, N_text]
            attn_data = step_data[branch_key]
            
            if attn_data is None or attn_data.numel() == 0:
                continue
            
            # 转换为 numpy
            attn_np = attn_data.cpu().float().numpy()  # [N_img, N_text]
            
            # 获取有效 token mask
            if branch_key in attention_masks:
                mask = attention_masks[branch_key].cpu().numpy()
                valid_indices = np.where(mask > 0)[0]
            else:
                valid_indices = np.arange(attn_np.shape[1])
            
            if len(valid_indices) == 0:
                continue
            
            # 只保留有效 token
            attn_np = attn_np[:, valid_indices]  # [N_img, N_valid]
            
            # 获取该分支的图像尺寸
            h, w = instance_hw_list[branch_idx]
            n_valid_tokens = attn_np.shape[1]
            
            # 创建大图：每个 text token 一列
            fig, axes = plt.subplots(1, n_valid_tokens, 
                                     figsize=(n_valid_tokens * 1.5, 2.5))
            
            if n_valid_tokens == 1:
                axes = [axes]
            
            fig.suptitle(f'Step {step} - Branch {branch_idx + 1}\n'
                        f'Image: {h}×{w}, Text tokens: {n_valid_tokens}',
                        fontsize=12, fontweight='bold')
            
            vmax = attn_np.max()
            
            for token_idx in range(n_valid_tokens):
                ax = axes[token_idx]
                
                # 获取该 text token 对所有 image token 的注意力
                attn_values = attn_np[:, token_idx]  # [N_img]
                attn_2d = attn_values.reshape(h, w)
                
                # 绘制热力图
                im = ax.imshow(attn_2d, cmap='hot', interpolation='nearest',
                              vmin=0, vmax=vmax)
                ax.set_title(f'T{valid_indices[token_idx]}', fontsize=8)
                ax.axis('off')
            
            # 添加一个共享的 colorbar
            fig.colorbar(im, ax=axes, orientation='horizontal', 
                        pad=0.05, fraction=0.05, label='Attention Weight')
            
            # 保存图像
            save_file = os.path.join(save_path, f'step{step}_branch{branch_idx+1}_compact.png')
            plt.savefig(save_file, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved compact attention visualization: {save_file}")
