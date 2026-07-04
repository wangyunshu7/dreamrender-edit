import inspect
import math
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from diffusers.models.attention_processor import Attention

class FluxNewAttnProcessor:
    """Attention processor used typically in processing the SD3-like self-attention projections."""

    counter = 0
    soft_mask = None
    hard_mask = None
    guidance_mask = None
    guidance_mask2 = None

    # === 注意力捕获相关类变量 ===
    attention_storage = {}  # { "step_10": { "branch_1": tensor[N_img, N_text] } }
    layer_counts = {}  # { "step_10": { "branch_1": int } }
    capture_attention = False
    capture_steps = [10, 15, 20]
    text_valid_masks = {}  # { "branch_1": mask_tensor }
    branch_hw = {}  # { "branch_1": (h, w) } 每个分支的 image token 网格尺寸

    @classmethod
    def reset_attention_storage(cls):
        cls.attention_storage = {}
        cls.layer_counts = {}
        cls.text_valid_masks = {}
        cls.branch_hw = {}

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "SDNewAttnProcessor requires PyTorch 2.0 and torch NPU, to use it, please upgrade PyTorch to 2.0 and install torch NPU"
            )

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        attention_mask: torch.FloatTensor | None = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        instance_text_index_lst=None,   # 各个text token的indices（指明了背景的text和各分支的text）
        seq_len=None,      # 所有text token的长度（包含背景的text和各分支的text）
        instance_box_list=None,     # 列表: [box_1, box_2, ...] 每个box是 [x1, y1, x2, y2] 格式的张量 (Note: box坐标是相对于实例的)
        bridge_image_token_index_list=None, # 列表: [global_token_indices, instance1_token_indices, instance2_token_indices, ...] 每个列表长度为4096 + 各分支token数, 全部的image token (Note: 背景patch的index是从0开始计数的)
        image_token_H_list=None,        # 原始image高
        image_token_W_list=None,        # 原始image宽
        now_steps=None,     #时间步
        position_mask_list=None,        # 列表: [mask_1, mask_2, ...] 每个 mask 是长度为 N_I 的布尔 Tensor (True 表示属于前景区域)
        vital_blocks_list=None,          # 启用 Hard Binding 的特殊层列表 (如 [0, 15, 18, 42...])
        num_inference_steps=20,
        blend_done=False,                # True: 混合步之后，走标准全注意力(无mask、无分支)
        hard_text_blocks_list=None,     # 启用 Hard Binding 的特殊层列表 ([0, 15, 18, 42...])
        blend_step = 10,
        indices_list = None
    ) -> torch.FloatTensor:
        batch_size, _, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape


        # `sample` projections.
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # `context` projections.
        if encoder_hidden_states is not None:
            encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
            encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
            encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

            encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_hidden_states_query_proj = attn.norm_added_q(encoder_hidden_states_query_proj)
            if attn.norm_added_k is not None:
                encoder_hidden_states_key_proj = attn.norm_added_k(encoder_hidden_states_key_proj)

            query = torch.cat([encoder_hidden_states_query_proj, query], dim=2)
            key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
            value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)
        
        if image_rotary_emb is not None:
            from diffusers.models.embeddings import apply_rotary_emb

            query = apply_rotary_emb(query, image_rotary_emb)
            key = apply_rotary_emb(key, image_rotary_emb)

        HW = query.shape[2] - seq_len
        
        instance_num = len(instance_box_list)

        image_token_H = image_token_H_list[0] // 16
        image_token_W = image_token_W_list[0] // 16
        if instance_num == 0:
            instance_num = -1

        # After the blend step: branches are discarded, run standard full attention.
        if blend_done:
            if FluxNewAttnProcessor.guidance_mask is None:
                atten_mask = torch.zeros(seq_len+HW, seq_len+HW, device=query.device)
                cut_position_mask_list = []
                later_union = torch.zeros_like(position_mask_list[0], dtype=torch.bool)
                for mask in reversed(position_mask_list):
                    cut_mask = mask & (~later_union)
                    cut_position_mask_list.append(cut_mask)
                    later_union |= mask
                cut_position_mask_list = cut_position_mask_list[::-1]
                for i in range(instance_num + 1):
                    instance_text_idxs = instance_text_index_lst[i]
                    instance_text_idxs = torch.as_tensor(instance_text_idxs, device=query.device)
                    branch_image_token_index = bridge_image_token_index_list[i]
                    branch_image_token_index = torch.tensor(branch_image_token_index).to(query.device)
                    atten_mask[instance_text_idxs[:, None], instance_text_idxs] = 1
                    atten_mask[instance_text_idxs[:, None], seq_len + branch_image_token_index] = 1
                    atten_mask[(seq_len + branch_image_token_index)[:, None], instance_text_idxs] = 1
                    atten_mask[(seq_len + branch_image_token_index)[:, None], seq_len + branch_image_token_index] = 1
                    if i > 0 :
                        cut_instance_img_in_patch_idxs = cut_position_mask_list[i-1].reshape(image_token_H * image_token_W).nonzero(as_tuple=True)[0].to(query.device)
                        atten_mask[(seq_len+cut_instance_img_in_patch_idxs)[:, None], instance_text_idxs] = 1
                atten_mask = atten_mask.bool()
                FluxNewAttnProcessor.guidance_mask = atten_mask
            
            if FluxNewAttnProcessor.guidance_mask2 is None:
                atten_mask = torch.zeros(seq_len+HW, seq_len+HW, device=query.device)
                if instance_num > 0:
                    pm_flat_list = [m.reshape(image_token_H * image_token_W).bool().to(query.device) for m in position_mask_list]
                    union_fg_mask = torch.stack(pm_flat_list, dim=0).any(dim=0) # [len_I_glob] 全局前景并集
                    pure_bg_indices = torch.where(~union_fg_mask)[0].to(query.device)  # 纯背景像素位置
                    cut_position_mask_list = []
                    later_union = torch.zeros_like(position_mask_list[0], dtype=torch.bool)
                    for mask in reversed(position_mask_list):
                        cut_mask = mask & (~later_union)
                        cut_position_mask_list.append(cut_mask)
                        later_union |= mask
                    cut_position_mask_list = cut_position_mask_list[::-1]
                instance_text_idxs = instance_text_index_lst[0]
                instance_text_idxs = torch.as_tensor(instance_text_idxs, device=query.device)
                branch_image_token_index = bridge_image_token_index_list[0]
                branch_image_token_index = torch.tensor(branch_image_token_index).to(query.device)
                atten_mask[instance_text_idxs[:, None], instance_text_idxs] = 1
                atten_mask[instance_text_idxs[:, None], seq_len + branch_image_token_index] = 1
                atten_mask[(seq_len + pure_bg_indices)[:, None], instance_text_idxs] = 1
                atten_mask[(seq_len + pure_bg_indices)[:, None], seq_len + branch_image_token_index] = 1
                for i in range(1,instance_num + 1):
                    instance_text_idxs = instance_text_index_lst[i]
                    instance_text_idxs = torch.as_tensor(instance_text_idxs, device=query.device)
                    branch_image_token_index = bridge_image_token_index_list[i]
                    branch_image_token_index = torch.tensor(branch_image_token_index).to(query.device)
                    cut_instance_img_in_patch_idxs = cut_position_mask_list[i-1].reshape(image_token_H * image_token_W).nonzero(as_tuple=True)[0].to(query.device)
                    atten_mask[instance_text_idxs[:, None], instance_text_idxs] = 1
                    atten_mask[instance_text_idxs[:, None], seq_len + branch_image_token_index] = 1
                    atten_mask[(seq_len + branch_image_token_index)[:, None], instance_text_idxs] = 1
                    atten_mask[(seq_len + branch_image_token_index)[:, None], seq_len + branch_image_token_index] = 1
                    atten_mask[(seq_len + cut_instance_img_in_patch_idxs)[:, None], instance_text_idxs] = 1
                    atten_mask[(seq_len + cut_instance_img_in_patch_idxs)[:, None], seq_len + cut_instance_img_in_patch_idxs] = 1
                atten_mask = atten_mask.bool()
                FluxNewAttnProcessor.guidance_mask2 = atten_mask

            if FluxNewAttnProcessor.counter % 57 in hard_text_blocks_list:
                atten_mask = FluxNewAttnProcessor.guidance_mask2
            else:
                atten_mask = FluxNewAttnProcessor.guidance_mask

            # === 注意力捕获逻辑 (blend_done=True 阶段) ===
            should_capture = (
                FluxNewAttnProcessor.capture_attention
                and now_steps in FluxNewAttnProcessor.capture_steps
                and instance_num > 0
            )

            if should_capture:
                # 手动计算注意力权重: [B, H, seq_len+HW, seq_len+HW]
                attn_scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(head_dim)
                # 应用 mask (atten_mask 为 True 表示允许注意力)
                attn_scores = attn_scores.masked_fill(~atten_mask, float("-inf"))
                attn_weights = torch.softmax(attn_scores, dim=-1)
                #attn_weights = attn_scores
                step_key = f"step_{now_steps}"
                if step_key not in FluxNewAttnProcessor.attention_storage:
                    FluxNewAttnProcessor.attention_storage[step_key] = {}
                    FluxNewAttnProcessor.layer_counts[step_key] = {}

                # 对每个分支 (i > 0, 排除全局分支 i=0)
                for i in range(1, instance_num + 1):
                    branch_key = f"branch_{i}"
                    # 分支 image token (query) 的绝对索引
                    branch_img_idx = torch.tensor(
                        bridge_image_token_index_list[i], device=query.device
                    )
                    img_abs_idx = seq_len + branch_img_idx
                    # 分支 text token (key) 的绝对索引
                    text_abs_idx = torch.as_tensor(
                        instance_text_index_lst[i], device=query.device
                    )

                    # 记录分支的 image token 网格尺寸 (h, w)
                    if branch_key not in FluxNewAttnProcessor.branch_hw:
                        branch_h = image_token_H_list[i] // 16
                        branch_w = image_token_W_list[i] // 16
                        FluxNewAttnProcessor.branch_hw[branch_key] = (branch_h, branch_w)

                    # 提取 image(query) → text(key) 注意力: [B, H, N_img_i, N_text_i]
                    branch_attn = attn_weights[:, :, img_abs_idx][:, :, :, text_abs_idx]
                    # 对 head 取平均，再取 batch 第一个: [N_img_i, N_text_i]
                    branch_attn_mean = branch_attn.mean(dim=1)[0].float()

                    if branch_key not in FluxNewAttnProcessor.attention_storage[step_key]:
                        FluxNewAttnProcessor.attention_storage[step_key][branch_key] = branch_attn_mean.clone()
                        FluxNewAttnProcessor.layer_counts[step_key][branch_key] = 1
                    else:
                        FluxNewAttnProcessor.attention_storage[step_key][branch_key] += branch_attn_mean
                        FluxNewAttnProcessor.layer_counts[step_key][branch_key] += 1

                # 用手动计算的注意力权重完成前向传播
                hidden_states = torch.matmul(attn_weights.to(value.dtype), value)
            else:
                hidden_states = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False, attn_mask=atten_mask)

            FluxNewAttnProcessor.counter += 1
            hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
            hidden_states = hidden_states.to(query.dtype)

            if encoder_hidden_states is not None:
                encoder_hidden_states, hidden_states = (
                    hidden_states[:, : encoder_hidden_states.shape[1]],
                    hidden_states[:, encoder_hidden_states.shape[1] :],
                )
                hidden_states = attn.to_out[0](hidden_states)
                hidden_states = attn.to_out[1](hidden_states)
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
                return hidden_states, encoder_hidden_states
            else:
                return hidden_states

        
        if FluxNewAttnProcessor.hard_mask is None:
            atten_mask = torch.zeros(seq_len+HW, seq_len+HW, device=query.device)
            # 预先计算图像大画布中的纯背景索引和各个前景索引（仅 hard mask 用到，且仅在有实例时计算）
            if instance_num > 0:
                pm_flat_list = [m.reshape(image_token_H * image_token_W).bool().to(query.device) for m in position_mask_list]
                union_fg_mask = torch.stack(pm_flat_list, dim=0).any(dim=0) # [len_I_glob] 全局前景并集
                pure_bg_indices = torch.where(~union_fg_mask)[0].to(query.device)  # 纯背景像素位置
                cut_position_mask_list = []
                later_union = torch.zeros_like(position_mask_list[0], dtype=torch.bool)
                for mask in reversed(position_mask_list):
                    cut_mask = mask & (~later_union)
                    cut_position_mask_list.append(cut_mask)
                    later_union |= mask
                cut_position_mask_list = cut_position_mask_list[::-1]
            for i in range(instance_num + 1):
                instance_text_idxs = instance_text_index_lst[i]
                instance_text_idxs = torch.as_tensor(instance_text_idxs, device=query.device)
                branch_image_token_index = bridge_image_token_index_list[i]
                branch_image_token_index = torch.tensor(branch_image_token_index).to(query.device)
                atten_mask[instance_text_idxs[:, None], instance_text_idxs] = 1
                atten_mask[instance_text_idxs[:, None], seq_len + branch_image_token_index] = 1
                atten_mask[(seq_len + branch_image_token_index)[:, None], instance_text_idxs] = 1
                atten_mask[(seq_len + branch_image_token_index)[:, None], seq_len + branch_image_token_index] = 1
                if i == 0 :
                    atten_mask[(seq_len + pure_bg_indices)[:,None], seq_len + branch_image_token_index] = 0
                    atten_mask[(seq_len + pure_bg_indices)[:,None], seq_len + pure_bg_indices] = 1
                else:
                    k = i - 1
                    instance_img_in_patch_idxs = position_mask_list[k].reshape(image_token_H * image_token_W).nonzero(as_tuple=True)[0].to(query.device)
                    cut_mask_flat = cut_position_mask_list[k].reshape(image_token_H * image_token_W).to(query.device)
                    local_visible_bool = cut_mask_flat[instance_img_in_patch_idxs]
                    cut_instance_img_in_patch_idxs = branch_image_token_index[local_visible_bool]
                    atten_mask[(seq_len + pure_bg_indices)[:,None], seq_len + cut_instance_img_in_patch_idxs] = 1
            atten_mask = atten_mask.bool()
            FluxNewAttnProcessor.hard_mask = atten_mask
        
        if FluxNewAttnProcessor.soft_mask is None:
            atten_mask = torch.zeros(seq_len+HW, seq_len+HW, device=query.device)
            for i in range(instance_num + 1):
                instance_text_idxs = instance_text_index_lst[i]
                instance_text_idxs = torch.as_tensor(instance_text_idxs, device=query.device)
                branch_image_token_index = bridge_image_token_index_list[i]
                branch_image_token_index = torch.tensor(branch_image_token_index).to(query.device)
                atten_mask[instance_text_idxs[:, None], instance_text_idxs] = 1
                atten_mask[instance_text_idxs[:, None], seq_len + branch_image_token_index] = 1
                atten_mask[(seq_len + branch_image_token_index)[:, None], instance_text_idxs] = 1
                atten_mask[(seq_len + branch_image_token_index)[:, None], seq_len + branch_image_token_index] = 1
                if i > 0 :
                    k = i - 1
                    un_instance_img_in_patch_idxs = (position_mask_list[k].reshape(image_token_H * image_token_W) == 0).nonzero(as_tuple=True)[0].to(query.device)
                    atten_mask[instance_text_idxs[:, None], seq_len + un_instance_img_in_patch_idxs] = 1
                    atten_mask[(seq_len + branch_image_token_index)[:, None], seq_len + un_instance_img_in_patch_idxs] = 1
            atten_mask = atten_mask.bool()
            FluxNewAttnProcessor.soft_mask = atten_mask

        if FluxNewAttnProcessor.counter % 57 in vital_blocks_list:
            atten_mask = FluxNewAttnProcessor.hard_mask
        else:
            atten_mask = FluxNewAttnProcessor.soft_mask

        FluxNewAttnProcessor.counter += 1
        # === 注意力捕获逻辑 (blend_done=True 阶段) ===
        capture_last_attention = (
            now_steps == blend_step - 1
            and instance_num > 0
        )

        if capture_last_attention:
            # 手动计算注意力权重: [B, H, seq_len+HW, seq_len+HW]
            attn_scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(head_dim)
            # 应用 mask (atten_mask 为 True 表示允许注意力)
            attn_scores = attn_scores.masked_fill(~atten_mask, float("-inf"))
            attn_weights = torch.softmax(attn_scores, dim=-1)
            step_key = f"last_{now_steps}"
            if step_key not in FluxNewAttnProcessor.attention_storage:
                FluxNewAttnProcessor.attention_storage[step_key] = {}
                FluxNewAttnProcessor.layer_counts[step_key] = {}

            # 对每个分支 (i > 0, 排除全局分支 i=0)
            for i in range(1, instance_num + 1):
                branch_key = f"branch_{i}"
                # 分支 image token (query) 的绝对索引
                branch_img_idx = torch.tensor(
                    bridge_image_token_index_list[i], device=query.device
                )
                img_abs_idx = seq_len + branch_img_idx
                # 分支 text token (key) 的绝对索引
                text_abs_idx = torch.as_tensor(
                    instance_text_index_lst[i], device=query.device
                )

                # 记录分支的 image token 网格尺寸 (h, w)
                if branch_key not in FluxNewAttnProcessor.branch_hw:
                    branch_h = image_token_H_list[i] // 16
                    branch_w = image_token_W_list[i] // 16
                    FluxNewAttnProcessor.branch_hw[branch_key] = (branch_h, branch_w)

                # 提取 image(query) → text(key) 注意力: [B, H, N_img_i, N_text_i]
                branch_attn = attn_weights[:, :, img_abs_idx][:, :, :, text_abs_idx]
                # 对 head 取平均，再取 batch 第一个: [N_img_i, N_text_i]
                branch_attn_mean = branch_attn.mean(dim=1)[0].float()

                if branch_key not in FluxNewAttnProcessor.attention_storage[step_key]:
                    FluxNewAttnProcessor.attention_storage[step_key][branch_key] = branch_attn_mean.clone()
                    FluxNewAttnProcessor.layer_counts[step_key][branch_key] = 1
                else:
                    FluxNewAttnProcessor.attention_storage[step_key][branch_key] += branch_attn_mean
                    FluxNewAttnProcessor.layer_counts[step_key][branch_key] += 1

            # 用手动计算的注意力权重完成前向传播
            hidden_states = torch.matmul(attn_weights.to(value.dtype), value)
        else:
            hidden_states = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False, attn_mask=atten_mask)

        
        if FluxNewAttnProcessor.counter % (num_inference_steps * 57) == 0:
            print('clear attn mask')
            FluxNewAttnProcessor.counter = 0
            FluxNewAttnProcessor.soft_mask = None
            FluxNewAttnProcessor.hard_mask = None 

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            # Split the attention outputs.
            hidden_states, encoder_hidden_states = (
                hidden_states[:, encoder_hidden_states.shape[1] :],
                hidden_states[:, : encoder_hidden_states.shape[1]],
            )
            # linear proj
            hidden_states = attn.to_out[0](hidden_states)
            # dropout
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

            return hidden_states, encoder_hidden_states
        else:
            return hidden_states