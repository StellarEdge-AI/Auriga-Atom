# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import (
    Qwen3_5DynamicCache,
    Qwen3_5RMSNorm,
    Qwen3_5RMSNormGated,
    apply_mask_to_padding_states,
    apply_rotary_pos_emb,
    repeat_kv,
    torch_chunk_gated_delta_rule,
)
from .configuration import Qwen3_5Config
from .ops import (
    FusedRMSNormGated,
    chunk_gated_delta_rule,
    ensure_nonempty_query_rows,
    gated_rmsnorm,
    merge_qkv,
    preprocess_gated_delta_inputs,
)


class AtomAttention(nn.Module):
    """Use action projections on the contiguous action suffix, then attend to the shared prefix."""

    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.q_proj_action = nn.Linear(
            config.vla_config.dim_inputs[1],
            config.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj_action = nn.Linear(
            config.vla_config.dim_inputs[1],
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj_action = nn.Linear(
            config.vla_config.dim_inputs[1],
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj_action = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.vla_config.dim_inputs[1],
            bias=config.attention_bias,
        )

        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.q_norm_action = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm_action = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Qwen3_5DynamicCache | None = None,
        cache_position: torch.LongTensor | None = None,
        action_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        jil_capture=None,
    ):
        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len = input_shape
        action_length = action_embeds.shape[1]
        action_start = seq_len - action_length
        num_heads = self.q_proj.out_features // (self.head_dim * 2)
        num_kv_heads = self.k_proj.out_features // self.head_dim
        text_qkv = torch.cat(
            [
                self.q_proj(hidden_states),
                self.k_proj(hidden_states),
                self.v_proj(hidden_states),
            ],
            dim=-1,
        )
        action_qkv = torch.cat(
            [
                self.q_proj_action(action_embeds),
                self.k_proj_action(action_embeds),
                self.v_proj_action(action_embeds),
            ],
            dim=-1,
        )
        query_states, key_states, value_states, gate = merge_qkv(
            text_qkv,
            action_qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm_action.weight,
            self.k_norm_action.weight,
            num_heads,
            num_kv_heads,
            self.head_dim,
            self.q_norm.eps,
        )
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            if use_cache:
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )
            else:
                past_key_states = past_key_values.key_cache[self.layer_idx]
                past_value_states = past_key_values.value_cache[self.layer_idx]
                if past_key_states is not None:
                    key_states = torch.cat([past_key_states, key_states], dim=-2)
                    value_states = torch.cat([past_value_states, value_states], dim=-2)
        if jil_capture is not None:
            jil_capture(self.layer_idx, key_states, value_states)

        if attention_mask is not None and attention_mask.ndim == 3:
            attention_mask = (
                ensure_nonempty_query_rows(attention_mask).unsqueeze(1).to(torch.bool)
            )
        if attention_mask is not None:
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)
        attn_output = (
            F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                scale=self.scaling,
                is_causal=attention_mask is None and seq_len > 1,
                enable_gqa=attention_mask is None,
            )
            .transpose(1, 2)
            .contiguous()
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        output = self.o_proj(attn_output)
        action_rows = attn_output[:, action_start:].reshape(
            batch_size * action_length, -1
        )
        output_action = self.o_proj_action(action_rows).reshape(
            batch_size, action_length, -1
        )
        return output, output_action


class AtomGatedDeltaNet(nn.Module):
    """Update the image and text stream while masking out the action suffix."""

    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        A = torch.empty(self.num_v_heads).uniform_(0, 16).clamp_(min=1e-4)
        self.A_log = nn.Parameter(torch.log(A))

        _use_fla_gated = FusedRMSNormGated is not None and torch.cuda.is_available()
        self.norm = (
            Qwen3_5RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
            if not _use_fla_gated
            else FusedRMSNormGated(
                self.head_v_dim,
                eps=self.layer_norm_epsilon,
                activation=self.activation,
                dtype=(
                    config.dtype
                    if config.dtype is not None
                    else torch.get_default_dtype()
                ),
            )
        )

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.chunk_gated_delta_rule = (
            chunk_gated_delta_rule or torch_chunk_gated_delta_rule
        )
        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False
        )
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Qwen3_5DynamicCache | None = None,
        cache_position: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        action_embeds: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ):
        linear_attention_mask = ~action_mask
        if attention_mask is not None:
            linear_attention_mask = attention_mask & linear_attention_mask
        hidden_states = apply_mask_to_padding_states(
            hidden_states, linear_attention_mask
        )
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if cache_params is not None:
            conv_state = F.pad(
                mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0)
            )
            cache_params.conv_states[self.layer_idx] = conv_state
        mixed_qkv = F.silu(
            self.conv1d(mixed_qkv.to(self.conv1d.weight.dtype))[:, :, :seq_len]
        ).to(mixed_qkv.dtype)

        gdn_valid_mask = None
        if (
            linear_attention_mask is not None
            and linear_attention_mask.ndim == 2
            and linear_attention_mask.shape == (batch_size, seq_len)
        ):
            gdn_valid_mask = (
                linear_attention_mask
                if linear_attention_mask.dtype == torch.bool
                else (linear_attention_mask != 0)
            )
            mixed_qkv = mixed_qkv * gdn_valid_mask[:, None, :].to(mixed_qkv.dtype)

        query, key, value, beta, g, use_qk_l2norm_in_kernel = (
            preprocess_gated_delta_inputs(self, mixed_qkv, b, a, batch_size, seq_len)
        )
        if gdn_valid_mask is not None:
            valid_3d = gdn_valid_mask.unsqueeze(-1)
            beta = torch.where(valid_3d, beta, torch.zeros_like(beta))
            g = torch.where(valid_3d, g, torch.zeros_like(g))

        chunk_fn = (
            self.chunk_gated_delta_rule
            if query.is_cuda
            else torch_chunk_gated_delta_rule
        )
        core_attn_out, last_recurrent_state = chunk_fn(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=cache_params is not None,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = last_recurrent_state

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)

        if (
            not core_attn_out.is_cuda
            and FusedRMSNormGated is not None
            and isinstance(self.norm, FusedRMSNormGated)
        ):
            core_attn_out = gated_rmsnorm(
                core_attn_out, z, self.norm.weight, self.layer_norm_epsilon
            )
        else:
            core_attn_out = self.norm(core_attn_out, z)

        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1).to(
            self.out_proj.weight.dtype
        )

        output = self.out_proj(core_attn_out)
        return output, action_embeds
