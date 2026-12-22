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

"""Qwen3.5 image encoder, rotary embeddings and shared decoder layers."""

from collections.abc import Callable
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import PreTrainedModel
from transformers.utils.generic import maybe_autocast

from .configuration import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
from .ops import (
    adarmsnorm,
    flash_attn_varlen_func,
    gated_rmsnorm,
    rmsnorm,
    rotate_full,
    rotate_packed,
    silu_and_mul,
)
from .ops import pos_embed_interp as pos_embed_interp_op
from .ops import rot_pos_emb as rot_pos_emb_op


class Qwen3_5DynamicCache:
    """Full attention stores keys and values. Linear attention stores convolution and recurrent state."""

    is_compileable = False

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.layer_types = config.layer_types
        self.transformer_layers = [
            i
            for i in range(config.num_hidden_layers)
            if self.layer_types[i] == "full_attention"
        ]
        self.conv_states = [None for _ in range(config.num_hidden_layers)]
        self.recurrent_states = [None for _ in range(config.num_hidden_layers)]
        self.key_cache = [None for _ in range(config.num_hidden_layers)]
        self.value_cache = [None for _ in range(config.num_hidden_layers)]

    def __len__(self):
        return len(self.layer_types)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=2
            )

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        layer_idx = (
            self.transformer_layers[0]
            if layer_idx not in self.transformer_layers
            else layer_idx
        )
        if len(self.key_cache) <= layer_idx or self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_mask_sizes(
        self, cache_position: torch.Tensor, layer_idx: int
    ) -> tuple[int, int]:
        kv_offset = 0
        query_length = cache_position.shape[0]
        past_seen_tokens = self.get_seq_length(layer_idx)
        kv_length = query_length + past_seen_tokens
        return kv_length, kv_offset


class Qwen3_5VisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(
            seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


class Qwen3_5TextRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: Qwen3_5TextConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device or "cpu")

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    def compute_default_rope_parameters(
        config: Qwen3_5TextConfig | None = None,
        device: Optional["torch.device"] = None,
        seq_len: int | None = None,
    ) -> tuple["torch.Tensor", float]:
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        dim = int(head_dim * partial_rotary_factor)

        attention_factor = 1.0

        inv_freq = 1.0 / (
            base
            ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = (
            x.device.type
            if isinstance(x.device.type, str) and x.device.type != "mps"
            else "cpu"
        )
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Interleave time, height and width frequencies for image tokens."""
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        if gate is None:
            input_dtype = hidden_states.dtype
            hidden_states = hidden_states.to(torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(
                variance + self.variance_epsilon
            )
            return (self.weight * hidden_states.to(input_dtype)).to(input_dtype)

        return gated_rmsnorm(hidden_states, gate, self.weight, self.variance_epsilon)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if (
        attention_mask is not None
        and attention_mask.ndim == 2
        and attention_mask.shape[1] >= 1
    ):
        mask = (
            attention_mask
            if attention_mask.dtype == torch.bool
            else (attention_mask != 0)
        )
        if mask.shape == hidden_states.shape[:2]:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * mask[:, :, None]).to(dtype)

    return hidden_states


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=1,
    )

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(
                -1, -2
            )
            @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    rotary_dim = cos.shape[-1]

    if rotary_dim % 2 != 0:
        q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        q_embed = torch.cat([q_embed, q_pass], dim=-1)
        k_embed = torch.cat([k_embed, k_pass], dim=-1)
        return q_embed, k_embed

    cos_half = cos[..., : rotary_dim // 2].float().contiguous()
    sin_half = sin[..., : rotary_dim // 2].float().contiguous()
    if unsqueeze_dim == 1:
        q_full = q.transpose(1, 2)
        k_full = k.transpose(1, 2)
        q_embed, k_embed = rotate_full(
            q_full, k_full, cos_half, sin_half, rotary_dim=rotary_dim
        )
        q_embed = q_embed.transpose(1, 2)
        k_embed = k_embed.transpose(1, 2)
    else:
        q_embed, k_embed = rotate_full(q, k, cos_half, sin_half, rotary_dim=rotary_dim)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _fuse_split_weights_for_load(state_dict, prefix, fused_key, src_keys, dim=0):
    fk = prefix + fused_key
    src_full = [prefix + s for s in src_keys]
    if fk in state_dict:
        return
    if all(s in state_dict for s in src_full):
        state_dict[fk] = torch.cat([state_dict.pop(s) for s in src_full], dim=dim)


class AtomMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act

        self.gate_up_proj = nn.Linear(
            self.hidden_size, 2 * self.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[self.hidden_act]

        self.use_silu_and_mul = self.hidden_act in ("silu", "swish")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        _fuse_split_weights_for_load(
            state_dict,
            prefix,
            "gate_up_proj.weight",
            ["gate_proj.weight", "up_proj.weight"],
        )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _activation_chunk(self, gate_up):
        if self.use_silu_and_mul:
            return silu_and_mul(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        hidden_states = self._activation_chunk(gate_up)
        return self.down_proj(hidden_states)


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return rmsnorm(x, self.weight.float(), self.eps, zero_centered=True)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Qwen3_5AdaptiveRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, cond_dim: int = 512):
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.cond_dim = cond_dim

        self.dense = nn.Linear(cond_dim, dim * 3, bias=True)
        nn.init.zeros_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(
                f"Expected conditioning dimension {self.cond_dim}, got {cond.shape[-1]}"
            )

        if torch.is_autocast_enabled():
            dense_dtype = x.dtype
        elif hasattr(self.dense, "weight") and self.dense.weight.numel() > 0:
            dense_dtype = self.dense.weight.dtype
        elif (
            getattr(self.dense, "bias", None) is not None
            and self.dense.bias.numel() > 0
        ):
            dense_dtype = self.dense.bias.dtype
        else:
            dense_dtype = cond.dtype
        modulation = self.dense(cond.to(dtype=dense_dtype))

        if x.dim() == 3 and modulation.dim() == 2:
            modulation = modulation.unsqueeze(1)

        return adarmsnorm(x, modulation, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}, cond_dim={self.cond_dim}"


class Qwen3_5PreTrainedModel(PreTrainedModel):
    config: Qwen3_5Config
    base_model_prefix = "model"
    _no_split_modules = ["AtomDecoderLayer", "Qwen3_5VisionBlock"]
    _skip_keys_device_placement = "past_key_values"
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]
    _is_stateful = True


class Qwen3_5VisionMLP(nn.Module):
    def __init__(
        self,
        config,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def _activation_chunk(self, hidden_state):
        return self.act_fn(hidden_state)

    def forward(self, hidden_state):
        hidden_state = self.linear_fc1(hidden_state)
        hidden_state = self._activation_chunk(hidden_state)
        return self.linear_fc2(hidden_state)


class Qwen3_5VisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(
            -1, self.embed_dim
        )
        return hidden_states


def _run_layer_norm_preserve_dtype(norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    norm_dtype = norm.weight.dtype if norm.weight is not None else orig_dtype
    if orig_dtype != norm_dtype:
        return norm(x.to(norm_dtype)).to(orig_dtype)
    return norm(x)


class Qwen3_5VisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3_5VisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_in = x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x
        norm_dtype = (
            self.norm.weight.dtype if self.norm.weight is not None else norm_in.dtype
        )
        x = (
            self.norm(norm_in.to(norm_dtype))
            .to(self.linear_fc1.weight.dtype)
            .view(-1, self.hidden_size)
        )
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


class Qwen3_5VisionAttention(nn.Module):
    def __init__(self, config: Qwen3_5VisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        lengths: list[int],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        offsets: torch.Tensor | None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        qkv = self.qkv(hidden_states)
        cos, sin = position_embeddings
        qkv = rotate_packed(
            qkv,
            self.num_heads,
            self.num_heads,
            cos.float().contiguous().unsqueeze(0),
            sin.float().contiguous().unsqueeze(0),
        )
        query_states, key_states, value_states = qkv.view(
            seq_length, 3, self.num_heads, -1
        ).unbind(1)

        if offsets is not None:
            longest = max(lengths)
            output = flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                offsets,
                offsets,
                longest,
                longest,
                softmax_scale=self.scaling,
            )
            return self.proj(output.reshape(seq_length, -1))

        # Each image attends only to its own patches.
        chunks = [
            x.transpose(0, 1).unsqueeze(0).split(lengths, dim=2)
            for x in (query_states, key_states, value_states)
        ]
        views = [
            F.scaled_dot_product_attention(q, k, v, scale=self.scaling, enable_gqa=True)
            .transpose(1, 2)
            .contiguous()
            for q, k, v in zip(*chunks, strict=True)
        ]
        return self.proj(torch.cat(views, dim=1).reshape(seq_length, -1))


class Qwen3_5VisionBlock(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()

        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5VisionAttention(config=config)
        self.mlp = Qwen3_5VisionMLP(
            config=config,
        )

    def _apply_norm1(self, hidden_states):
        return _run_layer_norm_preserve_dtype(self.norm1, hidden_states)

    def _apply_norm2(self, hidden_states):
        return _run_layer_norm_preserve_dtype(self.norm2, hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lengths: list[int],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        offsets: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self._apply_norm1(hidden_states),
            lengths=lengths,
            position_embeddings=position_embeddings,
            offsets=offsets,
        )
        hidden_states = hidden_states + self.mlp(self._apply_norm2(hidden_states))
        return hidden_states


class Qwen3_5VisionModel(Qwen3_5PreTrainedModel):
    config: Qwen3_5VisionConfig
    input_modalities = ("image",)
    _no_split_modules = ["Qwen3_5VisionBlock"]

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)

        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3_5VisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList(
            [
                Qwen3_5VisionBlock(
                    config,
                )
                for _ in range(config.depth)
            ]
        )
        self.merger = Qwen3_5VisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

    def rot_pos_emb(
        self, grid_thw: torch.Tensor, total_output_tokens: int | None = None
    ) -> torch.Tensor:
        return rot_pos_emb_op(
            self.rotary_pos_emb.inv_freq,
            grid_thw,
            self.spatial_merge_size,
            total_output_tokens=total_output_tokens,
        )

    def fast_pos_embed_interpolate(
        self, grid_thw: torch.Tensor, total_output_tokens: int | None = None
    ) -> torch.Tensor:
        return pos_embed_interp_op(
            grid_thw,
            self.pos_embed.weight,
            self.num_grid_per_side,
            self.config.spatial_merge_size,
            total_output_tokens=total_output_tokens,
        )

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        hidden_states = self.patch_embed(hidden_states)

        total_output_tokens = kwargs.pop("total_output_tokens", None)
        pos_embeds = self.fast_pos_embed_interpolate(
            grid_thw, total_output_tokens=total_output_tokens
        )
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        rotary_pos_emb = self.rot_pos_emb(
            grid_thw, total_output_tokens=total_output_tokens
        )

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        position_embeddings = (
            rotary_pos_emb.cos().float(),
            rotary_pos_emb.sin().float(),
        )

        sizes = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
        offsets = None
        if flash_attn_varlen_func is not None and hidden_states.is_cuda:
            offsets = F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
        lengths = sizes.tolist()
        for block in self.blocks:
            hidden_states = block(hidden_states, lengths, position_embeddings, offsets)

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )
