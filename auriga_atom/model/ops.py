# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Tensor operations for the image encoder and the two decoder streams."""

import itertools

import torch
import torch.nn.functional as F
from transformers.utils.import_utils import (
    is_flash_attn_2_available,
    is_flash_linear_attention_available,
)

# Only select the evaluation backend when both optional packages are present.
if is_flash_attn_2_available() and is_flash_linear_attention_available():
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from flash_attn import flash_attn_varlen_func
else:
    FusedRMSNormGated = chunk_gated_delta_rule = flash_attn_varlen_func = None


def rmsnorm(hidden_states, weight, eps=1e-6, zero_centered=False):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    if zero_centered:
        weight = weight + 1.0
    return (weight * hidden_states).to(input_dtype)


def gated_rmsnorm(input, gate, weight, eps=1e-6):
    input_dtype = input.dtype
    hidden_states = input.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    hidden_states = weight * hidden_states.to(input_dtype)
    hidden_states = hidden_states * torch.nn.functional.silu(gate.to(torch.float32))
    return hidden_states.to(input_dtype)


def adarmsnorm(x, modulation, eps=1e-6):
    dtype = x.dtype

    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normed = x * torch.rsqrt(var + eps)
    if x.dim() == 3 and modulation.dim() == 2:
        modulation = modulation.unsqueeze(1)
    scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
    out = normed * (1.0 + scale.to(torch.float32)) + shift.to(torch.float32)
    return out.to(dtype), gate.to(dtype)


def silu_and_mul(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    gate.copy_(F.silu(gate) * up)
    return gate


def pos_embed_interp(
    grid_thw,
    pos_embed_weight,
    num_grid_per_side: int,
    spatial_merge_size: int,
    total_output_tokens=None,
):
    del total_output_tokens
    out_dtype = pos_embed_weight.dtype
    pos_embed_weight = pos_embed_weight.float()
    grid_thw_list = grid_thw.tolist()
    grid_ts = [row[0] for row in grid_thw_list]
    grid_hs = [row[1] for row in grid_thw_list]
    grid_ws = [row[2] for row in grid_thw_list]
    device = pos_embed_weight.device

    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]

    for _t, h, w in grid_thw_list:
        h_idxs = torch.linspace(0, num_grid_per_side - 1, h)
        w_idxs = torch.linspace(0, num_grid_per_side - 1, w)

        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=num_grid_per_side - 1)

        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor

        base_h = h_idxs_floor * num_grid_per_side
        base_h_ceil = h_idxs_ceil * num_grid_per_side

        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())

    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(weight_list, dtype=torch.float32, device=device)
    pos_embeds = pos_embed_weight[idx_tensor] * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

    patch_pos_embeds_permute = []
    merge_size = spatial_merge_size
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(
                t, h // merge_size, merge_size, w // merge_size, merge_size, -1
            )
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds_permute.append(pos_embed)
    return torch.cat(patch_pos_embeds_permute).to(out_dtype)


def rot_pos_emb(inv_freq, grid_thw, spatial_merge_size, total_output_tokens=None):
    del total_output_tokens
    if inv_freq.dtype != torch.float32:
        inv_freq = inv_freq.to(torch.float32)
    pos_ids = []
    for t, h, w in grid_thw:
        t, h, w = int(t), int(h), int(w)
        if h % spatial_merge_size != 0 or w % spatial_merge_size != 0:
            raise ValueError(
                f"grid h={h}, w={w} must be divisible by spatial_merge_size={spatial_merge_size}"
            )
        hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
        hpos_ids = (
            hpos_ids.reshape(
                h // spatial_merge_size,
                spatial_merge_size,
                w // spatial_merge_size,
                spatial_merge_size,
            )
            .permute(0, 2, 1, 3)
            .flatten()
        )
        wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
        wpos_ids = (
            wpos_ids.reshape(
                h // spatial_merge_size,
                spatial_merge_size,
                w // spatial_merge_size,
                spatial_merge_size,
            )
            .permute(0, 2, 1, 3)
            .flatten()
        )
        pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    pos_ids = torch.cat(pos_ids, dim=0).to(inv_freq.device)
    max_grid_size = grid_thw[:, 1:].max()
    seq = torch.arange(max_grid_size, device=inv_freq.device, dtype=inv_freq.dtype)
    rotary_pos_emb_full = torch.outer(seq, inv_freq)
    rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
    return rotary_pos_emb.to(torch.float)


def qwen35_get_rope_index(
    input_ids: torch.LongTensor,
    mm_token_type_ids: torch.IntTensor,
    image_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    spatial_merge_size: int = 1,
) -> torch.Tensor:
    position_ids = torch.zeros(
        3,
        input_ids.shape[0],
        input_ids.shape[1],
        dtype=torch.int64,
        device=input_ids.device,
    )
    grids = iter(image_grid_thw)

    for batch_idx, current_input_ids in enumerate(input_ids):
        input_token_type = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            valid_mask = attention_mask[batch_idx].bool()
            current_input_ids = current_input_ids[valid_mask]
            input_token_type = input_token_type[valid_mask]

        input_type_group = []
        for key, group in itertools.groupby(
            enumerate(input_token_type.tolist()), lambda x: x[1]
        ):
            group = list(group)
            start_index = group[0][0]
            end_index = group[-1][0] + 1
            input_type_group.append((key, start_index, end_index))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_group:
            if modality_type == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=input_ids.device)
                    .view(1, -1)
                    .expand(3, -1)
                    + current_pos
                )
                current_pos += text_len
            else:
                grid_thw = next(grids)
                llm_grid_t = grid_thw[0].item()
                llm_grid_h = grid_thw[1].item() // spatial_merge_size
                llm_grid_w = grid_thw[2].item() // spatial_merge_size
                image_seq_length = llm_grid_h * llm_grid_w * llm_grid_t
                position_width = torch.arange(
                    current_pos,
                    current_pos + llm_grid_w,
                    device=input_ids.device,
                ).repeat(llm_grid_h * llm_grid_t)
                position_height = torch.arange(
                    current_pos,
                    current_pos + llm_grid_h,
                    device=input_ids.device,
                ).repeat_interleave(llm_grid_w * llm_grid_t)
                position_temporal = torch.full(
                    (image_seq_length,),
                    current_pos,
                    device=input_ids.device,
                    dtype=torch.long,
                )
                llm_pos_ids_list.append(
                    torch.stack(
                        [position_temporal, position_height, position_width],
                        dim=0,
                    )
                )
                current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if attention_mask is not None:
            position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = (
                llm_positions.to(position_ids.device)
            )
        else:
            position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
    return position_ids


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _rotate_interleave(x):
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def rotate(q, k, cos, sin, interleave=False, **kwargs):
    cos = cos.float()
    sin = sin.float()
    rotary_dim = cos.size(-1) * 2
    head_dim = q.size(-1)
    if rotary_dim > head_dim:
        raise ValueError(
            f"rotary_dim ({rotary_dim}) > head_dim ({head_dim}): "
            f"cos last dim ({cos.size(-1)}) is too large for q"
        )
    partial = rotary_dim < head_dim
    if partial:
        q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    else:
        q_rot, k_rot = q, k
    cos = cos.unsqueeze(-2)
    sin = sin.unsqueeze(-2)
    if interleave:
        cos = cos.repeat_interleave(2, dim=-1)
        sin = sin.repeat_interleave(2, dim=-1)
        q_embed = q_rot.float() * cos + _rotate_interleave(q_rot.float()) * sin
        k_embed = k_rot.float() * cos + _rotate_interleave(k_rot.float()) * sin
    else:
        cos = torch.cat((cos, cos), dim=-1)
        sin = torch.cat((sin, sin), dim=-1)
        q_embed = q_rot.float() * cos + _rotate_half(q_rot.float()) * sin
        k_embed = k_rot.float() * cos + _rotate_half(k_rot.float()) * sin
    if partial:
        q_embed = torch.cat([q_embed.to(q.dtype), q_pass], dim=-1)
        k_embed = torch.cat([k_embed.to(k.dtype), k_pass], dim=-1)
    else:
        q_embed = q_embed.to(q.dtype)
        k_embed = k_embed.to(k.dtype)
    return q_embed, k_embed


def rotate_full(q, k, cos, sin, interleave=False, rotary_dim=None):
    if rotary_dim is None:
        rotary_dim = cos.size(-1) * 2
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed, k_embed = rotate(q_rot, k_rot, cos, sin, interleave=interleave)
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


def rotate_packed(qkv, q_num_heads, kv_num_heads, cos, sin, interleave=False, **kwargs):
    if qkv.dim() != 2:
        raise ValueError(f"Expected packed qkv to be 2D, got {qkv.dim()}D")
    if qkv.stride(-1) != 1:
        raise ValueError("Expected packed qkv last dimension to have stride 1")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError("Expected rope cos/sin to be float32")
    if not cos.is_contiguous() or not sin.is_contiguous():
        raise ValueError("Expected rope cos/sin to be contiguous")

    head_dim = cos.size(-1) * 2
    q_dim = q_num_heads * head_dim
    kv_dim = kv_num_heads * head_dim
    if qkv.size(-1) != q_dim + 2 * kv_dim:
        raise ValueError(
            f"Expected packed qkv last dim {q_dim + 2 * kv_dim}, got {qkv.size(-1)}"
        )

    q = qkv[..., :q_dim].view(*qkv.shape[:-1], q_num_heads, head_dim)
    k = qkv[..., q_dim : q_dim + kv_dim].view(*qkv.shape[:-1], kv_num_heads, head_dim)

    if qkv.dim() == 2 and cos.dim() == 3 and cos.shape[0] == 1:
        cos = cos.squeeze(0)
        sin = sin.squeeze(0)

    q_embed, k_embed = rotate(q, k, cos, sin, interleave=interleave)
    q.copy_(q_embed)
    k.copy_(k_embed)
    return qkv


def _zero_centered_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return rmsnorm(x, weight.float(), eps, zero_centered=True)


# Replace the contiguous action rows after normalizing the two sets of projections.
def merge_qkv(
    text_qkv: torch.Tensor,
    action_qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_action_weight: torch.Tensor,
    k_action_weight: torch.Tensor,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    epsilon: float,
):
    H, Hkv, D = int(num_heads), int(num_key_value_heads), int(head_dim)
    q_block = H * 2 * D
    k_block = Hkv * D

    def split_norm(qkv, qw, kw):
        bsz, seqlen, _ = qkv.shape
        qg = qkv[..., :q_block].reshape(bsz, seqlen, H, 2 * D)
        query = _zero_centered_rmsnorm(qg[..., :D].contiguous(), qw, epsilon)
        gate = qg[..., D:].reshape(bsz, seqlen, H * D)
        key = _zero_centered_rmsnorm(
            qkv[..., q_block : q_block + k_block]
            .reshape(bsz, seqlen, Hkv, D)
            .contiguous(),
            kw,
            epsilon,
        )
        value = qkv[..., q_block + k_block :].reshape(bsz, seqlen, Hkv, D).contiguous()
        return query, key, value, gate

    text = split_norm(text_qkv, q_weight, k_weight)
    actions = split_norm(action_qkv, q_action_weight, k_action_weight)
    prefix = text_qkv.shape[1] - action_qkv.shape[1]
    return tuple(
        torch.cat((base[:, :prefix], suffix), dim=1)
        for base, suffix in zip(text, actions, strict=True)
    )


def pack_gated_delta_qkv(
    module,
    mixed_qkv: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv,
        [
            module.key_dim,
            module.key_dim,
            module.value_dim,
        ],
        dim=-1,
    )

    query = query.reshape(batch_size, seq_len, -1, module.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, module.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, module.head_v_dim)
    if module.num_v_heads // module.num_k_heads > 1:
        query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
        key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
    return query, key, value


def preprocess_gated_delta_inputs(
    module,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    query, key, value = pack_gated_delta_qkv(module, mixed_qkv, batch_size, seq_len)
    beta = b.sigmoid()

    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    return query, key, value, beta, g, True


def ensure_nonempty_query_rows(mask: torch.Tensor) -> torch.Tensor:
    if mask is None or mask.ndim < 3:
        return mask
    empty_rows = ~(mask != 0).any(dim=-1)
    if not bool(empty_rows.any()):
        return mask
    out = mask.clone()
    q_len, k_len = out.shape[-2], out.shape[-1]
    one = torch.ones((), dtype=out.dtype, device=out.device)
    q_idx = torch.arange(q_len, device=out.device)
    if q_len == k_len:
        k_idx = q_idx
    else:
        offset = max(0, k_len - q_len)
        k_idx = (q_idx + offset).clamp(0, max(0, k_len - 1))
    diag_mask = torch.zeros((q_len, k_len), dtype=torch.bool, device=out.device)
    diag_mask[q_idx, k_idx] = True
    while diag_mask.ndim < out.ndim:
        diag_mask = diag_mask.unsqueeze(0)
    return torch.where(empty_rows.unsqueeze(-1) & diag_mask, one, out)


def joint_attention_mask(attention_mask, action_mask):
    """Image and text tokens are causal. Each action can see the full action block."""
    if attention_mask is not None and attention_mask.dim() == 3:
        return ensure_nonempty_query_rows(attention_mask)
    padding = attention_mask == 0 if attention_mask is not None else None
    batch, length = action_mask.shape
    causal = torch.tril(
        torch.ones((length, length), dtype=torch.bfloat16, device=action_mask.device)
    )
    mask = causal.unsqueeze(0).expand(batch, -1, -1).clone()
    block = action_mask.bool()
    mask = torch.where(
        block[:, :, None] & block[:, None, :], torch.ones_like(mask), mask
    )
    if padding is not None:
        mask = torch.where(padding[:, None, :], torch.zeros_like(mask), mask)
        mask = torch.where(padding[:, :, None], torch.zeros_like(mask), mask)
    return ensure_nonempty_query_rows(mask)
