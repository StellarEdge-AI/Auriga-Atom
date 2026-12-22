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

"""Qwen3.5 image encoder and paired text/action decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from transformers.masking_utils import create_causal_mask

from .action import ActionProcessor
from .attention import AtomAttention, AtomGatedDeltaNet
from .backbone import (
    AtomMLP,
    Qwen3_5AdaptiveRMSNorm,
    Qwen3_5DynamicCache,
    Qwen3_5PreTrainedModel,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
    Qwen3_5VisionModel,
)
from .configuration import Qwen3_5Config, Qwen3_5TextConfig
from .flow import FlowSampler
from .ops import joint_attention_mask, qwen35_get_rope_index


@dataclass
class DecoderOutput:
    last_hidden_state: torch.Tensor
    action_embeds: torch.Tensor
    past_key_values: Qwen3_5DynamicCache


class AtomDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = AtomGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = AtomAttention(config, layer_idx)

        vla = config.vla_config
        text_dim, action_dim = vla.dim_inputs
        self.mlp = AtomMLP(text_dim, config.intermediate_size, config.hidden_act)
        self.mlp_action_expert = AtomMLP(
            action_dim, vla.action_mlp_intermediate_size, config.hidden_act
        )
        self.input_layernorm = Qwen3_5RMSNorm(text_dim, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            text_dim, eps=config.rms_norm_eps
        )
        self.input_layernorm_action = Qwen3_5AdaptiveRMSNorm(
            action_dim, eps=config.rms_norm_eps, cond_dim=vla.adarms_cond_dim
        )
        self.post_attention_layernorm_action = Qwen3_5AdaptiveRMSNorm(
            action_dim, eps=config.rms_norm_eps, cond_dim=vla.adarms_cond_dim
        )

    def forward(
        self,
        hidden_states,
        action_embeds,
        adarms_conds,
        position_embeddings,
        attention_mask,
        action_mask,
        past_key_values,
        cache_position,
        use_cache,
        jil_capture=None,
    ):
        text = self.input_layernorm(hidden_states)
        actions, gate = self.input_layernorm_action(action_embeds, adarms_conds)
        if self.layer_type == "linear_attention":
            text, actions = self.linear_attn(
                text,
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                action_embeds=actions,
                action_mask=action_mask,
            )
        else:
            text, actions = self.self_attn(
                text,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                action_embeds=actions,
                use_cache=use_cache,
                jil_capture=jil_capture,
            )
        hidden_states = hidden_states + text
        action_embeds = action_embeds + actions * gate

        text = self.post_attention_layernorm(hidden_states)
        actions, gate = self.post_attention_layernorm_action(
            action_embeds, adarms_conds
        )
        return hidden_states + self.mlp(text), action_embeds + self.mlp_action_expert(
            actions
        ) * gate


class AtomTextModel(Qwen3_5PreTrainedModel):
    config: Qwen3_5TextConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            AtomDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_action = Qwen3_5AdaptiveRMSNorm(
            config.vla_config.dim_inputs[1],
            eps=config.rms_norm_eps,
            cond_dim=config.vla_config.adarms_cond_dim,
        )
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)

    def forward(
        self,
        *,
        inputs_embeds,
        position_ids,
        attention_mask,
        action_embeds,
        action_mask,
        adarms_conds,
        use_cache,
        past_key_values=None,
        cache_position=None,
        jil_capture=None,
    ):
        if use_cache and past_key_values is None:
            past_key_values = Qwen3_5DynamicCache(config=self.config)

        if cache_position is None:
            start = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                start, start + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        else:
            start = int(cache_position[0].item())

        text_positions = None
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_positions, position_ids = position_ids[0], position_ids[1:]

        if inputs_embeds.shape[1] > 1 and (start == 0 or attention_mask.ndim == 3):
            full_mask = joint_attention_mask(attention_mask, action_mask)
        else:
            full_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=text_positions,
            )
        linear_mask = None if start > 0 else attention_mask
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            mask = linear_mask if layer.layer_type == "linear_attention" else full_mask
            hidden_states, action_embeds = layer(
                hidden_states,
                action_embeds,
                adarms_conds,
                position_embeddings,
                mask,
                action_mask,
                past_key_values,
                cache_position,
                use_cache,
                jil_capture=jil_capture,
            )
        hidden_states = self.norm(hidden_states)
        action_embeds, _ = self.norm_action(action_embeds, adarms_conds)
        return DecoderOutput(hidden_states, action_embeds, past_key_values)


class AtomBackbone(Qwen3_5PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.visual = Qwen3_5VisionModel._from_config(config.vision_config)
        self.language_model = AtomTextModel._from_config(config.text_config)
        self.action_processor = ActionProcessor(config.vla_config)

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def get_image_features(self, pixel_values, image_grid_thw):
        pixel_values = pixel_values.type(self.visual.dtype)
        token_counts = image_grid_thw.prod(-1)
        split_sizes = (token_counts // self.visual.spatial_merge_size**2).tolist()
        output = self.visual(
            pixel_values,
            grid_thw=image_grid_thw,
            total_output_tokens=int(token_counts.sum().item()),
        )
        output.pooler_output = torch.split(output.pooler_output, split_sizes)
        return output

    def compute_3d_position_ids(self, input_ids, image_grid_thw, attention_mask):
        if image_grid_thw is None:
            return None
        types = (input_ids == self.config.image_token_id).to(torch.int32)
        position_ids = qwen35_get_rope_index(
            input_ids,
            types,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
        )
        return position_ids

    def scatter_proprioception_embeddings(
        self, input_ids, inputs_embeds, proprioception, agent_pos_mask
    ):
        use_state_string_representation = getattr(
            self.config, "use_state_string_representation", False
        )
        if proprioception is not None and not use_state_string_representation:
            proprioception = proprioception.to(inputs_embeds.device).to(
                inputs_embeds.dtype
            )
            agent_pos_mask = agent_pos_mask.to(inputs_embeds.device).to(
                inputs_embeds.dtype
            )
            proprioception = self.action_processor.proprioception_proj(
                proprioception, agent_pos_mask
            )
            mask = input_ids == self.action_token_id_set["propri_token_id"]
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            proprioception_mask = mask_expanded.to(inputs_embeds.device)

            proprioception = proprioception.to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                proprioception_mask, proprioception
            )

        return inputs_embeds


class AurigaAtomModel(nn.Module, FlowSampler):
    def __init__(self, config: Qwen3_5Config, processor):
        super().__init__()
        self.config = config
        self.model = AtomBackbone(config)
        token_id = processor.tokenizer.convert_tokens_to_ids
        self.action_token_id_set = {
            "propri_token_id": token_id("<|propri|>"),
            "action_token_id": token_id("<|action|>"),
        }
        self.model.action_token_id_set = self.action_token_id_set

    @property
    def action_preprocessor(self):
        return self.model.action_processor

    def to_bfloat16_for_selected_params(self):
        """Keep normalization, convolution and action parameters in float32."""
        keep = (
            "norm",
            "a_log",
            "dt_bias",
            "conv1d",
            "pos_embed",
            "action_processor",
        )
        for name, param in self.named_parameters():
            dtype = (
                torch.float32
                if any(k in name.lower() for k in keep)
                else torch.bfloat16
            )
            param.data = param.data.to(dtype)

    def forward(self, **inputs):
        return self.generate_flow_action(**inputs)
