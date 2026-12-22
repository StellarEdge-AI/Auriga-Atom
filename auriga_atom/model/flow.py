# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Euler integration with a shared key/value cache for the observation."""

import torch
from torchdiffeq import odeint

from ..normalization import flow_dof_mask
from .jil import LastDenoise, MCJudge
from .ops import ensure_nonempty_query_rows


class FlowSampler:
    @staticmethod
    def _get_flow_prefix_length(action_mask: torch.Tensor) -> int:
        has_action = action_mask.any(dim=1)
        if not bool(has_action.all().item()):
            raise ValueError("Every sample must contain flow action tokens")

        prefix_lengths = action_mask.to(torch.int64).argmax(dim=1)
        if not bool((prefix_lengths == prefix_lengths[0]).all().item()):
            raise ValueError(
                "prefix_length differs across batch; batch prompts must align"
            )
        return int(prefix_lengths[0].item())

    @staticmethod
    def _truncate_to_full_attention_prefix(cache, prefix_length: int) -> None:
        """Keep only immutable full-attention prefix K/V in a mixed cache."""
        for layer_idx in range(len(cache)):
            if cache.key_cache[layer_idx] is not None:
                cache.key_cache[layer_idx] = cache.key_cache[layer_idx][
                    :, :, :prefix_length, :
                ]
                cache.value_cache[layer_idx] = cache.value_cache[layer_idx][
                    :, :, :prefix_length, :
                ]
            cache.conv_states[layer_idx] = None
            cache.recurrent_states[layer_idx] = None

    @staticmethod
    def _clear_linear_attention_states(cache) -> None:
        for layer_idx in range(len(cache)):
            cache.conv_states[layer_idx] = None
            cache.recurrent_states[layer_idx] = None

    @staticmethod
    def _build_flow_postfix_attention_mask(
        attention_mask: torch.Tensor,
        prefix_length: int,
    ) -> torch.Tensor:
        """Build [B, postfix_Q, full_KV] visibility for bidirectional actions."""
        valid_tokens = attention_mask.to(torch.bool)
        valid_queries = valid_tokens[:, prefix_length:]
        mask = valid_queries.unsqueeze(2) & valid_tokens.unsqueeze(1)
        return ensure_nonempty_query_rows(mask)

    @torch.no_grad()
    def generate_flow_action(
        self,
        input_ids,
        action_horizon,
        action_dim,
        init_noise: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        num_inference_timesteps: int = 10,
        dof_mask: torch.Tensor | None = None,
        proprioception: torch.FloatTensor | None = None,
        agent_pos_mask: torch.Tensor | None = None,
        dataset_names: list[str] | None = None,
        judge: MCJudge | None = None,
        remaining_steps: int | None = None,
    ):
        if num_inference_timesteps < 1:
            raise ValueError("num_inference_timesteps must be at least 1")
        if judge is not None and (
            type(remaining_steps) is not int or remaining_steps < 1
        ):
            raise ValueError("remaining_steps must be a positive integer")

        batch_size = input_ids.shape[0]
        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_outputs = self.model.get_image_features(
                pixel_values,
                image_grid_thw,
            )
            image_embeds = torch.cat(image_outputs.pooler_output, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask = (
                (input_ids == self.config.image_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        inputs_embeds = self.model.scatter_proprioception_embeddings(
            input_ids, inputs_embeds, proprioception, agent_pos_mask
        )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.to(inputs_embeds.device)

        if position_ids is None:
            position_ids = self.model.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
            )
        if position_ids is None:
            position_ids = torch.arange(
                input_ids.shape[1], device=inputs_embeds.device
            ).view(1, 1, -1)
            position_ids = position_ids.expand(4, batch_size, -1)

        action_mask = input_ids == self.action_token_id_set["action_token_id"]
        prefix_length = self._get_flow_prefix_length(action_mask)
        postfix_length = input_ids.shape[1] - prefix_length
        if postfix_length != action_horizon or not bool(
            action_mask[:, prefix_length:].all().item()
        ):
            raise ValueError(
                "Flow KV-cache inference requires a contiguous action-only postfix "
                f"of length action_horizon={action_horizon}; got postfix length "
                f"{postfix_length}"
            )

        if init_noise is not None:
            noise = init_noise.to(device=inputs_embeds.device, dtype=torch.float32)
            expected_shape = (batch_size, action_horizon, action_dim)
            if noise.shape != expected_shape:
                raise ValueError(
                    f"init_noise shape {tuple(noise.shape)} != {expected_shape}"
                )
        else:
            noise = torch.randn(
                (batch_size, action_horizon, action_dim),
                dtype=torch.float32,
                device=inputs_embeds.device,
            )
        noisy_action = noise.clone()
        dof_mask = flow_dof_mask(dof_mask, noisy_action)
        times = self.action_preprocessor.get_inference_times(
            num_inference_timesteps, inputs_embeds.device, torch.float32
        )

        v_padding = None if bool(dof_mask.all()) else -noisy_action

        def predict_velocity(timestep, current_action, model_output):
            action_embeds = model_output.action_embeds.to(torch.float32)
            action_pred = self.action_preprocessor.action_proj_back(action_embeds)
            velocity = self.action_preprocessor.prediction_velocity(
                action_pred, current_action, timestep.view(batch_size, 1, 1)
            )
            if v_padding is not None:
                velocity = torch.where(dof_mask.bool(), velocity, v_padding)
            return velocity.reshape(batch_size, action_horizon, action_dim)

        # The first full forward pass produces both the initial velocity and the prefix cache.
        time_0 = times[0].unsqueeze(0).repeat(batch_size)
        action_embeds_0, adarms_cond_0 = self.action_preprocessor.step(
            timestep=time_0,
            noisy_action=noisy_action,
            dof_mask=dof_mask,
            dataset_names=dataset_names,
        )
        action_embeds_0 = action_embeds_0[
            :, :, : self.config.vla_config.dim_inputs[1]
        ].to(inputs_embeds.dtype)
        decoder = self.model.language_model
        if judge is not None:
            decoder = LastDenoise(
                decoder, judge, num_inference_timesteps, attention_mask
            )
        prefill_output = decoder(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=True,
            action_embeds=action_embeds_0,
            action_mask=action_mask,
            adarms_conds=adarms_cond_0,
        )
        prefix_cache = prefill_output.past_key_values
        v_0 = predict_velocity(time_0, noisy_action, prefill_output)
        noisy_action = noisy_action + (times[1] - times[0]) * v_0

        self._truncate_to_full_attention_prefix(prefix_cache, prefix_length)
        postfix_inputs_embeds = inputs_embeds[:, prefix_length:, :]
        postfix_position_ids = position_ids[..., prefix_length:]
        postfix_action_mask = action_mask[:, prefix_length:]
        postfix_attention_mask = self._build_flow_postfix_attention_mask(
            attention_mask, prefix_length
        )
        postfix_cache_position = torch.arange(
            prefix_length,
            input_ids.shape[1],
            device=inputs_embeds.device,
        )

        def run_postfix(action_embeds, adarms_cond):
            # Only full-attention layers reuse state across Euler steps.

            self._clear_linear_attention_states(prefix_cache)
            model_output = decoder(
                position_ids=postfix_position_ids,
                attention_mask=postfix_attention_mask,
                past_key_values=prefix_cache,
                inputs_embeds=postfix_inputs_embeds,
                use_cache=False,
                cache_position=postfix_cache_position,
                action_embeds=action_embeds,
                action_mask=postfix_action_mask,
                adarms_conds=adarms_cond,
            )
            self._clear_linear_attention_states(prefix_cache)
            return model_output

        def step_with_kvcache(timestep, current_action):
            timestep = timestep.unsqueeze(0).repeat(current_action.shape[0])
            action_embeds, adarms_cond = self.action_preprocessor.step(
                timestep=timestep,
                noisy_action=current_action,
                dof_mask=dof_mask,
                dataset_names=dataset_names,
            )
            action_embeds = action_embeds[
                :, :, : self.config.vla_config.dim_inputs[1]
            ].to(postfix_inputs_embeds.dtype)
            model_output = run_postfix(action_embeds, adarms_cond)
            return predict_velocity(timestep, current_action, model_output)

        if num_inference_timesteps == 1:
            predict_action_norm = noisy_action
        else:
            action_trajectory = odeint(
                step_with_kvcache,
                noisy_action,
                times[1:],
                method="euler",
            )
            predict_action_norm = action_trajectory[-1]

        if self.action_preprocessor.bce_gripper_indices:
            final_time = times[-1].unsqueeze(0).repeat(batch_size)
            final_embeds, final_adarms = self.action_preprocessor.step(
                timestep=final_time,
                noisy_action=predict_action_norm,
                dof_mask=dof_mask,
                dataset_names=dataset_names,
            )
            final_embeds = final_embeds[
                :, :, : self.config.vla_config.dim_inputs[1]
            ].to(postfix_inputs_embeds.dtype)
            final_output = run_postfix(final_embeds, final_adarms)
            final_gripper_logits = self.action_preprocessor.predict_gripper_logits(
                final_output.action_embeds.to(torch.float32)
            )
            predict_action_norm = self.action_preprocessor.decode_final_grippers(
                predict_action_norm, final_gripper_logits, dof_mask
            )

        predict_action = self.action_preprocessor.normalizer_action.unnormalize_data(
            predict_action_norm,
            dataset_names,
            dof_mask,
        )
        result = {
            "predict_action_norm": predict_action_norm,
            "predict_action": predict_action,
        }
        if judge is not None:
            result["confidence"] = decoder.probability(
                predict_action_norm, remaining_steps
            )
        return result
