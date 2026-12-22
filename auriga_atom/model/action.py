# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

import logging
import math

import torch
from torch import nn

from ..normalization import bce_gripper_indices, zero_coordinates

logger = logging.getLogger(__name__)


class SinusoidalPosEmb(nn.Module):
    def __init__(
        self,
        dim: int,
        min_period: float = 4e-3,
        max_period: float = 4.0,
        legacy_10000_scale: bool = False,
    ):
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"embedding_dim ({dim}) must be a positive even integer")
        if min_period <= 0.0 or max_period <= 0.0 or max_period < min_period:
            raise ValueError(
                f"Invalid period bounds: min_period={min_period}, max_period={max_period}"
            )
        self.dim = dim
        self.min_period = float(min_period)
        self.max_period = float(max_period)
        self.legacy_10000_scale = bool(legacy_10000_scale)

    def forward(self, x):
        half_dim = self.dim // 2
        x_f32 = x.to(dtype=torch.float32)
        if self.legacy_10000_scale:
            denom = max(half_dim - 1, 1)
            exponent = math.log(10000.0) / denom
            frequencies = torch.exp(
                torch.arange(half_dim, device=x.device, dtype=torch.float32) * -exponent
            )
        else:
            if half_dim == 1 or self.max_period == self.min_period:
                periods = torch.full(
                    (half_dim,), self.min_period, device=x.device, dtype=torch.float32
                )
            else:
                fraction = torch.linspace(
                    0.0, 1.0, half_dim, device=x.device, dtype=torch.float32
                )
                log_min = math.log(self.min_period)
                log_max = math.log(self.max_period)
                periods = torch.exp(log_min + fraction * (log_max - log_min))
            frequencies = (2.0 * math.pi) / periods
        emb = x_f32[:, None] * frequencies[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


def gripper_prob_to_normalized(prob: torch.Tensor) -> torch.Tensor:
    return 2.0 * prob.float().clamp(0.0, 1.0) - 1.0


def embodiment_slots(existing, keys, max_embodiments):
    mapping = dict(existing or {})
    used_slots = set(mapping.values())
    next_slot = 1
    for key in sorted(keys):
        key_str = str(key)
        if key_str in mapping:
            continue
        while next_slot in used_slots:
            next_slot += 1
        if next_slot >= max_embodiments:
            logger.warning(
                "Embodiment %r exceeds max_embodiments=%d; mapping to fallback slot 0",
                key_str,
                max_embodiments,
            )
            continue
        mapping[key_str] = next_slot
        used_slots.add(next_slot)
        next_slot += 1
    return mapping


class ActionProcessor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dof_config = config.dof_config
        order = getattr(config, "action_dof_order", self.dof_config)
        self.gripper_mode = config.gripper_loss
        self.bce_gripper_indices = bce_gripper_indices(
            self.gripper_mode, {k: self.dof_config[k] for k in order}
        )
        if self.gripper_mode == "bce" and not self.bce_gripper_indices:
            raise ValueError("BCE requires gripper coordinates in task.dof_config")
        self.agent_pos_config = config.agent_pos_config
        state_order = getattr(config, "state_dof_order", self.agent_pos_config)
        mask_proprio_cfg = getattr(config, "mask_gripper_proprio", None)
        mask_gripper_proprio = (
            self.gripper_mode == "bce"
            if mask_proprio_cfg is None
            else bool(mask_proprio_cfg)
        )
        self.bce_state_indices = (
            bce_gripper_indices(
                "bce",
                {key: self.agent_pos_config[key] for key in state_order},
            )
            if mask_gripper_proprio
            else []
        )
        self.action_dim = sum(self.dof_config.values())
        self.propri_dim = sum(self.agent_pos_config.values())

        self.action_hidden_size = config.action_hidden_size
        self.state_hidden_size = config.state_hidden_size
        self.hidden_size = getattr(config, "hidden_size", config.dim_inputs[0])
        self.proj_with_mask = bool(getattr(self.config, "proj_with_mask", True))

        if not getattr(self.config, "use_state_string_representation", False):
            if self.proj_with_mask:
                self.propri_proj = nn.Linear(
                    self.propri_dim * 2, self.state_hidden_size, bias=False
                )
            else:
                self.propri_proj = nn.Linear(
                    self.propri_dim, self.state_hidden_size, bias=False
                )

        if self.bce_gripper_indices and not getattr(config, "legacy_bce_layout", False):
            self.gripper_head = nn.Linear(
                self.action_hidden_size,
                len(self.bce_gripper_indices),
                bias=True,
                dtype=torch.float32,
            )
        else:
            self.gripper_head = None

        self.embodiment_conditioning = bool(
            getattr(self.config, "embodiment_conditioning", False)
        )
        self.max_embodiments = int(getattr(self.config, "max_embodiments", 64))
        raw_emb_map = getattr(self.config, "embodiment_to_idx", None) or {}
        self.embodiment_to_idx: dict[str, int] = {
            str(k): int(v) for k, v in raw_emb_map.items() if int(v) > 0
        }
        if self.embodiment_conditioning:
            self.embodiment_embed = nn.Embedding(
                self.max_embodiments,
                self.action_hidden_size,
                dtype=torch.float32,
            )
            nn.init.zeros_(self.embodiment_embed.weight)
        else:
            self.embodiment_embed = None

        noise_scheduler_config = getattr(config, "noise_scheduler", None) or {}
        self.s = noise_scheduler_config.get("s", 0.999)
        self.time_shift = noise_scheduler_config.get("time_shift", 1.0)
        legacy_10000_cfg = getattr(config, "legacy_10000_scale", None)
        default_legacy_10000 = (
            (not getattr(config, "use_x_pred", False))
            if legacy_10000_cfg is None
            else bool(legacy_10000_cfg)
        )
        ns_legacy_10000 = noise_scheduler_config.get("legacy_10000_scale")
        self.time_embed = SinusoidalPosEmb(
            self.action_hidden_size,
            min_period=noise_scheduler_config.get("min_period", 4e-3),
            max_period=noise_scheduler_config.get("max_period", 4.0),
            legacy_10000_scale=(
                default_legacy_10000
                if ns_legacy_10000 is None
                else bool(ns_legacy_10000)
            ),
        )

        if self.proj_with_mask:
            self.w1 = nn.Linear(
                self.action_dim * 2, self.action_hidden_size, bias=False
            )
        else:
            self.w1 = nn.Linear(self.action_dim, self.action_hidden_size, bias=False)
        self.time_mlp_in = nn.Linear(self.action_hidden_size, self.action_hidden_size)
        self.time_mlp_out = nn.Linear(self.action_hidden_size, self.action_hidden_size)
        self.act_fn = nn.SiLU()

        self.action_proj_back = nn.Linear(
            self.action_hidden_size, self.action_dim, bias=False
        )

    def _register_normalizer_embodiments(self, normalizer_action) -> None:
        delta_map = getattr(normalizer_action, "delta", None)
        if not delta_map:
            return
        self.embodiment_to_idx = embodiment_slots(
            self.embodiment_to_idx, delta_map.keys(), self.max_embodiments
        )
        if self.embodiment_conditioning:
            self.config.embodiment_to_idx = dict(self.embodiment_to_idx)

    def set_normalizer(self, normalizer_action):
        self.normalizer_action = normalizer_action
        self._register_normalizer_embodiments(normalizer_action)

    def resolve_embodiment_indices(
        self, dataset_names, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        if not self.embodiment_to_idx and hasattr(self, "normalizer_action"):
            self._register_normalizer_embodiments(self.normalizer_action)
        if dataset_names is None:
            return torch.zeros((batch_size,), dtype=torch.long, device=device)
        if isinstance(dataset_names, str):
            names = [dataset_names] * batch_size
        else:
            names = [str(n) if n is not None else "" for n in dataset_names]
        indices = []
        for idx in range(batch_size):
            if idx < len(names):
                slot = int(self.embodiment_to_idx.get(names[idx], 0))
                if slot < 0 or slot >= self.max_embodiments:
                    slot = 0
                indices.append(slot)
            else:
                indices.append(0)
        return torch.tensor(indices, dtype=torch.long, device=device)

    def _apply_embodiment_conditioning(
        self,
        action_embed: torch.Tensor,
        adarms_cond: torch.Tensor | None,
        dataset_names,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.embodiment_conditioning or self.embodiment_embed is None:
            return action_embed, adarms_cond
        batch_size = action_embed.shape[0]
        emb_idx = self.resolve_embodiment_indices(
            dataset_names, batch_size, action_embed.device
        )
        with torch.autocast(device_type=action_embed.device.type, enabled=False):
            emb_vec = self.embodiment_embed(emb_idx).float()
        action_embed = action_embed + emb_vec.unsqueeze(1).to(dtype=action_embed.dtype)
        if adarms_cond is not None and adarms_cond.shape[-1] == emb_vec.shape[-1]:
            if adarms_cond.dim() == 3:
                adarms_cond = adarms_cond + emb_vec.unsqueeze(1).to(
                    dtype=adarms_cond.dtype
                )
            else:
                adarms_cond = adarms_cond + emb_vec.to(dtype=adarms_cond.dtype)
        return action_embed, adarms_cond

    def get_inference_times(self, num_steps, device, dtype):
        times = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
        if self.time_shift != 1.0:
            times = (self.time_shift * times) / (1 + (self.time_shift - 1) * times)
        times = times * self.s

        times[-1] = 1.0
        return times

    def proprioception_proj(self, proprioception, dof_mask=None):
        with torch.autocast(device_type=proprioception.device.type, enabled=False):
            proprioception = zero_coordinates(proprioception, self.bce_state_indices)
            proprioception = proprioception.to(
                device=self.propri_proj.weight.device
            ).to(dtype=self.propri_proj.weight.dtype)
            if dof_mask is not None and self.proj_with_mask:
                proprioception = torch.cat(
                    [proprioception, dof_mask.to(proprioception)], dim=-1
                )
            proprio_embed = self.propri_proj(proprioception)
            if self.state_hidden_size < self.hidden_size:
                padding_size = self.hidden_size - self.state_hidden_size
                padding = torch.zeros(
                    (proprio_embed.shape[0], 1, padding_size),
                    device=proprio_embed.device,
                    dtype=proprio_embed.dtype,
                )
                proprio_embed = torch.cat([proprio_embed, padding], dim=-1)
        return proprio_embed

    def predict_gripper_logits(
        self, action_hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        if not self.bce_gripper_indices:
            return None
        features = action_hidden_states[..., : self.action_hidden_size]
        if self.gripper_head is not None:
            with torch.autocast(device_type=features.device.type, enabled=False):
                return self.gripper_head(
                    features.to(self.gripper_head.weight.dtype)
                ).float()
        proj_dtype = self.action_proj_back.weight.dtype
        proj = self.action_proj_back(features.to(dtype=proj_dtype))
        return proj[..., self.bce_gripper_indices].float()

    def step(self, timestep, noisy_action, dof_mask=None, dataset_names=None):
        with torch.autocast(device_type=noisy_action.device.type, enabled=False):
            noisy_action = zero_coordinates(noisy_action, self.bce_gripper_indices)
            if dof_mask is not None and self.proj_with_mask:
                noisy_action = torch.cat(
                    [noisy_action, dof_mask.to(noisy_action)], dim=-1
                )

            noisy_action = noisy_action.to(dtype=self.w1.weight.dtype)
            time_embed = self.time_embed(timestep).to(torch.float32)
            action_embed = self.w1(noisy_action)

            time_embed = time_embed.to(dtype=self.time_mlp_in.weight.dtype)
            time_embed = self.time_mlp_in(time_embed)
            time_embed = self.act_fn(time_embed)
            time_embed = self.time_mlp_out(time_embed)
            time_embed = self.act_fn(time_embed)
            embed, adarms_cond = self._apply_embodiment_conditioning(
                action_embed, time_embed, dataset_names
            )

            if self.action_hidden_size < self.hidden_size:
                padding_size = self.hidden_size - self.action_hidden_size
                padding = torch.zeros(
                    (embed.shape[0], embed.shape[1], padding_size),
                    device=embed.device,
                    dtype=embed.dtype,
                )
                embed = torch.cat([embed, padding], dim=-1)

        return embed, adarms_cond

    def prediction_velocity(self, prediction, current, time):
        prediction = prediction.reshape_as(current)
        if getattr(self.config, "use_x_pred", False):
            time_t = torch.as_tensor(
                time, device=prediction.device, dtype=prediction.dtype
            )
            remaining = torch.where(
                time_t < 1, (1 - time_t).clamp_min(1e-5), torch.ones_like(time_t)
            )
            velocity = (prediction - current) / remaining
        else:
            velocity = prediction
        return zero_coordinates(velocity, self.bce_gripper_indices)

    def decode_final_grippers(self, candidate, prediction, dof_mask):
        indices = self.bce_gripper_indices
        if not indices or prediction is None:
            return candidate
        prob = prediction.float().sigmoid()
        endpoint = gripper_prob_to_normalized(prob).to(dtype=candidate.dtype)
        if dof_mask is not None:
            active = dof_mask[..., indices].bool()
            if active.ndim == 2:
                active = active.unsqueeze(1)
            decoded = torch.where(active, endpoint, candidate[..., indices])
        else:
            decoded = endpoint
        result = candidate.clone()
        result[..., indices] = decoded
        return result
