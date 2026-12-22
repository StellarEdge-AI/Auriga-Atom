# Copyright (c) 2026 StellarEdge AI Technical Team
# Adapted from Auriga for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Read the final action pass and estimate L2 success with Auriga's MC Judge."""

import hashlib
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class LowRank(nn.Module):
    def __init__(self, src, dst, rank):
        super().__init__()
        self.down = nn.Linear(src, rank, bias=False)
        self.up = nn.Linear(rank, dst, bias=False)

    def forward(self, x):
        return self.up(self.down(x))


def _linear(layer, x):
    # Reuse the frozen action expert in FP32 without a separate expert file.
    bias = None if layer.bias is None else layer.bias.float()
    return F.linear(x, layer.weight.float(), bias)


def _modulate(norm, x, condition):
    scale, shift, gate = _linear(norm.dense, condition).chunk(3, dim=-1)
    unit = F.rms_norm(x, (x.shape[-1],), eps=norm.eps)
    return unit * (1 + scale) + shift, gate


class MCJudge(nn.Module):
    """One private token reads the full-attention layers of the action expert."""

    def __init__(self, model_config, *, action_shape, rank=16, alpha=32.0):
        super().__init__()
        text, action = model_config.text_config, model_config.vla_config
        if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("JiL rank and alpha must be positive")
        expected = [action.action_horizon_flow, sum(action.dof_config.values())]
        if list(action_shape) != expected:
            raise ValueError(f"JiL action shape must match the actor's {expected}")
        if action.gripper_loss != "mse":
            raise ValueError("JiL requires an actor with MSE gripper prediction")
        self.config = dict(rank=rank, alpha=alpha, action_shape=expected)
        self.scale = alpha / rank
        self.layer_ids = [
            i for i, kind in enumerate(text.layer_types) if kind == "full_attention"
        ]
        if not self.layer_ids:
            raise ValueError("JiL requires full-attention layers")
        width = action.dim_inputs[1]
        q = text.num_attention_heads * text.head_dim
        kv = text.num_key_value_heads * text.head_dim
        ffn = action.action_mlp_intermediate_size
        self.j0 = nn.Parameter(torch.empty(1, width))
        self.adapters = nn.ModuleList(
            nn.ModuleDict(
                {
                    "q": LowRank(width, 2 * q, rank),
                    "k": LowRank(width, kv, rank),
                    "v": LowRank(width, kv, rank),
                    "out": LowRank(q, width, rank),
                    "gate_up": LowRank(width, 2 * ffn, rank),
                    "down": LowRank(ffn, width, rank),
                }
            )
            for _ in self.layer_ids
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU()
        )
        self.readout = nn.Sequential(
            nn.Linear(width + math.prod(expected) + 1, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def _block(self, layer, adapters, x, condition, keys, values):
        def project(name, projection, h):
            return _linear(projection, h) + self.scale * adapters[name](h)

        attn = layer.self_attn
        dim = attn.head_dim
        h, residual = _modulate(layer.input_layernorm_action, x, condition)
        q, gate = project("q", attn.q_proj_action, h).reshape(-1, 2 * dim).chunk(2, -1)
        qn, kn = attn.q_norm_action, attn.k_norm_action
        q = F.rms_norm(q, (dim,), 1 + qn.weight.float(), qn.eps)
        k = project("k", attn.k_proj_action, h).reshape(-1, 1, dim)
        k = F.rms_norm(k, (dim,), 1 + kn.weight.float(), kn.eps)
        v = project("v", attn.v_proj_action, h).reshape_as(k)
        # Native keys already have RoPE. The Judge's own query and key do not.
        k = torch.cat((keys.to(k), k), dim=1)
        v = torch.cat((values.to(v), v), dim=1)
        groups = q.shape[0] // k.shape[0]
        attended = F.scaled_dot_product_attention(
            q.reshape(k.shape[0], groups, dim), k, v
        )
        attended = attended.reshape_as(gate) * gate.sigmoid()
        x = x + residual * project("out", attn.o_proj_action, attended.reshape(1, -1))

        h, residual = _modulate(layer.post_attention_layernorm_action, x, condition)
        mlp = layer.mlp_action_expert
        gate, up = project("gate_up", mlp.gate_up_proj, h).chunk(2, -1)
        return x + residual * project("down", mlp.down_proj, F.silu(gate) * up)

    @torch.no_grad()
    def forward(self, layers, kv, condition, valid, candidate, remaining_steps):
        if list(kv) != self.layer_ids:
            raise RuntimeError("JiL needs each full-attention layer exactly once")
        if list(candidate.shape) != [1, *self.config["action_shape"]]:
            raise ValueError("JiL expects one normalized action chunk")
        if condition.numel() != condition.shape[-1]:
            raise ValueError("JiL requires a single timestep condition")
        if type(remaining_steps) is not int or remaining_steps < 1:
            raise ValueError("remaining_steps must be a positive integer")

        with torch.autocast(self.j0.device.type, enabled=False):
            x = self.j0
            condition = condition.to(x).reshape(1, -1)
            visible = valid[0].bool()
            for index, adapters in zip(self.layer_ids, self.adapters, strict=True):
                key, value = kv[index]
                x = self._block(
                    layers[index],
                    adapters,
                    x,
                    condition,
                    key[0, :, visible],
                    value[0, :, visible],
                )
            features = torch.cat(
                (
                    self.head(x),
                    candidate.to(x).reshape(1, -1),
                    x.new_tensor([[math.log1p(remaining_steps)]]),
                ),
                dim=-1,
            )
            logit = self.readout(features).reshape(())
            if not torch.isfinite(logit):
                raise FloatingPointError("Non-finite JiL confidence logit")
            return logit.sigmoid()


def actor_digest(weights: Path) -> str:
    with weights.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _original_actor_digest(path: Path, blob: dict) -> str:
    """Resolve the actor recorded alongside an original MC Judge."""
    manifest = path.with_name("run.json")
    try:
        run = json.loads(manifest.read_text(encoding="utf-8"))
        atom = run["atom"]
        policy = atom["policy_id"]
        expert = run["expert_sha256"]
        digest = atom["checkpoint_sha256"]
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("An original JiL Judge needs its matching run.json") from exc
    if (
        blob.get("refiner") is not False
        or not isinstance(policy, str)
        or not policy.strip()
        or blob.get("policy_id") != policy
        or not isinstance(expert, str)
        or not re.fullmatch(r"[0-9a-f]{64}", expert)
        or blob.get("expert_sha256") != expert
    ):
        raise ValueError(
            "JiL Judge does not match the base policy and expert in run.json"
        )
    return digest


def load_judge(path, model_config, actor_weights: Path) -> MCJudge:
    """Load an Auriga L2 MC checkpoint or its portable, actor-bound export."""
    path = Path(path).expanduser()
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or blob.get("format") != "atom-l2-mc-v1":
        raise ValueError("Expected an Auriga L2 MC Judge checkpoint")
    if not isinstance(blob.get("config"), dict) or not isinstance(
        blob.get("state"), dict
    ):
        raise ValueError("JiL checkpoint needs config and state")
    if "model_sha" in blob:
        if set(blob) != {"format", "config", "state", "layer_ids", "model_sha"}:
            raise ValueError("Unexpected fields in portable JiL Judge")
        digest = blob["model_sha"]
    else:
        digest = _original_actor_digest(path, blob)
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid JiL action model SHA-256")
    if digest != actor_digest(actor_weights):
        raise ValueError(
            "JiL checkpoint belongs to a different actor (SHA-256 mismatch)"
        )

    # Meta initialization leaves the random stream for flow sampling untouched.
    with torch.device("meta"):
        judge = MCJudge(model_config, **blob["config"])
    if blob.get("layer_ids") != judge.layer_ids:
        raise ValueError("JiL layer indices do not match the action model")
    judge.load_state_dict(blob["state"], strict=True, assign=True)
    return judge.float().eval().requires_grad_(False)


class LastDenoise:
    """Collect post-RoPE keys and values only on the last Euler evaluation."""

    def __init__(self, decoder, judge, steps, valid):
        self.decoder = decoder
        self.judge = judge
        self.remaining = steps
        self.valid = valid
        self.kv = {}
        self.condition = None

    def _capture(self, index, key, value):
        if (
            index in self.kv
            or key.shape != value.shape
            or key.shape[2] != self.valid.shape[1]
        ):
            raise RuntimeError(f"Invalid JiL K/V at layer {index}")
        self.kv[index] = (key.detach(), value.detach())

    def __call__(self, **kwargs):
        self.remaining -= 1
        if self.remaining == 0:
            self.condition = kwargs["adarms_conds"].detach()
            kwargs["jil_capture"] = self._capture
        return self.decoder(**kwargs)

    def probability(self, candidate, remaining_steps):
        if self.remaining != 0 or self.condition is None:
            raise RuntimeError("Unexpected number of JiL denoising evaluations")
        try:
            return self.judge(
                self.decoder.layers,
                self.kv,
                self.condition,
                self.valid,
                candidate,
                remaining_steps,
            )
        finally:
            self.kv.clear()
            self.condition = None
