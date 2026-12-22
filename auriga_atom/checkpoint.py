# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Read a portable Auriga Atom bundle or an original checkpoint on disk."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file
from transformers import AutoProcessor

from .model.configuration import Qwen3_5Config
from .model.modeling import AurigaAtomModel
from .normalization import load_normalizers


@dataclass(frozen=True)
class MemoryConfig:
    capacity: int = 10
    short_term: int = 15
    stride: int = 4
    l1_overlap_frames: int = 0
    target_fps: float | None = None
    include_embodiment_prompt: bool = False

    @classmethod
    def from_checkpoint(cls, params):
        return cls(
            capacity=int(params.get("long_term_max", 10)),
            short_term=int(params.get("short_term_max", 15)),
            stride=int(params.get("short_term_stride", 4)),
            l1_overlap_frames=int(params.get("l1_overlap_frames", 0)),
            target_fps=params.get("target_fps"),
            include_embodiment_prompt=bool(
                params.get("include_embodiment_prompt", False)
            ),
        )


@dataclass
class InferenceConfig:
    directory: Path
    portable: bool
    processor_path: Path
    model_config: Qwen3_5Config
    memory: MemoryConfig
    norm_key: str
    new_special_tokens: list[str]
    resolution: dict[str, int]
    image_factor: int
    min_pixels: int
    max_pixels: int
    state_bins: int
    padding_side: str
    predict_action_keys: list[str]
    relative_action_frame: str
    pin_gripper_unit_range: bool
    clip_gripper: bool
    use_checkpoint_stats: bool
    prompt: dict
    state_keep_dims: dict[str, list[int]]
    state_schema: dict[str, int]
    num_inference_timesteps: int = 10

    @property
    def dof_config(self):
        return self.model_config.vla_config.dof_config

    @property
    def agent_pos_config(self):
        return self.model_config.vla_config.agent_pos_config

    @property
    def action_horizon(self):
        return self.model_config.vla_config.action_horizon_flow

    @property
    def action_dim(self):
        return sum(self.dof_config.values())


def _read_original(root: Path):
    path = next(
        (p for p in (root / "config.yml", root / "config.yaml") if p.is_file()), None
    )
    if path is None:
        raise FileNotFoundError(f"Expected model_config.json or config.yml in {root}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    task, data, model = cfg["task"], cfg["data"], cfg["model"]
    raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    vla = raw["vla_config"]
    effective = data.get("dataset_config_effective") or {}
    dataset = effective.get("dataset") or effective
    processors = dataset.get("processors") or {}
    vision = processors.get("vision") or {}
    params = vision.get("params") or {}
    action = (processors.get("action") or {}).get("params") or {}
    epilogue = processors.get("epilogue") or {}
    if epilogue.get("type") != "atom_memory":
        raise ValueError(
            "Expected an Atom Memory checkpoint with embedded processor settings"
        )
    memory = epilogue.get("params") or {}
    window = dataset.get("window") or {}
    text = (processors.get("text") or {}).get("params") or {}
    for key in ("dof_config", "agent_pos_config"):
        vla[key] = task[key]
    vla["action_horizon_flow"] = int(
        window.get("action_horizon")
        or data.get("action_horizon_flow")
        or task.get("action_horizon_flow")
        or 32
    )
    vla["use_state_string_representation"] = memory.get(
        "use_state_string_representation",
        data.get(
            "use_state_string_representation",
            task.get("use_state_string_representation", False),
        ),
    )
    for key in ("use_x_pred", "embodiment_conditioning", "max_embodiments"):
        if model.get(key) is not None:
            vla[key] = model[key]
    for key in (
        "embodiment_to_idx",
        "mask_gripper_proprio",
        "legacy_10000_scale",
    ):
        if cfg.get(key) is not None:
            vla[key] = cfg[key]
    vla["gripper_loss"] = task.get("gripper_loss") or "mse"
    bce = vla["gripper_loss"] == "bce"
    vla["legacy_bce_layout"] = (
        bce and not vla.get("use_x_pred") and cfg.get("legacy_bce_layout", True)
    )
    norm = data.get("normalizer_config") or {}
    pin = data.get("pin_gripper_unit_range")
    if pin is None:
        pin = norm.get("pin_gripper_unit_range")
    prompt = {
        k: data[k]
        for k in (
            "system_prompt",
            "camera_name_mapping",
            "fixed_zero_state_keys",
            "use_embodied_system_prompt_ratio",
        )
        if data.get(k) is not None
    }
    prompt["use_relative_action"] = text.get(
        "use_relative_action", data.get("use_relative_action", False)
    )
    if text.get("use_embodied_prompt_ratio") is not None:
        prompt["use_embodied_system_prompt_ratio"] = text["use_embodied_prompt_ratio"]
    settings = {
        "resolution": params.get("resolution") or data.get("resolution") or {},
        "image_factor": params.get("image_factor", 32),
        "min_pixels": params.get("min_pixels", 4096),
        "max_pixels": params.get("max_pixels", 16777216),
        "padding_side": memory.get("padding_side", data.get("padding_side", "left")),
        "state_bins": memory.get("state_bins", data.get("state_bins", 256)),
        "predict_action_keys": list(
            action.get("predict_action_keys")
            or data.get("predict_action_keys")
            or vla["dof_config"]
        ),
        "relative_action_frame": action.get(
            "relative_action_frame", data.get("relative_action_frame", "base")
        ),
        "pin_gripper_unit_range": bce if pin is None else bool(pin),
        "clip_gripper": bce or bool(data.get("pin_gripper_unit_range")),
        "use_checkpoint_stats": bool(
            norm.get("registry_csv") or data.get("registry_csv")
        ),
        "epilogue_params": memory,
    }
    meta = {
        "data_config": settings,
        "new_special_tokens": model.get("new_special_tokens"),
        "prompt_data": prompt,
        "default_norm_key": "ex_normal",
    }
    processor = (
        root if (root / "tokenizer_config.json").is_file() else root / "processor"
    )
    return raw, meta, processor


def read_config(directory, norm_key=None, *, num_inference_timesteps=10):
    root = Path(directory).expanduser().absolute()
    config_path = root / "model_config.json"
    portable = config_path.is_file()
    if portable:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        meta = raw.pop("atom_inference", {})
        if meta.get("version") != 1:
            raise ValueError(f"Unsupported Atom bundle in {config_path}")
        processor = root / "processor"
    else:
        raw, meta, processor = _read_original(root)
    if raw.get("model_type") != "qwen3_5":
        raise ValueError("Auriga Atom requires a Qwen3.5 checkpoint")

    model_config = Qwen3_5Config(**raw)
    vla = model_config.vla_config
    vla.action_dof_order = list(vla.dof_config)
    vla.state_dof_order = list(vla.agent_pos_config)
    if (
        not (
            vla.use_mot and vla.mlp_moe and vla.norm_moe and vla.use_flow_action_expert
        )
        or vla.causal_action_attention_mask
        or vla.action_linear_attention
    ):
        raise ValueError(
            "Expected the two-expert Atom architecture with bidirectional flow actions"
        )
    model_config._attn_implementation = "sdpa"
    model_config.vision_config._attn_implementation = "sdpa"

    data = meta["data_config"]
    frame = data.get("relative_action_frame") or (
        data.get("action_processor_params") or {}
    ).get("relative_action_frame", "base")
    if frame not in ("base", "body"):
        raise ValueError(f"Unknown action coordinate frame {frame!r}")
    if num_inference_timesteps < 1:
        raise ValueError("num_inference_timesteps must be positive")
    return InferenceConfig(
        directory=root,
        portable=portable,
        processor_path=processor,
        model_config=model_config,
        memory=MemoryConfig.from_checkpoint(data["epilogue_params"]),
        norm_key=norm_key or meta["default_norm_key"],
        new_special_tokens=meta.get("new_special_tokens") or [],
        resolution=data["resolution"],
        image_factor=data["image_factor"],
        min_pixels=data["min_pixels"],
        max_pixels=data["max_pixels"],
        state_bins=data["state_bins"],
        padding_side=data["padding_side"],
        predict_action_keys=data["predict_action_keys"],
        relative_action_frame=frame,
        pin_gripper_unit_range=data.get(
            "pin_gripper_unit_range", vla.gripper_loss == "bce"
        ),
        clip_gripper=data.get("clip_gripper", vla.gripper_loss == "bce"),
        use_checkpoint_stats=data.get("use_checkpoint_stats", True),
        prompt=meta.get("prompt_data") or {},
        state_keep_dims=data["epilogue_params"].get(
            "state_string_keep_dims_by_dataset", {}
        ),
        state_schema=data["epilogue_params"].get("state_schema_keys", {}),
        num_inference_timesteps=num_inference_timesteps,
    )


def load_processor(config):
    processor = AutoProcessor.from_pretrained(
        config.processor_path,
        use_fast=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    if type(processor).__name__ != "Qwen3VLProcessor":
        raise TypeError(f"Expected Qwen3VLProcessor, got {type(processor).__name__}")
    processor.tokenizer.padding_side = "left"
    processor.tokenizer.add_tokens(
        ["<|propri|>", "<|action|>", *config.new_special_tokens]
    )
    return processor


def weight_file(directory: Path) -> Path:
    path = directory / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Missing action weights: {path}")
    return path


def read_network(config, processor, path):
    """Attach the checkpoint tensors without allocating a second copy of the model."""
    weights = load_file(path, device="cpu")
    embedding = weights.get("model.language_model.embed_tokens.weight")
    if (
        embedding is None
        or embedding.ndim != 2
        or len(embedding) < len(processor.tokenizer)
    ):
        raise ValueError(f"Missing or incomplete token embeddings in {path}")
    config.model_config.text_config.vocab_size = len(embedding)
    with torch.device("meta"):
        model = AurigaAtomModel(config.model_config, processor)

    result = model.load_state_dict(weights, strict=False, assign=True)
    unexpected = [
        key
        for key in result.unexpected_keys
        if key != "lm_head.weight"
        and ".normalizer_" not in key
        and not key.startswith("mtp.")
    ]
    if result.missing_keys or unexpected:
        raise RuntimeError(
            f"Incompatible weights in {path}. Missing {result.missing_keys[:5]}, unexpected {unexpected[:5]}"
        )
    return model


def load_network(config, device):
    path = weight_file(config.directory)
    action, state, key = load_normalizers(config.directory, config, config.norm_key)
    processor = load_processor(config)
    model = read_network(config, processor, path)
    model.action_preprocessor.set_normalizer(action)
    model.requires_grad_(False).eval()
    model.to_bfloat16_for_selected_params()
    model.to(device)
    return model, processor, state, key
