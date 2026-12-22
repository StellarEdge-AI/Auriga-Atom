# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Construct the image sequence, chat prompt and discretized state."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .normalization import bce_gripper_indices, zero_coordinates
from .prompts import task_block

CAMERAS = {
    "head": "face_view",
    "left_wrist": "left_wrist_view",
    "right_wrist": "right_wrist_view",
}
CAMERA_LABELS = {
    "face_view": "front view",
    "left_wrist_view": "left wrist view",
    "right_wrist_view": "right wrist view",
}
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"

_STATE_SCHEMA_LABELS = {
    "follow_left_ee_cartesian_pos": "left_xyz",
    "follow_left_ee_rotation_6D": "left_rotation_6d",
    "follow_left_gripper": "left_gripper",
    "follow_right_ee_cartesian_pos": "right_xyz",
    "follow_right_ee_rotation_6D": "right_rotation_6d",
    "follow_right_gripper": "right_gripper",
    "velocity_decomposed": "base_velocity",
    "height": "height",
    "head_actions": "head_actions",
}


def apply_fixed_zero_state(agent_pos, agent_pos_mask, layout, keys):
    """Zero selected state coordinates before normalization and mark them as present."""
    if not keys:
        return agent_pos, agent_pos_mask
    wanted = [str(key) for key in keys]
    found = set()
    cursor = 0
    for name, dim in layout.items():
        dim = int(dim)
        bare = name
        for prefix in ("follow_", "master_"):
            if bare.startswith(prefix):
                bare = bare[len(prefix) :]
                break
        if name in wanted or bare in wanted:
            agent_pos[..., cursor : cursor + dim] = 0
            agent_pos_mask[..., cursor : cursor + dim] = 1
            found.add(name)
            found.add(bare)
        cursor += dim
    missing = [key for key in wanted if key not in found]
    if missing:
        raise ValueError(
            "fixed_zero_state_keys not in agent_pos_config: "
            f"{missing}; layout={list(layout)}"
        )
    return agent_pos, agent_pos_mask


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Round the requested resolution to a patch grid within the pixel budget."""
    if height < 1 or width < 1:
        return factor, factor
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        scale = math.sqrt(max_pixels / (height * width))
        h_bar = max(factor, round(height * scale / factor) * factor)
        w_bar = max(factor, round(width * scale / factor) * factor)
    if h_bar * w_bar < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, round(height * scale / factor) * factor)
        w_bar = max(factor, round(width * scale / factor) * factor)
    return h_bar, w_bar


def _expand_images(text, grid_thw, merge_size):
    token = "<|image_pad|>"
    parts = text.split(token)
    if len(parts) != len(grid_thw) + 1:
        raise ValueError("The number of image tokens must match the number of images")
    expanded = [parts[0]]
    for grid, part in zip(grid_thw, parts[1:], strict=True):
        expanded.extend((token * int(grid.prod() // merge_size**2), part))
    return "".join(expanded)


def format_embodiment_metadata(
    embodiment: str | None = None,
    control_fps: float | None = None,
) -> str | None:
    """Describe the robot and its control frequency in the prompt."""
    parts = []
    if embodiment is not None and str(embodiment).strip():
        parts.append(f"Embodiment: {str(embodiment).strip()}")
    if control_fps is not None:
        fps = float(control_fps)
        if fps <= 0 or not np.isfinite(fps):
            raise ValueError(
                f"control_fps must be positive and finite, got {control_fps!r}"
            )
        fps_str = (
            f"{int(round(fps))}Hz" if abs(fps - round(fps)) < 1e-6 else f"{fps:g}Hz"
        )
        parts.append(f"Control Frequency: {fps_str}")
    return " | ".join(parts) if parts else None


def _system_prompt(config):
    settings = config.prompt
    if settings.get("system_prompt"):
        return settings["system_prompt"]
    if float(settings.get("use_embodied_system_prompt_ratio") or 0) <= 0:
        return "You are a helpful assistant."
    space = "Rel" if settings.get("use_relative_action") else "Abs"
    cameras = ", ".join(CAMERA_LABELS.values())
    return (
        "You are an embodied vision-language-action model controlling a robot "
        "with language instructions.\n"
        f"Camera Setup: {cameras}\nAction Space: {space} EEF\n"
    )


def action_prompt(config, norm_key, images, global_task, sub_task, atom_task):
    memory = len(images.get("memory", ()))
    recent = len(images.get("recent", ()))
    if memory > config.memory.capacity or recent > config.memory.short_term:
        raise ValueError(
            f"Expected at most {config.memory.capacity} memory and "
            f"{config.memory.short_term} recent images"
        )
    cameras = config.prompt.get("camera_name_mapping") or {}
    views = "".join(
        f" {cameras.get(name) or label}: {IMAGE}"
        for name, label in CAMERA_LABELS.items()
    )
    history = ""
    if memory:
        history += " progress memory:" + "".join(
            f" [M_{i}]: {IMAGE}" for i in range(memory)
        )
    if recent:
        history += " Recent view:" + f" {IMAGE}" * recent
    if history:
        history += " now:"

    tasks = task_block(
        global_task,
        sub_task,
        atom_task,
        horizon=config.action_horizon,
        allow_overlap=bool(config.memory.l1_overlap_frames),
    )
    system = _system_prompt(config)
    if "<|state_schema|>" in system:
        if not config.state_schema:
            raise ValueError("Missing state_schema_keys for system prompt")
        labels = [
            f"{_STATE_SCHEMA_LABELS.get(k, k)}({int(v)})"
            for k, v in config.state_schema.items()
        ]
        system = system.replace("<|state_schema|>", " + ".join(labels))
    if config.memory.include_embodiment_prompt:
        metadata = format_embodiment_metadata(
            norm_key, config.memory.target_fps or 30.0
        )
        if metadata and metadata not in system:
            tasks = metadata + "\n" + tasks
    prefix = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\nObservation:{history}{views}\n{tasks}\n"
        "Predict the next action in robot action.\nProprioception: <|propri|>\n"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    return prefix, "<|action|>" * config.action_horizon


def _state_string(state, mask, bins, key, keep_dims):
    values = state.detach().cpu().numpy()
    finite = np.isfinite(values)
    safe = np.clip(np.where(finite, values, 0.0), -1.0, 1.0)
    indices = np.digitize(safe, bins=np.linspace(-1.0, 1.0, bins + 1)[:-1]) - 1
    valid = mask.cpu().numpy().astype(bool) & finite
    if keep_dims:
        matches = [k for k in keep_dims if k == key or key.startswith(k + "/")]
        if matches:
            keep = keep_dims[max(matches, key=len)]
            if any(d < 0 or d >= len(values) for d in keep):
                raise ValueError(f"Invalid state dimensions for {key}")
            valid &= np.isin(np.arange(len(values)), keep)
    return " ".join(map(str, np.where(valid, indices, -1)))


def resize_image(image, camera, config, device):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError(f"{camera} must be a uint8 NumPy array")
    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) == 0:
        raise ValueError(f"{camera} must have shape [H, W, 3]")
    height, width = image.shape[:2]
    target = config.resolution.get(camera, -1)
    if target != -1:
        if width > height:
            width, height = target, int(target * height / width)
        else:
            width, height = int(target * width / height), target
    sizes = dict(
        factor=config.image_factor,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )
    h, w = smart_resize(height, width, **sizes)
    array = np.require(image, requirements=["C", "W"])
    tensor = torch.from_numpy(array).to(device, non_blocking=True)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).float()
    tensor = F.interpolate(
        tensor, size=(h, w), mode="bicubic", align_corners=False, antialias=True
    )
    pixels = tensor.round_().clamp_(0, 255).to(torch.uint8)
    return Image.fromarray(
        pixels.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy()
    )


def observation_images(images, config, device):
    missing = CAMERAS.keys() - images.keys()
    if missing:
        raise ValueError(f"Missing camera images: {sorted(missing)}")
    history = [
        resize_image(frame, "face_view", config, device)
        for group in ("memory", "recent")
        for frame in images.get(group, ())
    ]
    current = [
        resize_image(images[key], camera, config, device)
        for key, camera in CAMERAS.items()
    ]
    return history + current


def action_mask(config):
    disabled = {"head_actions", "height", "velocity_decomposed", "action_padding"}
    active = [
        key not in disabled
        for key, width in config.dof_config.items()
        for _ in range(width)
    ]
    return torch.tensor(active, dtype=torch.float64).repeat(1, config.action_horizon, 1)


def model_inputs(
    images,
    state,
    prefix,
    suffix,
    *,
    processor,
    normalizer,
    norm_key,
    config,
    device,
):
    raw = torch.as_tensor(state, dtype=torch.float32, device="cpu")
    width = sum(config.agent_pos_config.values())
    if raw.shape != (width,) or not torch.isfinite(raw).all():
        raise ValueError(f"state must be a vector of {width} finite values")
    raw = raw.detach().clone().reshape(1, 1, width)
    mask = torch.ones_like(raw, dtype=torch.float64)
    raw, mask = apply_fixed_zero_state(
        raw, mask, config.agent_pos_config, config.prompt.get("fixed_zero_state_keys")
    )
    vla = config.model_config.vla_config
    hidden = bce_gripper_indices(vla.gripper_loss, config.agent_pos_config)
    normalized = zero_coordinates(normalizer.normalize_data(raw, [norm_key]), hidden)
    prompt_mask = zero_coordinates(mask, hidden)

    views = observation_images(images, config, device)
    vision = processor.image_processor(images=views, return_tensors="pt")
    prefix = _expand_images(
        prefix, vision["image_grid_thw"], processor.image_processor.merge_size
    )
    if vla.use_state_string_representation:
        text = _state_string(
            normalized[0, 0],
            prompt_mask[0, 0],
            config.state_bins,
            norm_key,
            config.state_keep_dims,
        )
        prefix = prefix.replace("<|propri|>", text)
    tokens = processor.tokenizer(
        [prefix + suffix],
        return_tensors="pt",
        padding=True,
        padding_side=config.padding_side,
        truncation=False,
    )
    inputs = {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
        "image_grid_thw": vision["image_grid_thw"],
        "pixel_values": vision["pixel_values"],
        "proprioception": normalized,
        "agent_pos_mask": mask,
        "dof_mask": action_mask(config),
    }
    return {k: v.to(device) for k, v in inputs.items()} | {"dataset_names": [norm_key]}
