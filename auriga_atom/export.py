# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Export a standalone model with local processor assets and tensor-only weights."""

import argparse
import inspect
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from .checkpoint import (
    load_processor,
    read_config,
    read_network,
    weight_file,
)
from .model.action import embodiment_slots
from .model.jil import actor_digest, load_judge
from .normalization import load_normalizers


def _architecture(config):
    """Keep constructor parameters. Leave out paths and unrelated checkpoint metadata."""
    params = inspect.signature(type(config)).parameters
    raw = config.to_dict()
    allowed = set(params) | {
        "model_type",
        "dtype",
        "pad_token_id",
        "gripper_loss",
        "legacy_bce_layout",
    }
    return {
        k: v
        for k, v in raw.items()
        if k in allowed and k not in ("text_config", "vision_config", "vla_config")
    }


def _bundle_config(config, selected, keys):
    model = config.model_config
    vla = model.vla_config
    action = _architecture(vla)
    action["noise_scheduler"] = {
        k: v
        for k, v in (vla.noise_scheduler or {}).items()
        if k in ("s", "time_shift", "min_period", "max_period", "legacy_10000_scale")
    }
    if vla.embodiment_conditioning:
        slots = embodiment_slots(vla.embodiment_to_idx or {}, keys, vla.max_embodiments)
        if selected not in slots:
            raise ValueError(f"No embodiment slot for {selected!r}")
        action["embodiment_to_idx"] = {selected: slots[selected]}
    else:
        action["embodiment_to_idx"] = None

    memory = config.memory
    data = {
        k: getattr(config, k)
        for k in (
            "resolution",
            "image_factor",
            "min_pixels",
            "max_pixels",
            "state_bins",
            "padding_side",
            "predict_action_keys",
            "relative_action_frame",
            "pin_gripper_unit_range",
            "clip_gripper",
        )
    }
    data["epilogue_params"] = {
        "long_term_max": memory.capacity,
        "short_term_max": memory.short_term,
        "short_term_stride": memory.stride,
        "l1_overlap_frames": memory.l1_overlap_frames,
        "target_fps": memory.target_fps,
        "include_embodiment_prompt": memory.include_embodiment_prompt,
        "state_string_keep_dims_by_dataset": config.state_keep_dims,
        "state_schema_keys": config.state_schema,
    }
    return {
        **_architecture(model),
        "text_config": _architecture(model.text_config),
        "vision_config": _architecture(model.vision_config),
        "vla_config": action,
        "_attn_implementation": "sdpa",
        "atom_inference": {
            "version": 1,
            "default_norm_key": selected,
            "data_config": data,
            "prompt_data": config.prompt,
            "new_special_tokens": config.new_special_tokens,
        },
    }


def _write_weights(path, output, config, processor):
    model = read_network(config, processor, path)
    save_file(
        {key: value.contiguous() for key, value in model.state_dict().items()}, output
    )


def export_model(checkpoint, output, *, judge_path=None, norm_key=None):
    """Write a new directory without changing the source checkpoint."""
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    config = read_config(checkpoint, norm_key)
    weights = weight_file(config.directory)
    judge = None
    if judge_path is not None:
        judge = load_judge(judge_path, config.model_config, weights)
    action, state, selected = load_normalizers(
        config.directory, config, config.norm_key
    )
    processor = load_processor(config)
    meta = _bundle_config(config, selected, action.delta.keys())

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "model"
        bundle.mkdir()
        (bundle / "model_config.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for name, normalizer in (("action", action), ("propri", state)):
            stats = normalizer.state_dict()
            save_file(
                {f"{k}.{selected}": stats[f"{k}.{selected}"] for k in ("min", "delta")},
                bundle / f"normalizer_{name}.safetensors",
            )
        processor.save_pretrained(bundle / "processor")
        # Reload before committing the output, including the tokenizer's added tokens.
        restored = read_config(bundle)
        tokenizer = load_processor(restored).tokenizer
        if tokenizer.get_vocab() != processor.tokenizer.get_vocab():
            raise ValueError("Token IDs changed during export")
        actor = bundle / "model.safetensors"
        _write_weights(weights, actor, restored, processor)
        if judge is not None:
            # The export keeps only inference tensors, so its file digest changes.
            torch.save(
                {
                    "format": "atom-l2-mc-v1",
                    "config": judge.config,
                    "layer_ids": judge.layer_ids,
                    "state": dict(judge.state_dict()),
                    "model_sha": actor_digest(actor),
                },
                bundle / "judge.pt",
            )
        bundle.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "output", type=Path, help="A new directory for the portable checkpoint"
    )
    parser.add_argument(
        "--norm-key", help="Select the robot's normalization statistics"
    )
    parser.add_argument(
        "--judge", type=Path, help="Export the matching JiL weights as judge.pt"
    )
    args = parser.parse_args(argv)
    print(
        export_model(
            args.checkpoint, args.output, judge_path=args.judge, norm_key=args.norm_key
        )
    )


if __name__ == "__main__":
    main()
