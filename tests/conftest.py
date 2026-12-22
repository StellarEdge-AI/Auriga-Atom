"""Small two-expert checkpoint for offline inference tests."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessorFast,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from auriga_atom.checkpoint import read_config
from auriga_atom.model.modeling import AurigaAtomModel


def layout(prefix, relative=False):
    fields = {}
    suffix = "_relative" if relative else ""
    for side in ("left", "right"):
        fields[f"{prefix}_{side}_ee_cartesian_pos{suffix}"] = 3
        fields[f"{prefix}_{side}_ee_rotation_6D{suffix}"] = 6
        fields[f"{prefix}_{side}_gripper"] = 1
    if relative:
        fields["action_padding"] = 6
    return fields


def architecture():
    return {
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "image_token_id": 6,
        "video_token_id": 7,
        "vision_start_token_id": 4,
        "vision_end_token_id": 5,
        "pad_token_id": 1,
        "_attn_implementation": "sdpa",
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
        "text_config": {
            "vocab_size": 32,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "pad_token_id": 1,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [3, 3, 2],
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 1.0,
            },
        },
        "vla_config": {
            "action_hidden_size": 32,
            "state_hidden_size": 64,
            "dim_inputs": [64, 32],
            "action_mlp_intermediate_size": 64,
            "adarms_cond_dim": 32,
            "norm_moe": True,
            "mlp_moe": True,
            "use_mot": True,
            "use_adarms": True,
            "action_linear_attention": False,
            "causal_action_attention_mask": False,
            "noise_scheduler": {"s": 0.999},
        },
    }


def small_processor():
    tokens = [
        "<unk>",
        "<pad>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|action|>",
        "<|propri|>",
    ]
    backend = Tokenizer(
        models.WordLevel({s: i for i, s in enumerate(tokens)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token=tokens[0], pad_token=tokens[1]
    )
    tokenizer.add_special_tokens({"additional_special_tokens": tokens[2:]})
    config = dict(
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 1024, "longest_edge": 4096},
    )
    return Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessorFast(**config),
        video_processor=Qwen3VLVideoProcessor(**config),
        tokenizer=tokenizer,
    )


def write_checkpoint(root: Path, *, gripper="mse"):
    root.mkdir(exist_ok=True)
    metadata = {
        "task": {
            "dof_config": layout("master", relative=True),
            "agent_pos_config": layout("follow"),
            "gripper_loss": gripper,
            "action_horizon_flow": 32,
        },
        "model": {"new_special_tokens": ["<|R_0|>"]},
        "data": {
            "dataset_config_effective": {
                "dataset": {
                    "window": {"action_horizon": 4},
                    "processors": {
                        "vision": {
                            "type": "qwen3_5",
                            "params": {
                                "resolution": {
                                    key: 64
                                    for key in (
                                        "face_view",
                                        "left_wrist_view",
                                        "right_wrist_view",
                                    )
                                },
                                "image_factor": 32,
                                "min_pixels": 1024,
                                "max_pixels": 4096,
                            },
                        },
                        "action": {"params": {"relative_action_frame": "body"}},
                        "epilogue": {
                            "type": "atom_memory",
                            "params": {
                                "state_bins": 255,
                                "padding_side": "right",
                                "use_state_string_representation": True,
                                "long_term_max": 2,
                                "short_term_max": 3,
                                "short_term_stride": 4,
                            },
                        },
                    },
                }
            }
        },
    }
    (root / "config.yml").write_text(yaml.safe_dump(metadata, sort_keys=False))
    (root / "config.json").write_text(json.dumps(architecture()))
    for name, width in (("action", 26), ("propri", 20)):
        stats = {
            "min.ex_normal": -torch.ones(width),
            "delta.ex_normal": 2 * torch.ones(width),
        }
        save_file(stats, root / f"normalizer_{name}.safetensors")
    processor = small_processor()
    processor.save_pretrained(root)
    config = read_config(root, num_inference_timesteps=3)
    model = AurigaAtomModel(config.model_config, processor)
    rng = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for _, param in sorted(model.named_parameters()):
            param.copy_(torch.randn(param.shape, generator=rng) * 0.08)
    save_file(model.state_dict(), root / "model.safetensors")
    return root


@pytest.fixture(scope="session", autouse=True)
def cpu():
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        yield


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    return write_checkpoint(tmp_path_factory.mktemp("atom"))


@pytest.fixture
def images():
    rng = np.random.default_rng(42)
    return {
        key: rng.integers(256, size=(32, 64, 3), dtype=np.uint8)
        for key in ("head", "left_wrist", "right_wrist")
    }


@pytest.fixture
def state():
    left = [0.2, -0.3, 0.5, 1, 0, 0, 0, 1, 0, 0.25]
    right = [-0.1, 0.2, 0.4, 0, -1, 0, 0, 0, 1, 0.75]
    return np.array(left + right, dtype=np.float32)
