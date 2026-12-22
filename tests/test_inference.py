"""Regression cases for the cached decoder, recorded from commit 9a7cbcb."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import write_checkpoint
from safetensors.torch import load_file, save_file

from auriga_atom import load_model
from auriga_atom.checkpoint import read_config
from auriga_atom.export import export_model
from auriga_atom.processing import action_prompt

EXPECTED = json.loads(Path(__file__).with_name("reference.json").read_text())


TASKS = {
    "global_task": "Place the block in the box.",
    "sub_task": "Pick up the block.",
    "atom_task": {"left": "Close the gripper.", "right": None},
}


@pytest.mark.parametrize("kind", ["base", "bce"])
def test_reference_predictions(tmp_path, checkpoint, images, state, kind):
    if kind == "bce":
        checkpoint = write_checkpoint(tmp_path, gripper="bce")
    model = load_model(checkpoint, device="cpu")
    prefix, suffix = action_prompt(
        model.config, model.norm_key, images, TASKS["global_task"], None, None
    )
    inputs = model._inputs(images, state, prefix, suffix)
    noise = torch.linspace(-1, 1, 104).reshape(1, 4, 26)
    for steps in (1, 3, 10):
        model.config.num_inference_timesteps = steps
        result = model._sample(inputs, noise)
        expected = torch.tensor(EXPECTED[f"{kind}-{steps}"]).unsqueeze(0)
        torch.testing.assert_close(
            result["predict_action_norm"], expected, rtol=0, atol=0
        )
        physical = ((expected + 1) / 2) * 2 - 1
        physical[..., 20:] = 0
        if kind == "bce":
            physical[..., [9, 19]] = (expected[..., [9, 19]] + 1) / 2
        torch.testing.assert_close(result["predict_action"], physical, rtol=0, atol=0)


def test_export_and_reload(checkpoint, tmp_path, images, state):
    target = tmp_path / "export"
    export_model(checkpoint, target, norm_key="ex_normal")
    assert set(p.name for p in target.iterdir()) == {
        "processor",
        "model_config.json",
        "model.safetensors",
        "normalizer_propri.safetensors",
        "normalizer_action.safetensors",
    }
    text = (target / "model_config.json").read_text()
    assert str(checkpoint) not in text and "processor_path" not in text
    assert read_config(target).norm_key == "ex_normal"
    with pytest.raises(FileExistsError):
        export_model(checkpoint, target)

    def evaluate(path):
        model = load_model(path, device="cpu")
        torch.manual_seed(12)
        return model.predict_action(images, state, **TASKS)

    before, after = evaluate(checkpoint), evaluate(target)
    assert before.shape == (4, 26) and before.dtype == torch.float32
    assert not before.requires_grad and before.isfinite().all()
    assert before[:, :20].any() and not before[:, 20:].any()
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_predict_action(checkpoint, images, state):
    model = load_model(checkpoint, device="cpu")
    images["memory"] = [images["head"]]
    images["recent"] = [images["head"], images["head"]]
    original = state.copy()
    prefix, suffix = action_prompt(model.config, model.norm_key, images, **TASKS)
    inputs = model._inputs(images, state, prefix, suffix)
    torch.manual_seed(13)
    expected = model._sample(inputs)["predict_action"][0]
    torch.manual_seed(13)
    actual = model.predict_action(images, torch.from_numpy(state), **TASKS)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    np.testing.assert_array_equal(state, original)


def test_reject_invalid_observations(checkpoint, images, state):
    model = load_model(checkpoint, device="cpu")
    for invalid in [state[:-1], state[None], np.full(20, np.nan)]:
        with pytest.raises(ValueError, match="20 finite values"):
            model.predict_action(images, invalid, **TASKS)
    with pytest.raises(ValueError, match="Missing camera"):
        model.predict_action({}, state, **TASKS)
    with pytest.raises(ValueError, match="uint8"):
        model.predict_action({**images, "head": state}, state, **TASKS)
    with pytest.raises(ValueError, match="shape"):
        model.predict_action(
            {**images, "head": images["head"][:, :, 0]}, state, **TASKS
        )
    with pytest.raises(ValueError, match="at most"):
        model.predict_action({**images, "recent": [images["head"]] * 4}, state, **TASKS)
    with pytest.raises(ValueError, match="at least one"):
        model.predict_action(images, state)


def test_reject_incomplete_checkpoint(tmp_path):
    root = write_checkpoint(tmp_path)
    path = root / "model.safetensors"
    weights = load_file(path)
    del weights["model.action_processor.w1.weight"]
    path.unlink()
    save_file(weights, path)
    with pytest.raises(RuntimeError, match="w1.weight"):
        load_model(root, device="cpu")


def test_load_only_action_parameters(tmp_path):
    root = write_checkpoint(tmp_path)
    path = root / "model.safetensors"
    weights = load_file(path)
    embedding = weights["model.language_model.embed_tokens.weight"]
    weights["lm_head.weight"] = embedding.clone()
    path.unlink()
    save_file(weights, path)
    model = load_model(root, device="cpu").model
    assert all(
        p.device.type == "cpu" and not p.requires_grad for p in model.parameters()
    )
    assert all(buffer.device.type == "cpu" for buffer in model.buffers())
    assert "lm_head.weight" not in model.state_dict()
    torch.testing.assert_close(
        model.model.get_input_embeddings().weight,
        embedding.bfloat16(),
        rtol=0,
        atol=0,
    )


def test_sdpa_for_images_and_actions(checkpoint, images, state, monkeypatch):
    model = load_model(checkpoint, device="cpu")
    attention = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def record(query, key, value, **options):
        calls.append((query.size(2), key.size(2), options.get("attn_mask") is not None))
        return attention(query, key, value, **options)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    model.predict_action(images, state, **TASKS)
    assert sum(not masked for _, _, masked in calls) == len(images)
    assert any(q == k and masked for q, k, masked in calls)
    assert any(q == 4 and k > q and masked for q, k, masked in calls)


def test_bundle_requires_its_own_safetensors(checkpoint, tmp_path):
    bundle = export_model(checkpoint, tmp_path / "bundle")
    (bundle / "old.bin").write_bytes(b"unused")
    (bundle / "norm_stats.json").write_text("{}")
    load_model(bundle, device="cpu")
    stats = bundle / "normalizer_propri.safetensors"
    stats.rename(stats.with_suffix(".pth"))
    with pytest.raises(FileNotFoundError, match="normalizer_propri.safetensors"):
        load_model(bundle, device="cpu")
    (bundle / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        load_model(bundle, device="cpu")
