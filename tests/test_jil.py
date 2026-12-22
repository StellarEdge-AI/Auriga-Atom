"""JiL reads the last denoising step without changing the action path."""

import json
import shutil
from pathlib import Path

import pytest
import torch

from auriga_atom import load_model
from auriga_atom.checkpoint import read_config, weight_file
from auriga_atom.export import export_model
from auriga_atom.model.jil import MCJudge, actor_digest, load_judge

TASKS = {
    "global_task": "Stack three blocks.",
    "sub_task": "Move the purple block to the center.",
    "atom_task": {"left": None, "right": "Grasp the purple block."},
}


def write_judge(checkpoint, path):
    config = read_config(checkpoint)
    judge = MCJudge(
        config.model_config, action_shape=[config.action_horizon, config.action_dim]
    )
    generator = torch.Generator().manual_seed(11)
    for param in judge.parameters():
        torch.nn.init.normal_(param, std=0.15, generator=generator)
    torch.save(
        {
            "format": "atom-l2-mc-v1",
            "config": judge.config,
            "state": judge.state_dict(),
            "layer_ids": judge.layer_ids,
            "model_sha": actor_digest(weight_file(checkpoint)),
        },
        path,
    )
    return path


def original_judge(checkpoint, directory):
    path = write_judge(checkpoint, directory / "best.pt")
    blob = torch.load(path, weights_only=True)
    run = {
        "atom": {
            "policy_id": "test-policy",
            "checkpoint_sha256": blob.pop("model_sha"),
        },
        "expert_sha256": "a" * 64,
    }
    (directory / "run.json").write_text(json.dumps(run))
    blob.update(
        policy_id=run["atom"]["policy_id"],
        expert_sha256=run["expert_sha256"],
        refiner=False,
    )
    torch.save(blob, path)
    return path


@pytest.mark.parametrize("steps", [1, 3, 10])
def test_read_only_confidence(checkpoint, tmp_path, images, state, steps):
    path = write_judge(checkpoint, tmp_path / "judge.pt")
    plain = load_model(checkpoint, device="cpu")
    scored = load_model(checkpoint, device="cpu", judge_path=path)
    calls = []

    def trace(module, args, kwargs):
        calls.append(kwargs.get("jil_capture") is not None)

    scored.model.model.language_model.register_forward_pre_hook(trace, with_kwargs=True)

    def predict(model, **kwargs):
        model.config.num_inference_timesteps = steps
        torch.manual_seed(7)
        return model.predict_action(images, state, **TASKS, **kwargs)

    before = predict(plain)
    after, confidence = predict(scored)
    assert torch.equal(before, after)
    assert isinstance(confidence, float) and 0 < confidence < 1
    assert calls == [False] * (steps - 1) + [True]

    same, default = predict(scored, remaining_steps=500)
    changed, last = predict(scored, remaining_steps=1)
    assert torch.equal(same, before) and torch.equal(changed, before)
    assert default == confidence and last != confidence

    for layer in scored.judge.adapters:
        for adapter in layer.values():
            adapter.up.weight.mul_(-3)
    changed, second = predict(scored)
    assert torch.equal(changed, before)
    assert confidence != second


def test_judge_visibility_and_probability(checkpoint, tmp_path):
    path = write_judge(checkpoint, tmp_path / "judge.pt")
    model = load_model(checkpoint, device="cpu", judge_path=path)
    layers = model.model.model.language_model.layers
    valid = torch.tensor([[False, True, True, True, True]])
    rng = torch.Generator().manual_seed(7)
    key, value = torch.randn(2, 1, 2, 5, 16, generator=rng)
    cond = torch.randn(1, 32, generator=rng)
    action = torch.randn(1, 4, 26, generator=rng)

    def score():
        return model.judge(layers, {1: (key, value)}, cond, valid, action, 484)

    original = score()
    # Auriga's atom_confidence at 4d9b5fc, with the same unpadded K/V.
    torch.testing.assert_close(original, torch.tensor(0.79624021))
    value[:, :, 0] += 100
    assert torch.equal(original, score())
    value[:, :, -1] += 100
    observed = score()
    assert not torch.equal(original, observed)
    action[0, 0, 0] += 100
    assert not torch.equal(observed, score())

    model.judge.readout[-1].weight.zero_()
    model.judge.readout[-1].bias.fill_(-2)
    torch.testing.assert_close(score(), torch.tensor(-2.0).sigmoid())
    model.judge.readout[-1].bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        score()


def test_export_with_judge(checkpoint, tmp_path, images, state):
    original = original_judge(checkpoint, tmp_path)
    bundle = export_model(checkpoint, tmp_path / "bundle", judge_path=original)
    path = bundle / "judge.pt"
    exported = torch.load(path, weights_only=True)
    assert set(exported) == {"format", "config", "state", "layer_ids", "model_sha"}
    assert exported["model_sha"] == actor_digest(weight_file(bundle))

    def predict(root, judge_path=None):
        torch.manual_seed(17)
        model = load_model(root, device="cpu", judge_path=judge_path)
        return model.predict_action(images, state, sub_task=TASKS["sub_task"])

    plain = predict(bundle)
    before, first = predict(checkpoint, original)
    after, second = predict(bundle, path)
    assert torch.equal(before, plain) and torch.equal(after, plain)
    assert first == second
    exported["model_sha"] = "0" * 64
    torch.save(exported, path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        predict(bundle, path)


def test_hub_and_offline_loading(checkpoint, tmp_path, images, state, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = original_judge(checkpoint, tmp_path)
    bundle = export_model(checkpoint, tmp_path / "bundle", judge_path=original)
    local = Path("checkpoints/Auriga-Atom")
    repo = "StellarEdge/Auriga-Atom"
    downloads = []

    def download(*, repo_id, local_dir, allow_patterns):
        assert repo_id == repo and Path(local_dir) == local
        downloads.append("judge.pt" in allow_patterns)
        for pattern in allow_patterns:
            for path in bundle.glob(pattern):
                target = local / path.relative_to(bundle)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        return str(local)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)

    def predict(source, judge_path=None):
        model = load_model(source, judge_path=judge_path, device="cpu")
        torch.manual_seed(7)
        return model.predict_action(images, state, **TASKS)

    plain = predict(repo)
    assert not (local / "judge.pt").exists()
    custom, custom_score = predict(repo, bundle / "judge.pt")
    assert not (local / "judge.pt").exists()
    scored, confidence = predict(repo, "judge.pt")
    offline, score = predict(local, "judge.pt")
    assert torch.equal(plain, custom) and torch.equal(plain, scored)
    assert torch.equal(plain, offline)
    assert torch.equal(plain, predict(local))
    assert confidence == score == custom_score
    assert downloads == [False, False, True]


def test_validate_judge(checkpoint, tmp_path):
    path = write_judge(checkpoint, tmp_path / "judge.pt")
    cfg = read_config(checkpoint).model_config
    weights = weight_file(checkpoint)
    rng = torch.get_rng_state()
    judge = load_judge(path, cfg, weights)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(not p.requires_grad for p in judge.parameters())

    data = torch.load(path, weights_only=True)
    del data["state"]["j0"]
    torch.save(data, path)
    with pytest.raises(RuntimeError, match="j0"):
        load_judge(path, cfg, weights)
    data["layer_ids"] = [0]
    torch.save(data, path)
    with pytest.raises(ValueError, match="layer indices"):
        load_judge(path, cfg, weights)
    data["config"]["action_shape"][0] += 1
    torch.save(data, path)
    with pytest.raises(ValueError, match="action shape"):
        load_judge(path, cfg, weights)


def test_validate_budget(checkpoint, tmp_path, images, state):
    path = write_judge(checkpoint, tmp_path / "judge.pt")
    model = load_model(checkpoint, device="cpu", judge_path=path)
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="remaining_steps"):
            model.predict_action(images, state, **TASKS, remaining_steps=invalid)


def test_current_subtask_required_only_with_judge(checkpoint, tmp_path, images, state):
    path = write_judge(checkpoint, tmp_path / "judge.pt")
    scored = load_model(checkpoint, device="cpu", judge_path=path)
    plain = load_model(checkpoint, device="cpu")

    for task in (None, "", "  ", ".", [], [""], [None], ["Lift", "Place"]):
        with pytest.raises(ValueError, match="exactly one non-empty sub_task"):
            scored.predict_action(images, state, **{**TASKS, "sub_task": task})

    for task in (None, ["Lift", "Place"]):
        actions = plain.predict_action(images, state, **{**TASKS, "sub_task": task})
        assert actions.shape == (4, 26)

    def predict(task):
        torch.manual_seed(7)
        return scored.predict_action(images, state, **{**TASKS, "sub_task": task})

    expected, confidence = predict("Lift")
    for task in (["Lift"], ("Lift",)):
        actions, score = predict(task)
        assert torch.equal(expected, actions) and confidence == score


@pytest.mark.parametrize(
    "change",
    ["missing_run", "wrong_actor", "wrong_policy", "wrong_expert", "wrong_variant"],
)
def test_original_judge_requires_matching_run(checkpoint, tmp_path, change):
    path = original_judge(checkpoint, tmp_path)
    manifest = tmp_path / "run.json"
    run = json.loads(manifest.read_text())
    blob = torch.load(path, weights_only=True)
    if change == "missing_run":
        manifest.unlink()
    elif change == "wrong_actor":
        run["atom"]["checkpoint_sha256"] = "0" * 64
        manifest.write_text(json.dumps(run))
    elif change == "wrong_policy":
        blob["policy_id"] = "other"
    elif change == "wrong_expert":
        blob["expert_sha256"] = "b" * 64
    else:
        blob["refiner"] = True
    torch.save(blob, path)
    with pytest.raises(ValueError, match="JiL"):
        load_model(checkpoint, judge_path=path, device="cpu")
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match="JiL"):
        export_model(checkpoint, output, judge_path=path)
    assert not output.exists()


def test_reject_ambiguous_judge_identity(checkpoint, tmp_path):
    path = original_judge(checkpoint, tmp_path)
    blob = torch.load(path, weights_only=True)
    blob["model_sha"] = actor_digest(weight_file(checkpoint))
    blob["policy_id"] = "other"
    torch.save(blob, path)
    with pytest.raises(ValueError, match="Unexpected fields"):
        load_model(checkpoint, judge_path=path, device="cpu")
