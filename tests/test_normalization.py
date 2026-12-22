import pytest
import torch

from auriga_atom.normalization import Normalizer, flow_dof_mask, resolve_key
from auriga_atom.processing import _state_string, smart_resize


def test_normalization_and_padding():
    norm = Normalizer(
        {
            "min.robot": torch.tensor([-1.0, 0.0]),
            "delta.robot": torch.tensor([2.0, 1.0]),
        }
    )
    raw = torch.tensor([[[1.5, 0.1], [-2.0, 0.5]]])
    normalized = norm.normalize_data(raw, "robot")
    torch.testing.assert_close(normalized, torch.tensor([[[1.0, -0.8], [-1.0, 0.0]]]))
    padded = torch.nn.functional.pad(normalized, (0, 1), value=42)
    mask = flow_dof_mask(torch.tensor([[1.0, 1.0, 0.0]]), padded)
    result = norm.unnormalize_data(padded, "robot", mask)
    torch.testing.assert_close(
        result, torch.tensor([[[1.0, 0.1, 0.0], [-1.0, 0.5, 0.0]]])
    )
    with pytest.raises(ValueError, match="Active coordinates"):
        norm.unnormalize_data(padded, "robot", torch.ones_like(padded))


def test_select_normalization_key():
    assert resolve_key("robodojo_arx_x5", {"ex_normal"}) == "ex_normal"
    assert resolve_key("robot", {"robot/tool"}) == "robot/tool"
    assert resolve_key("robot", {"robot/tool", "robot"}) == "robot"
    with pytest.raises(KeyError):
        resolve_key("robot", {"robot/left", "robot/right"})
    with pytest.raises(KeyError):
        resolve_key("robot", {"different"})


def test_state_string_masks_and_boundaries():
    values = torch.tensor([-1.0, 0.0, 1.0, float("nan"), 0.125])
    mask = torch.tensor([1, 1, 1, 1, 0])
    assert _state_string(values, mask, 255, "robot", {}) == "0 127 254 -1 -1"
    assert (
        _state_string(values, mask, 255, "robot/tool", {"robot": [0, 2]})
        == "0 -1 254 -1 -1"
    )


def test_image_grid_rounding():
    params = dict(factor=28, min_pixels=3136, max_pixels=1003520)
    assert smart_resize(252, 448, **params) == (252, 448)
    assert smart_resize(1, 1, **params) == (56, 56)
    assert smart_resize(10000, 10000, **params) == (1008, 1008)
