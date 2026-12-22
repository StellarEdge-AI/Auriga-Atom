# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Map state and action coordinates between physical units and model space."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

ALIASES = {
    "robodojo_arx_x5": ("robodojo", "ex_normal"),
    "robodojo": ("robodojo_arx_x5", "ex_normal"),
    "ex_normal": ("robodojo_arx_x5", "robodojo"),
}


def bce_gripper_indices(mode, layout):
    indices = []
    if mode == "bce":
        offset = 0
        for field, width in layout.items():
            if "gripper" in field:
                indices.extend(range(offset, offset + width))
            offset += width
    return indices


def zero_coordinates(values, indices):
    if not indices:
        return values
    masked = values.clone()
    masked[..., indices] = 0
    return masked


def flow_dof_mask(mask, noisy_action):
    if mask is None:
        return torch.ones_like(noisy_action)
    if mask.ndim == 2 and noisy_action.ndim == 3:
        mask = mask.unsqueeze(1)
    return mask.to(noisy_action).expand_as(noisy_action)


class Normalizer(nn.Module):
    def __init__(self, tensors):
        super().__init__()
        self.min = nn.ParameterDict()
        self.delta = nn.ParameterDict()
        for key, tensor in tensors.items():
            prefix, _, name = key.partition(".")
            if prefix in ("min", "delta") and name:
                getattr(self, prefix)[name] = nn.Parameter(tensor, requires_grad=False)
        if not self.min or set(self.min) != set(self.delta):
            raise ValueError("Expected paired min and delta statistics")

    @classmethod
    def from_stats(cls, stats, key, width):
        low = torch.tensor(stats["q01"])
        delta = torch.tensor(stats["q99"]) - low
        if low.ndim != 1 or low.numel() > width:
            raise ValueError(f"Expected at most {width} coordinates for {key}")
        # A zero in a padded dimension maps to zero under min=-1 and delta=2.
        padding = (0, width - low.numel())
        return cls(
            {
                f"min.{key}": nn.functional.pad(low, padding, value=-1),
                f"delta.{key}": nn.functional.pad(delta, padding, value=2),
            }
        )

    def pin_grippers(self, layout):
        for key, low in self.min.items():
            indices = [i for i in bce_gripper_indices("bce", layout) if i < low.numel()]
            low[indices] = 0
            self.delta[key][indices] = 1

    def validate(self, key, layout):
        low, delta = self.min[key], self.delta[key]
        active = [
            name != "action_padding"
            for name, count in layout.items()
            for _ in range(count)
        ]
        if (
            low.ndim != 1
            or low.shape != delta.shape
            or len(low) > len(active)
            or any(active[len(low) :])
        ):
            raise ValueError(
                f"Statistics for {key!r} must cover all active coordinates in {layout}"
            )
        if (
            not torch.isfinite(low).all()
            or not torch.isfinite(delta).all()
            or (delta < 0).any()
        ):
            raise ValueError(f"Invalid min or delta for {key!r}")

    def _stats(self, values, names):
        if isinstance(names, str):
            names = [names] * len(values)
        for x, name in zip(values, names, strict=True):
            yield x, self.min[name].to(x), self.delta[name].to(x)

    def normalize_data(self, xs, dataset_names):
        outputs = []
        for x, low, delta in self._stats(xs, dataset_names):
            delta = torch.where(delta == 0, torch.ones_like(delta), delta)
            outputs.append(torch.clamp((x - low) / delta * 2 - 1, -1, 1))
        return torch.stack(outputs)

    def unnormalize_data(self, xs, dataset_names, dof_mask):
        """Decode only the active coordinates. Older files omit the padded tail."""
        outputs = []
        for (x, low, delta), mask in zip(
            self._stats(xs, dataset_names), dof_mask, strict=True
        ):
            width = delta.numel()
            if width < x.shape[-1] and mask[..., width:].any():
                raise ValueError("Active coordinates have no action statistics")
            physical = ((x[..., :width] + 1) / 2) * delta + low
            if width < x.shape[-1]:
                physical = nn.functional.pad(physical, (0, x.shape[-1] - width))
            outputs.append(physical.masked_fill(~mask.bool(), 0))
        return torch.stack(outputs)


def resolve_key(requested: str, available: set[str]) -> str:
    if requested in available:
        return requested
    for sep in ("/", "_"):
        choices = [k for k in available if k.startswith(requested + sep)]
        if len(choices) == 1:
            return choices[0]
        if sep == "/" and choices:
            raise KeyError(f"Specify the full normalization key from {sorted(choices)}")
    choices = available.intersection(ALIASES.get(requested, ()))
    if len(choices) == 1:
        return choices.pop()
    raise KeyError(
        f"Cannot resolve {requested!r}. Available keys are {sorted(available)}"
    )


def load_normalizers(directory: Path, config, norm_key: str):
    def load(name):
        path = directory / f"normalizer_{name}.safetensors"
        if config.portable or path.is_file():
            return Normalizer(load_file(path, device="cpu"))
        original = path.with_suffix(".pth")
        return Normalizer(torch.load(original, map_location="cpu", weights_only=True))

    stats = directory / "norm_stats.json"
    if not config.portable and not config.use_checkpoint_stats and stats.is_file():
        raw = json.loads(stats.read_text())["norm_stats"]
        action = Normalizer.from_stats(
            raw["action"], norm_key, sum(config.dof_config.values())
        )
        state = Normalizer.from_stats(
            raw["observation.state"], norm_key, sum(config.agent_pos_config.values())
        )
    else:
        action, state = load("action"), load("propri")
    key = resolve_key(norm_key, set(action.min) & set(state.min))
    for module, layout in (
        (action, config.dof_config),
        (state, config.agent_pos_config),
    ):
        if config.pin_gripper_unit_range:
            module.pin_grippers(layout)
        module.validate(key, layout)
    return action, state, key
