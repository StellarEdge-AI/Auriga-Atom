"""Local inference with Auriga Atom."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .inference import AurigaAtom

__all__ = ["MODEL_ID", "load_model"]

MODEL_ID = "StellarEdge/Auriga-Atom"


def _download_checkpoint(include_judge: bool) -> Path:
    from huggingface_hub import snapshot_download

    files = [
        "model.safetensors",
        "model_config.json",
        "normalizer_action.safetensors",
        "normalizer_propri.safetensors",
        "processor/*",
    ]
    if include_judge:
        files.append("judge.pt")
    return Path(
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir="checkpoints/Auriga-Atom",
            allow_patterns=files,
        )
    )


def load_model(
    checkpoint: str | Path,
    *,
    judge_path: str | Path | None = None,
    device: str | None = None,
    norm_key: str | None = None,
) -> AurigaAtom:
    """Load StellarEdge/Auriga-Atom from the Hub or open a local directory.

    Set judge_path="judge.pt" to use the Judge bundled with the checkpoint.
    A separate Judge file can also be supplied by path.
    """
    from .inference import AurigaAtom

    directory = Path(checkpoint).expanduser()
    bundled_judge = judge_path is not None and str(judge_path) == "judge.pt"
    if checkpoint == MODEL_ID and not directory.is_dir():
        directory = _download_checkpoint(bundled_judge)
    if bundled_judge:
        judge_path = directory / "judge.pt"

    return AurigaAtom(
        directory, judge_path=judge_path, device=device, norm_key=norm_key
    )
