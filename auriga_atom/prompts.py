# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Format the three instruction levels used by the action model."""

from collections.abc import Mapping, Sequence
from typing import Any

ArmTask = Mapping[str, Any]
AtomTask = str | ArmTask | Sequence[ArmTask]


def _clause(text: str) -> str:
    return text.strip().rstrip(".").strip()


def single_subtask(task: str | Sequence[str] | None) -> str:
    """JiL scores exactly one current L2 instruction."""
    if isinstance(task, Sequence) and not isinstance(task, str) and len(task) == 1:
        task = task[0]
    if not isinstance(task, str) or not _clause(task):
        raise ValueError("JiL requires exactly one non-empty sub_task")
    return task


def _arms(task: ArmTask) -> str:
    clauses = []
    for side in ("left", "right"):
        described = task.get(f"{side}_described", True)
        if not isinstance(described, bool):
            raise ValueError(f"{side}_described must be a boolean")
        if not described:
            continue
        text = task.get(side)
        if text is not None and not isinstance(text, str):
            raise ValueError(f"{side} must be a string or None")
        label = side if clauses else side.capitalize()
        clauses.append(f"{label} arm: {_clause(text or 'Keep still')}")
    return "; ".join(clauses) + "." if clauses else ""


def _sequence(tasks: Sequence[ArmTask], horizon: int, allow_overlap: bool) -> str:
    """Step numbers in the prompt are 1-based and inclusive."""
    if not tasks:
        raise ValueError("An atom sequence cannot be empty")
    previous, first = 0, 1
    overlaps = False
    parts = []
    for task in tasks:
        if not isinstance(task, Mapping) or not {"left", "right"} <= task.keys():
            raise ValueError("Each step range needs left and right instructions")
        start, end = task.get("start_step"), task.get("end_step")
        if (
            type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end <= horizon
        ):
            raise ValueError(f"Expected 1 <= start_step <= end_step <= {horizon}")
        if start != previous + 1 and not (allow_overlap and first <= start <= previous):
            raise ValueError(
                "Step ranges must start at 1 and cover the action chunk in order"
            )
        overlaps |= start <= previous
        first, previous = start, max(previous, end)
        described = task.get("described", True)
        if not isinstance(described, bool):
            raise ValueError("described must be a boolean")
        text = _arms({"left": task["left"], "right": task["right"]})
        if not described:
            text = "Motion annotation unavailable."
        parts.append(f"steps {start}-{end}: {text}")
    if previous != horizon:
        raise ValueError(f"Step ranges must cover all {horizon} actions")
    if len(tasks) == 1 and described:
        return text
    if overlaps:
        return "Transition between instructions during overlapping steps: " + " ".join(
            parts
        )
    return "Execute in order: " + " Then ".join(parts)


def task_block(
    global_task: str | None,
    sub_task: str | Sequence[str] | None,
    atom_task: AtomTask | None,
    *,
    horizon: int,
    allow_overlap: bool = False,
) -> str:
    """Omit unused levels while preserving the original labels and punctuation."""
    lines = []
    if global_task and global_task.strip():
        lines.append("Global Task: " + global_task.strip())
    if sub_task:
        tasks = [sub_task] if isinstance(sub_task, str) else sub_task
        clauses = [_clause(t) for t in tasks if t.strip()]
        if clauses:
            lines.append("Sub Task: " + ". ".join(clauses) + ".")
    if atom_task is not None:
        if isinstance(atom_task, str):
            text = atom_task.strip()
        elif isinstance(atom_task, Mapping):
            text = _arms(atom_task)
        else:
            text = _sequence(atom_task, horizon, allow_overlap)
        if text:
            lines.append("Atom Task: " + text)
    if not lines:
        raise ValueError("Provide at least one of global_task, sub_task or atom_task")
    return "\n".join(lines)
