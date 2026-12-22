import numpy as np
import pytest

from auriga_atom.checkpoint import read_config
from auriga_atom.processing import IMAGE, action_prompt, observation_images
from auriga_atom.prompts import task_block


def frame(value):
    return np.full((32, 32, 3), value, dtype=np.uint8)


def test_prompt_and_image_order(checkpoint):
    config = read_config(checkpoint)
    images = {
        "memory": [frame(3), frame(5)],
        "recent": [frame(12), frame(16), frame(20)],
        "head": frame(24),
        "left_wrist": frame(25),
        "right_wrist": frame(26),
    }
    prefix, suffix = action_prompt(
        config,
        "ex_normal",
        images,
        "Place the block in the box.",
        "Pick up the block.",
        {"left": "Close the gripper.", "right": None},
    )
    assert prefix == (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nObservation: progress memory:"
        f" [M_0]: {IMAGE} [M_1]: {IMAGE} Recent view: {IMAGE} {IMAGE} {IMAGE} now:"
        f" front view: {IMAGE} left wrist view: {IMAGE} right wrist view: {IMAGE}\n"
        "Global Task: Place the block in the box.\n"
        "Sub Task: Pick up the block.\n"
        "Atom Task: Left arm: Close the gripper; right arm: Keep still.\n"
        "Predict the next action in robot action.\nProprioception: <|propri|>\n"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    assert suffix == "<|action|>" * 4
    views = observation_images(images, config, "cpu")
    assert [int(np.asarray(img)[0, 0, 0]) for img in views] == [
        3,
        5,
        12,
        16,
        20,
        24,
        25,
        26,
    ]


def test_prompt_levels():
    assert (
        task_block("  Sort blocks  ", None, None, horizon=32)
        == "Global Task: Sort blocks"
    )
    assert (
        task_block(None, ["Lift.", "Lower"], None, horizon=32)
        == "Sub Task: Lift. Lower."
    )
    assert (
        task_block(None, None, "Close both grippers.", horizon=32)
        == "Atom Task: Close both grippers."
    )
    assert task_block(
        None, "Lift", {"left_described": False, "right": "Move up"}, horizon=32
    ) == ("Sub Task: Lift.\nAtom Task: Right arm: Move up.")
    with pytest.raises(ValueError, match="at least one"):
        task_block(
            " ", [], {"left_described": False, "right_described": False}, horizon=32
        )


def test_atom_sequence():
    steps = [
        {"start_step": 1, "end_step": 16, "left": "Lift", "right": None},
        {"start_step": 17, "end_step": 32, "left": "Lower", "right": None},
    ]
    assert task_block(None, None, steps, horizon=32) == (
        "Atom Task: Execute in order: steps 1-16: Left arm: Lift; right arm: Keep still. "
        "Then steps 17-32: Left arm: Lower; right arm: Keep still."
    )
    with pytest.raises(ValueError, match="cover"):
        task_block(None, None, steps[:1], horizon=32)
    assert task_block(None, None, steps[:1], horizon=16) == (
        "Atom Task: Left arm: Lift; right arm: Keep still."
    )
    steps[1]["start_step"] = 16
    with pytest.raises(ValueError, match="in order"):
        task_block(None, None, steps, horizon=32)
    assert "overlapping steps" in task_block(
        None, None, steps, horizon=32, allow_overlap=True
    )
    steps[1]["end_step"] = 33
    with pytest.raises(ValueError, match="end_step"):
        task_block(None, None, steps, horizon=32)
