"""Predict one action chunk with synthetic camera images and robot state.

Run from Hugging Face, with or without the optional Judge.
    python examples/infer.py StellarEdge/Auriga-Atom
    python examples/infer.py StellarEdge/Auriga-Atom --judge

Reuse the downloaded checkpoint offline.
    python examples/infer.py checkpoints/Auriga-Atom
    python examples/infer.py checkpoints/Auriga-Atom --judge
"""

import argparse

import numpy as np
import torch

from auriga_atom import MODEL_ID, load_model


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", help=f"A local directory or {MODEL_ID}")
    parser.add_argument(
        "--judge",
        nargs="?",
        const="judge.pt",
        metavar="PATH",
        help="Use judge.pt in the checkpoint directory or specify a matching file",
    )
    args = parser.parse_args()
    model = load_model(args.checkpoint, judge_path=args.judge)

    images = {
        camera: np.zeros((480, 640, 3), dtype=np.uint8)
        for camera in ("head", "left_wrist", "right_wrist")
    }
    # Each arm uses xyz, the first two rows of its rotation matrix and the gripper.
    left = [0.30, -0.20, 0.35, 1, 0, 0, 0, 1, 0, 0]
    right = [0.30, 0.20, 0.35, 1, 0, 0, 0, 1, 0, 0]
    state = np.array(left + right, dtype=np.float32)

    torch.manual_seed(0)
    prediction = model.predict_action(
        images,
        state,
        global_task="Place the block in the box.",
        sub_task="Pick up the block.",
        atom_task={"left": "Close the gripper.", "right": None},
    )
    if args.judge is None:
        actions = prediction
    else:
        actions, confidence = prediction
        print("Confidence", confidence)
    print("Action chunk", tuple(actions.shape))
    print("First action", actions[0].cpu().numpy())


if __name__ == "__main__":
    main()
