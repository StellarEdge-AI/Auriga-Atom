<div align="center">

<img src="docs/assets/auriga-atom-emblem.png" width="84" alt="Auriga-Atom emblem" />

# Auriga-Atom

**A Vision-Language-Action Model for Bimanual Manipulation**

[![Project Page](https://img.shields.io/badge/Project%20Page-Auriga--Atom-0A66C2.svg)](https://auriga.stelledge.com/atom/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E.svg)](https://huggingface.co/StellarEdge/Auriga-Atom)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [Weights](#model-weights) · [Quick Start](#quick-start) · [JiL Confidence](#jil-confidence) · [Inputs & Outputs](#inputs-and-outputs) · [Results](#roboatomic-results) · [Citation](#citation)

</div>

---

**Auriga-Atom** predicts the next 32 steps of motion for both arms from three camera views, the robot state and a task description. This repository contains the standalone action model. Call it directly from Python with your own instructions or those from a planner running in [Auriga](https://github.com/StellarEdge-AI/Auriga).

| [Pick up a bowl](https://auriga.stelledge.com/atom/media/ours_bowl_ctrl.mp4) | [Place the digit 8](https://auriga.stelledge.com/atom/media/ours_digits_cloth.mp4) | [Put bottles in the bin](https://auriga.stelledge.com/atom/media/ours_bottles_cam.mp4) |
| :---: | :---: | :---: |
| ![A gripper lifts a white bowl](docs/assets/bowl.gif) | ![The left arm places an 8 on a coaster on a checkered table](docs/assets/digits.gif) | ![The robot picks up bottles with a shifted head camera](docs/assets/bottles.gif) |

<p align="center"><em>Closed-loop simulations from <a href="https://github.com/StellarEdge-AI/RoboAtomic">RoboAtomic</a>. Select a task above to watch the original video.</em></p>

## Model Weights

The [StellarEdge/Auriga-Atom](https://huggingface.co/StellarEdge/Auriga-Atom) checkpoint includes the processor, model configuration and normalization statistics. Both `load_model` and the [inference example](examples/infer.py) accept the Hugging Face model ID or a local directory.

| File | Size | Output |
| --- | ---: | --- |
| [`model.safetensors`](https://huggingface.co/StellarEdge/Auriga-Atom/blob/main/model.safetensors) | 21.3 GB | 32 steps of bimanual actions |
| [`judge.pt`](https://huggingface.co/StellarEdge/Auriga-Atom/blob/main/judge.pt) · optional | 32.6 MB | One success probability for the current L2 subtask |

## Quick Start

### 1. Install

Use Linux, Python 3.12 and an NVIDIA GPU with BF16 support. Run these commands from the repository root.

```bash
bash install.sh
source .venv/bin/activate
```

The installer creates `.venv`. Standard attention uses PyTorch SDPA and linear attention runs in PyTorch. No extra CUDA extensions are required.

### 2. Run the example

The first run downloads about 21.3 GB to `checkpoints/Auriga-Atom`. The example uses synthetic observations and prints the action shape `(32, 26)` and the first action.

```bash
python examples/infer.py StellarEdge/Auriga-Atom
```

Add `--judge` to download the [optional scorer](#jil-confidence) and print a confidence score with the actions.

```bash
python examples/infer.py StellarEdge/Auriga-Atom --judge
```

### 3. Load the model in Python

Pass the same model ID to download or reuse the action weights. To return a score too, see [JiL Confidence](#jil-confidence).

```python
from auriga_atom import load_model

model = load_model("StellarEdge/Auriga-Atom")
```

<details>
<summary>Download once and run offline</summary>

The example saves the model in `checkpoints/Auriga-Atom`. To download the complete checkpoint, including the optional `judge.pt`, you can also use the Hugging Face CLI.

```bash
hf download StellarEdge/Auriga-Atom --local-dir checkpoints/Auriga-Atom
```

Pass the directory to `load_model` to skip network access.

```python
from auriga_atom import load_model

model = load_model("checkpoints/Auriga-Atom")
```

```bash
python examples/infer.py checkpoints/Auriga-Atom
```

</details>

<details>
<summary>Using an original Atom checkpoint</summary>

`load_model` also accepts an original checkpoint with `config.yml`, `config.json`, `model.safetensors`, both normalizers and the matching processor files. To collect them in a self-contained directory, run

```bash
python -m auriga_atom.export ORIGINAL NEW_DIRECTORY
```

To include the original L2 MC Judge, keep `best.pt` next to its `run.json` and append `--judge /path/to/best.pt`. Export checks the policy ID, expert digest and action weights. The resulting `judge.pt` includes the SHA-256 digest of the exported action weights and needs no separate manifest.

</details>

### 4. Predict actions

Use the three RGB frames and robot state from the same observation. This call predicts the first grasp in the stacking example.

```python
inputs = {
    "images": {"head": head_rgb, "left_wrist": left_rgb, "right_wrist": right_rgb},
    "state": state,
    "global_task": "Stack three blocks.",
    "sub_task": "Move the purple block to the center.",
    "atom_task": {"left": None, "right": "Grasp the purple block."},
}
actions = model.predict_action(**inputs)
print(actions.shape)  # torch.Size([32, 26])
```

Provide at least one instruction level. In the example, `"left": None` tells the left arm to keep still. Passing `atom_task=None` omits the entire L1 instruction. You can also pass a single string for L1.

### JiL Confidence

Pass **one current subtask** in `sub_task` when using the Judge. You can also include `global_task` and `atom_task`. The model ID fetches the matching `judge.pt`. With a local directory, the loader reads it from that directory. Omit `judge_path` for actions only.

```python
model = load_model("StellarEdge/Auriga-Atom", judge_path="judge.pt")
actions, confidence = model.predict_action(**inputs, remaining_steps=500)
print(actions.shape, confidence)
```

`remaining_steps` is the number of control steps left **before** executing this chunk. It defaults to 500. If you start with 500 steps and execute the first 16, pass `484` on the next call.

`confidence` is one Python float between 0 and 1 for the entire 32-step chunk. It estimates the probability of completing `sub_task` within the remaining steps if the same policy continues. The released Judge was trained on L2-only instructions with replanning every 16 steps.

The Judge reads the final denoising pass without changing the actions. To compare both modes, use the same inputs and backend and set `torch.manual_seed(0)` before each call.

For a local checkpoint, `--judge` uses the `judge.pt` next to the action weights. You can also pass a path such as `--judge /path/to/judge.pt`.

```bash
python examples/infer.py checkpoints/Auriga-Atom --judge
```

## Inputs and Outputs

- **Images** are `uint8` RGB NumPy arrays of shape `[H, W, 3]`. The model resizes them.
- **State** is an unnormalized `float32` vector of length 20, left arm first. For each arm, concatenate XYZ, the first two rows of its rotation matrix in row order, and the gripper opening.
- **Actions** come back as a `[32, 26]` PyTorch tensor on the model device. All 32 poses are relative to each arm's end-effector frame **at the time of observation**. Do not accumulate the rows as successive offsets.

| Slice | Contents |
| --- | --- |
| `actions[:, 0:10]` | Left arm translation, 6D rotation and gripper value |
| `actions[:, 10:20]` | Right arm translation, 6D rotation and gripper value |
| `actions[:, 20:26]` | Zero padding |

<details>
<summary>Optional head-camera history</summary>

Pass lists of head-camera images in chronological order. For a current frame `t`, `images["recent"]` holds up to 15 frames sampled every four frames, from `t-60` through `t-4`. Use `images["memory"]` for up to 10 earlier frames taken at the start of atomic actions before that window.

</details>

<details>
<summary>Reproducing a prediction</summary>

Each call samples noise. For repeat runs in the same environment, call `torch.manual_seed(0)` immediately before `predict_action`.

Evaluation used PyTorch 2.10.0 with CUDA 12.8, `flash-attn==2.8.3` and `flash-linear-attention==0.4.2`. On CUDA, the model automatically selects the evaluation backend when both optional packages are installed. The default SDPA backend produces numerically different outputs, even with the same seed.

</details>

## Architecture

A Qwen3.5 vision-language model encodes the camera images, robot state and instructions. Every fourth layer shares this context with a flow-matching action expert through joint attention. The expert predicts both arms' motions together.

<p align="center">
  <img src="docs/assets/atom_architecture.png" alt="Three camera views and a three-level prompt feed the Qwen3.5 encoder and the 32-step action expert" width="100%" />
</p>

### Three levels of instruction

When stacking blocks, the goal stays the same while each arm's job changes. Once the purple block is in place, the left arm can reach for the next block as the right arm pulls back.

| Level | Python argument | At the start of the task |
| --- | --- | --- |
| L3 · Goal | `global_task` | Stack three blocks. |
| L2 · Subtask | `sub_task` | Move the purple block to the center. |
| L1 · Arm commands | `atom_task` | Left arm stays still. Right arm grasps the purple block. |

<details>
<summary>See how the instructions change during the demonstration</summary>

![The stacking goal remains fixed as the subtask changes at frame 80 and each arm takes on a new command](docs/assets/atom_demonstration.png)

At frame 80, the next subtask begins. The bottom row shows the training mask used in the [original demonstration](https://auriga.stelledge.com/atom/#action-model). At inference time, just provide the instructions for the current observation.

</details>

## RoboAtomic Results

Auriga-Atom ranked **1st of 12 models** on [RoboAtomic v2.0](https://auriga.stelledge.com/atom/#leaderboard), with 718 evaluation settings per model. During evaluation, the robot executed the first 16 of the 32 predicted steps, then the model received a fresh observation.

| Capability | Weight | Auriga-Atom | Best other score |
| --- | ---: | ---: | ---: |
| D1 · Instruction following | 15% | **28.57** | 28.57 |
| D2 · Spatial precision | 20% | **31.23** | 28.12 |
| D3 · Grasp and object stability | 20% | **65.21** | 55.82 |
| D4 · Long-horizon chaining | 15% | **43.19** | 41.53 |
| D5 · Visual robustness | 10% | **74.54** | 68.86 |
| D6 · Bimanual coordination | 20% | **42.34** | 25.77 |
| **Overall** | **100%** | **45.97** | **38.95** |

The last column gives the highest score among the other 11 models in each row. See the [full scorecard](https://auriga.stelledge.com/atom/data/bench_v2_site_data.json) for individual results.

## Citation

```bibtex
@misc{aurigaatom2026,
  title  = {{Auriga-Atom}: Hierarchical Composition of Deliberative Planners and Action Models for Bimanual Manipulation},
  author = {{StellarEdge AI Technical Team}},
  year   = {2026},
  note   = {StellarEdge AI Technical Report},
  url    = {https://auriga.stelledge.com/atom/}
}
```

## License and Acknowledgments

We release the inference code, action weights and JiL Judge weights under [Apache 2.0](LICENSE). See the [third-party notices](THIRD_PARTY_NOTICES.md) for the components we use. Figures and rollouts come from the [Auriga-Atom project page](https://auriga.stelledge.com/atom/).

We thank the [WALL-OSS team](https://github.com/X-Square-Robot/wall-x) for open-sourcing the code that Auriga-Atom builds on.
