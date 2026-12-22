<div align="center">

<img src="docs/assets/auriga-atom-emblem.png" width="84" alt="Auriga-Atom 徽标" />

# Auriga-Atom

**面向双臂操作的视觉语言动作模型**

[![Project Page](https://img.shields.io/badge/Project%20Page-Auriga--Atom-0A66C2.svg)](https://auriga.stelledge.com/atom/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E.svg)](https://huggingface.co/StellarEdge/Auriga-Atom)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [模型权重](#模型权重) · [快速开始](#快速开始) · [JiL 置信度](#jil-置信度) · [输入与输出](#输入与输出) · [评测结果](#roboatomic-评测结果) · [引用](#引用)

</div>

---

**Auriga-Atom** 根据三路相机图像、机器人状态和任务指令，一次预测双臂接下来 32 步的动作。本仓库提供可在 Python 中直接调用的独立动作模型。指令可以自己写，也可以由 [Auriga](https://github.com/StellarEdge-AI/Auriga) 中的规划器生成。

| [拿起碗](https://auriga.stelledge.com/atom/media/ours_bowl_ctrl.mp4) | [摆放数字 8](https://auriga.stelledge.com/atom/media/ours_digits_cloth.mp4) | [把瓶子放入桶中](https://auriga.stelledge.com/atom/media/ours_bottles_cam.mp4) |
| :---: | :---: | :---: |
| ![夹爪拿起白碗](docs/assets/bowl.gif) | ![左臂将数字 8 放到格纹桌布上的圆垫上](docs/assets/digits.gif) | ![头部相机视角偏移后机器人抓取瓶子](docs/assets/bottles.gif) |

<p align="center"><em>以上是 <a href="https://github.com/StellarEdge-AI/RoboAtomic">RoboAtomic</a> 的闭环仿真演示。点击任务名可观看原视频。</em></p>

## 模型权重

Hugging Face 上的 [StellarEdge/Auriga-Atom](https://huggingface.co/StellarEdge/Auriga-Atom) 包含配套的处理器、模型配置和归一化参数。`load_model` 和[推理示例](examples/infer.py)都可以直接使用模型 ID 或本地目录。

| 文件 | 大小 | 输出 |
| --- | ---: | --- |
| [`model.safetensors`](https://huggingface.co/StellarEdge/Auriga-Atom/blob/main/model.safetensors) | 21.3 GB | 双臂接下来 32 步的动作 |
| [`judge.pt`](https://huggingface.co/StellarEdge/Auriga-Atom/blob/main/judge.pt) · 可选 | 32.6 MB | 当前 L2 子任务的成功概率 |

## 快速开始

### 1. 安装环境

准备好 Linux、Python 3.12 和支持 BF16 的 NVIDIA GPU，在仓库根目录运行以下命令。

```bash
bash install.sh
source .venv/bin/activate
```

安装脚本会创建虚拟环境 `.venv`。标准注意力使用 PyTorch SDPA，线性注意力也用 PyTorch 实现，无需额外编译 CUDA 算子。

### 2. 运行推理示例

首次运行会下载约 21.3 GB 到 `checkpoints/Auriga-Atom`。示例用模拟图像和机器人状态做一次推理，打印动作张量的形状 `(32, 26)` 和第一步动作。

```bash
python examples/infer.py StellarEdge/Auriga-Atom
```

加上 `--judge` 会下载[可选的评分器](#jil-置信度)，同时输出动作和置信度。

```bash
python examples/infer.py StellarEdge/Auriga-Atom --judge
```

### 3. 在 Python 中加载模型

传入模型 ID 即可下载或复用动作权重。如果还需要分数，见 [JiL 置信度](#jil-置信度)。

```python
from auriga_atom import load_model

model = load_model("StellarEdge/Auriga-Atom")
```

<details>
<summary>提前下载，离线运行</summary>

示例会将模型保存到 `checkpoints/Auriga-Atom`。也可以通过 Hugging Face 命令行工具一次下载全部文件，包括可选的 `judge.pt`。

```bash
hf download StellarEdge/Auriga-Atom --local-dir checkpoints/Auriga-Atom
```

将下载目录传给 `load_model` 即可离线加载。

```python
from auriga_atom import load_model

model = load_model("checkpoints/Auriga-Atom")
```

```bash
python examples/infer.py checkpoints/Auriga-Atom
```

</details>

<details>
<summary>使用原始 Atom checkpoint</summary>

`load_model` 也可以直接加载原始 checkpoint。请保留 `config.yml`、`config.json`、`model.safetensors`、两份归一化参数和配套的处理器文件。如需将它们整理到独立目录，可运行以下命令。

```bash
python -m auriga_atom.export ORIGINAL NEW_DIRECTORY
```

如需导出原始 L2 MC Judge，请把 `best.pt` 和配套的 `run.json` 放在同一目录，导出时加上 `--judge /path/to/best.pt`。导出程序会核对策略 ID、专家权重摘要和动作模型权重。导出的 `judge.pt` 已包含动作权重的 SHA-256，加载时无需 `run.json`。

</details>

### 4. 预测动作

传入同一时刻的三路 RGB 图像和机器人状态。下面的例子对应叠积木任务中的第一次抓取。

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

三层指令至少提供一层。示例中的 `"left": None` 表示让左臂保持不动。若要省略整层 L1 指令，传入 `atom_task=None` 即可。`atom_task` 也可以直接接收一段文字。

### JiL 置信度

启用 Judge 时，请在 `sub_task` 中传入**一个非空的当前子任务**，仍可同时传入 `global_task` 和 `atom_task`。传入模型 ID 会自动下载配套的 `judge.pt`，传入本地目录则读取该目录中的 `judge.pt`。省略 `judge_path` 时只返回动作。

```python
model = load_model("StellarEdge/Auriga-Atom", judge_path="judge.pt")
actions, confidence = model.predict_action(**inputs, remaining_steps=500)
print(actions.shape, confidence)
```

`remaining_steps` 是执行本次动作前还剩的控制步数，默认为 500。假设总共允许 500 步，第一轮执行了 16 步，下一次就传 `484`。

`confidence` 是整个 32 步动作块对应的一个 Python 浮点数，范围为 0 到 1。它估计继续使用当前策略，在剩余步数内完成 `sub_task` 的概率。配套的 Judge 用 L2 指令训练，每执行 16 步重新规划一次。

Judge 复用动作模型的最后一次去噪结果，不改变动作，也无需额外的专家权重。比较开关前后的动作时，请固定输入和推理后端，并在每次调用前设置 `torch.manual_seed(0)`。

在本地运行示例时，`--judge` 默认读取权重目录里的 `judge.pt`，也可以用 `--judge /path/to/judge.pt` 指定文件。

```bash
python examples/infer.py checkpoints/Auriga-Atom --judge
```

## 输入与输出

- **图像**使用 `uint8` 类型的 RGB NumPy 数组，形状为 `[H, W, 3]`。模型会自动缩放。
- **状态**是未经归一化的 20 维 `float32` 向量，先左臂，后右臂。每臂依次填写末端 XYZ、旋转矩阵前两行按行展开的 6 个数、夹爪开度。
- **动作**是模型设备上的 `[32, 26]` PyTorch 张量。每只手的 32 个目标位姿都以**观测时刻的末端坐标系**为基准，不能逐步累加。

| 切片 | 含义 |
| --- | --- |
| `actions[:, 0:10]` | 左臂平移、6D 旋转和夹爪值 |
| `actions[:, 10:20]` | 右臂平移、6D 旋转和夹爪值 |
| `actions[:, 20:26]` | 补零 |

<details>
<summary>可选的头部相机历史帧</summary>

按时间从早到晚传入头部图像列表。设当前帧为 `t`，`images["recent"]` 从 `t-60` 到 `t-4` 每隔 4 帧取一张，最多 15 张。`images["memory"]` 放这个时间窗之前的原子动作起始帧，最多 10 张。

</details>

<details>
<summary>复现同一次预测</summary>

每次调用都会采样噪声。在同一环境下重复预测时，请在每次调用 `predict_action` 前设置 `torch.manual_seed(0)`。

评测使用 PyTorch 2.10.0、CUDA 12.8、`flash-attn==2.8.3` 和 `flash-linear-attention==0.4.2`。在 CUDA 环境中同时装有后两项时，模型会自动使用评测后端。即使种子相同，默认 SDPA 后端与评测后端的输出也有数值差异。

</details>

## 模型架构

Qwen3.5 视觉语言模型将三路图像、机器人状态和任务指令编码成上下文。动作专家每隔四层通过联合注意力读取这些信息，用流匹配一次生成左右臂的动作序列。

<p align="center">
  <img src="docs/assets/atom_architecture.png" alt="三路相机画面和三层指令经过 Qwen3.5 编码，动作专家预测双臂接下来的 32 步动作" width="100%" />
</p>

### 三层指令怎么写

以叠积木为例，整个任务的目标不变，每只手要做的事会随进度改变。右手把紫色积木放到中间后，就可以收回夹爪，同时左手去抓下一块积木。

| 层级 | Python 参数 | 任务开始时的指令 |
| --- | --- | --- |
| L3 · 总目标 | `global_task` | 把三块积木叠起来。 |
| L2 · 当前子任务 | `sub_task` | 把紫色积木移到中间。 |
| L1 · 分臂动作 | `atom_task` | 左臂保持不动，右臂抓住紫色积木。 |

<details>
<summary>查看叠积木过程中三层指令的变化</summary>

![第 80 帧切换子任务，左右臂的指令随之变化，叠积木的总目标保持不变](docs/assets/atom_demonstration.png)

第 80 帧起，子任务变为把木色积木叠到紫色积木上。最下方是[原始演示](https://auriga.stelledge.com/atom/#action-model)中训练时用的掩码。推理时只需传入当前观测对应的指令。

</details>

## RoboAtomic 评测结果

在 [RoboAtomic v2.0](https://auriga.stelledge.com/atom/#leaderboard) 的 12 个模型中，Auriga-Atom **总分排名第一**。每个模型都在 718 种设置下接受评测。Auriga-Atom 每次预测 32 步，评测时执行前 16 步，再根据新观测重新预测。

| 能力 | 权重 | Auriga-Atom | 其他模型最高分 |
| --- | ---: | ---: | ---: |
| D1 · 指令遵循 | 15% | **28.57** | 28.57 |
| D2 · 空间精度 | 20% | **31.23** | 28.12 |
| D3 · 抓取与物体稳定性 | 20% | **65.21** | 55.82 |
| D4 · 长程任务衔接 | 15% | **43.19** | 41.53 |
| D5 · 视觉扰动鲁棒性 | 10% | **74.54** | 68.86 |
| D6 · 双臂协调 | 20% | **42.34** | 25.77 |
| **总分** | **100%** | **45.97** | **38.95** |

最后一列逐行取其余 11 个模型中的最高分。各模型的具体得分见[完整榜单数据](https://auriga.stelledge.com/atom/data/bench_v2_site_data.json)。

## 引用

```bibtex
@misc{aurigaatom2026,
  title  = {{Auriga-Atom}: Hierarchical Composition of Deliberative Planners and Action Models for Bimanual Manipulation},
  author = {{StellarEdge AI Technical Team}},
  year   = {2026},
  note   = {StellarEdge AI Technical Report},
  url    = {https://auriga.stelledge.com/atom/}
}
```

## 许可与致谢

推理代码、动作模型权重和 JiL 评分器权重均采用 [Apache 2.0](LICENSE) 许可证。第三方组件见[许可说明](THIRD_PARTY_NOTICES.md)。文中的图示和仿真视频来自 [Auriga-Atom 项目页](https://auriga.stelledge.com/atom/)。

感谢 [WALL-OSS 团队](https://github.com/X-Square-Robot/wall-x) 开源了 Auriga-Atom 所基于的代码。
