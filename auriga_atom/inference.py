# Modified for Auriga Atom inference. See THIRD_PARTY_NOTICES.md.

"""Sample one action chunk from camera images, robot state and instructions."""

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from .checkpoint import load_network, read_config, weight_file
from .model.jil import load_judge
from .processing import action_prompt, model_inputs
from .prompts import AtomTask, single_subtask


class AurigaAtom:
    def __init__(self, checkpoint, *, judge_path=None, device=None, norm_key=None):
        self.config = read_config(checkpoint, norm_key)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.judge = None
        if judge_path is not None:
            self.judge = load_judge(
                judge_path, self.config.model_config, weight_file(self.config.directory)
            ).to(self.device)
        self.model, self.processor, self.normalizer, self.norm_key = load_network(
            self.config, self.device
        )

    @torch.no_grad()
    def predict_action(
        self,
        images: Mapping[str, np.ndarray | Sequence[np.ndarray]],
        state: np.ndarray | torch.Tensor,
        *,
        global_task: str | None = None,
        sub_task: str | Sequence[str] | None = None,
        atom_task: AtomTask | None = None,
        remaining_steps: int = 500,
    ) -> torch.Tensor | tuple[torch.Tensor, float]:
        """Return actions in physical units, or (actions, confidence) with JiL.

        Confidence requires one current L2 sub_task. remaining_steps is the
        number of control steps left before executing this chunk.
        Pass RGB views named head, left_wrist and right_wrist. Optional memory
        and recent lists contain older head frames in chronological order.
        The state is a flat, unnormalized vector in checkpoint order.
        """
        if self.judge is not None:
            sub_task = single_subtask(sub_task)
        prefix, suffix = action_prompt(
            self.config, self.norm_key, images, global_task, sub_task, atom_task
        )
        inputs = self._inputs(images, state, prefix, suffix)
        if self.judge is not None:
            inputs["remaining_steps"] = remaining_steps
        result = self._sample(inputs)
        actions = result["predict_action"][0]
        if self.judge is None:
            return actions
        return actions, result["confidence"].item()

    def _inputs(self, images, state, prefix, suffix):
        return model_inputs(
            images,
            state,
            prefix,
            suffix,
            processor=self.processor,
            normalizer=self.normalizer,
            norm_key=self.norm_key,
            config=self.config,
            device=self.device,
        )

    @torch.no_grad()
    def _sample(self, inputs, init_noise=None):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            return self.model.generate_flow_action(
                action_horizon=self.config.action_horizon,
                action_dim=self.config.action_dim,
                num_inference_timesteps=self.config.num_inference_timesteps,
                init_noise=init_noise,
                judge=self.judge,
                **inputs,
            )
