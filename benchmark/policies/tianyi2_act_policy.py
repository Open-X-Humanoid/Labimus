# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""ACT inference policy for TianYi2, built on lerobot's native
``lerobot.policies.act.ACTPolicy``.

Supersedes an earlier port of the ZMQ-era custom DETR-VAE model code
(``benchmark/policies/detr/``, ``act_dp_source/policies/act_policy_v1.py``).
That code worked and matched the real, currently-existing ACT v1 checkpoint
on the source dev machine (``lab_task_04_act_v1/policy_last.ckpt``, 100k
steps -- its ``state_dict`` keys were verified byte-for-byte against this
exact DETR-VAE architecture). Per explicit user direction, ACT training for
TianYi2 is moving to lerobot going forward too (mirroring the DP decision --
see ``tianyi2_dp_policy.py``'s module docstring), so new checkpoints will be
HF ``from_pretrained``-format (``config.json`` + ``model.safetensors`` +
``policy_preprocessor.json`` + ``policy_postprocessor.json``), not the old
pickle-stats format the existing checkpoint uses. That existing checkpoint is
being deprecated, not carried forward.

The model-call sequence mirrors the internal ``xlerobot`` repo's real
deployment code, ``xlerobot_custom/scripts/realrobot_lerobot/policy_infer_lerobot_station29.py``
(``load_lerobot_policy_and_processors`` / ``predict_action_chunk_np``, the
``policy_type == "act"`` branches). Unlike DP's ``DiffusionPolicy``,
``ACTPolicy.predict_action_chunk`` is queue-free -- it takes the
preprocessed batch directly and does not need ``populate_queues`` or manual
``OBS_IMAGES`` stacking; see ``tianyi2_dp_policy.py`` for that fuller flow.

Everything else (state/image assembly, chunk-replay/temporal-agg, the
``get_action``/order1-order2/``num_envs=1`` boundary) is shared with
``Tianyi2DpPolicy`` via ``Tianyi2LerobotChunkPolicyBase`` -- see that module
for the full mechanics; this file only implements checkpoint loading and the
per-step model call.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from benchmark.policies.tianyi2_lerobot_policy_base import Tianyi2LerobotChunkPolicyBase


class Tianyi2ActPolicy(Tianyi2LerobotChunkPolicyBase):
    """ACT (lerobot ``ACTPolicy``) inference policy for TianYi2.

    See ``Tianyi2LerobotChunkPolicyBase`` for the constructor args and shared
    mechanics (state building, image assembly, chunk-replay/temporal-agg,
    ``get_action``).
    """

    name = "tianyi2_act"

    TEMPORAL_AGG: bool = True
    ACTION_HORIZON: int = 1

    def _load_model(self):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )
        from lerobot.utils.constants import OBS_IMAGES

        policy = ACTPolicy.from_pretrained(str(self.model_path)).eval().to(self.device)
        policy.to(torch.float32)

        preprocessor = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=str(self.model_path),
            config_filename="policy_preprocessor.json",
            overrides={"device_processor": {"device": str(self.device)}},
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        postprocessor = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=str(self.model_path),
            config_filename="policy_postprocessor.json",
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )

        cfg = policy.config
        self._image_feature_keys = [k for k in cfg.input_features if k.startswith(OBS_IMAGES)]
        self._img_h, self._img_w = (
            int(dim) for dim in cfg.input_features[self._image_feature_keys[0]].shape[1:]
        )

        print(f"[Tianyi2ActPolicy] Loaded lerobot ACTPolicy from {self.model_path}")
        print(f"[Tianyi2ActPolicy] image_features={self._image_feature_keys} "
              f"resolution={self._img_w}x{self._img_h} "
              f"chunk_size={cfg.chunk_size} n_action_steps={cfg.n_action_steps}")
        return policy, preprocessor, postprocessor

    def _run_model(self, obs: dict[str, Any], env: Any) -> np.ndarray:
        """Run one ACT forward pass; returns (chunk_size, 26) numpy, order-1, real units.

        Unlike DiffusionPolicy, ACTPolicy.predict_action_chunk is queue-free:
        it reads directly off the passed-in (preprocessed) batch, so no
        populate_queues / manual OBS_IMAGES stacking is needed here.
        """
        observation = self._build_observation(obs, env)
        processed = self._preprocessor(observation)

        with torch.inference_mode():
            chunk = self._policy.predict_action_chunk(processed)
        chunk = self._postprocessor(chunk)
        if (not isinstance(chunk, torch.Tensor) or chunk.ndim != 3
                or chunk.shape[0] != 1 or chunk.shape[1] < 1
                or chunk.shape[2] != self.action_dim or not torch.isfinite(chunk).all()):
            raise RuntimeError(
                "predict_action_chunk must return finite actions with shape "
                f"(1, H>=1, {self.action_dim}); got {getattr(chunk, 'shape', type(chunk))}."
            )
        return chunk[0].detach().to("cpu", dtype=torch.float32).numpy()
