# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""DP (Diffusion Policy) inference policy for TianYi2, built on lerobot's native
``lerobot.policies.diffusion.DiffusionPolicy``.

Per explicit user direction, DP training/inference for TianYi2 now goes
through lerobot going forward -- new checkpoints will be HF
``from_pretrained``-format (``config.json`` + ``model.safetensors`` +
``policy_preprocessor.json`` + ``policy_postprocessor.json``), not the old
``.ckpt`` + ``dataset_stats.pkl`` format the previously-existing
``lab_task_03_dp_v4`` checkpoint used. That old checkpoint is being
deprecated, not carried forward, so this file does not need to load it.
(The corresponding ACT adapter also uses LeRobot-native checkpoints.)

The model-call sequence mirrors the internal ``xlerobot`` repo's real
deployment code, ``xlerobot_custom/scripts/realrobot_lerobot/policy_infer_lerobot_station29.py``
(``load_lerobot_policy_and_processors`` / ``predict_action_chunk_np``, the
``policy_type == "diffusion"`` branch): ``predict_action_chunk`` needs the
caller to stack images into ``OBS_IMAGES`` and call ``populate_queues``
manually on every control step, including cached-action steps (unlike ACT's
``predict_action_chunk``, which is queue-free -- see ``tianyi2_act_policy.py``).

Everything else (state/image assembly, chunk-replay/temporal-agg, the
``get_action``/order1-order2/``num_envs=1`` boundary) is shared with
``Tianyi2ActPolicy`` via ``Tianyi2LerobotChunkPolicyBase`` -- see that module
for the full mechanics; this file only implements checkpoint loading and the
per-step model call.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from benchmark.policies.tianyi2_lerobot_policy_base import Tianyi2LerobotChunkPolicyBase
from labimus.policies.dp_contract import validate_dp_schedule, validate_dp_chunk_length


class Tianyi2DpPolicy(Tianyi2LerobotChunkPolicyBase):
    """DP (lerobot ``DiffusionPolicy``) inference policy for TianYi2.

    See ``Tianyi2LerobotChunkPolicyBase`` for the constructor args and shared
    mechanics (state building, image assembly, chunk-replay/temporal-agg,
    ``get_action``).
    """

    name = "tianyi2_dp"

    TEMPORAL_AGG: bool = False
    ACTION_HORIZON: int = 8

    def __init__(self, model_path: str, device: str = "cuda", camera_names: list[str] | None = None,
                 temporal_agg: bool | None = None, action_horizon: int | None = None) -> None:
        super().__init__(model_path, device, camera_names, temporal_agg, action_horizon)
        validate_dp_schedule(getattr(self._policy, 'config', None), self.ACTION_HORIZON, self.TEMPORAL_AGG)

    def _load_model(self):
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from labimus.policies.checkpoint_config import load_local_config
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )
        from lerobot.utils.constants import OBS_IMAGES

        config = load_local_config(self.model_path, DiffusionConfig, "diffusion")
        policy = DiffusionPolicy.from_pretrained(str(self.model_path), config=config).eval().to(self.device)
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

        print(f"[Tianyi2DpPolicy] Loaded lerobot DiffusionPolicy from {self.model_path}")
        print(f"[Tianyi2DpPolicy] image_features={self._image_feature_keys} "
              f"resolution={self._img_w}x{self._img_h} n_action_steps={cfg.n_action_steps}")
        return policy, preprocessor, postprocessor

    def _observe(self, obs: dict[str, Any], env: Any) -> None:
        """Match native select_action's per-frame observation history update."""
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES

        observation = self._build_observation(obs, env)
        processed = self._preprocessor(observation)

        # Run even during chunk replay, and never enqueue again in _run_model.
        b = dict(processed)
        b.pop(ACTION, None)
        b[OBS_IMAGES] = torch.stack([b[k] for k in self._image_feature_keys], dim=-4)
        self._policy._queues = populate_queues(self._policy._queues, b)
        self._prepared_observation = b

    def _run_model(self, obs: dict[str, Any], env: Any) -> np.ndarray:
        """Predict from history already updated by this control step's _observe."""
        with torch.inference_mode():
            chunk = self._policy.predict_action_chunk(self._prepared_observation)
        chunk = self._postprocessor(chunk)
        if (not isinstance(chunk, torch.Tensor) or chunk.ndim != 3
                or chunk.shape[0] != 1 or chunk.shape[1] < 1
                or chunk.shape[2] != self.action_dim or not torch.isfinite(chunk).all()):
            raise RuntimeError(
                "predict_action_chunk must return finite actions with shape "
                f"(1, H>=1, {self.action_dim}); got {getattr(chunk, 'shape', type(chunk))}."
            )
        validate_dp_chunk_length(chunk.shape[1], getattr(self._policy, 'config', None),
                                 self.ACTION_HORIZON, self.TEMPORAL_AGG)
        return chunk[0].detach().to("cpu", dtype=torch.float32).numpy()
