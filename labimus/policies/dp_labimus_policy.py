# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""DP (Diffusion Policy) inference, Labimus-schema (Spec-02 S3.3): loads the
same lerobot-native DiffusionPolicy checkpoint format
benchmark/policies/tianyi2_dp_policy.py's Tianyi2DpPolicy does (this file's
_load_model is a deliberate near-duplicate, per Spec-02 S3.1 -- same reasoning
as act_labimus_policy.py).

Unlike ACTPolicy.predict_action_chunk (queue-free), DiffusionPolicy's needs the
caller to stack images into OBS_IMAGES, drop the placeholder ACTION key, and
call populate_queues() on every control step, including cached-action steps.
The separate prediction hook must not enqueue the same observation again.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from labimus.interfaces.observation import LabimusObservation
from labimus.policies.lerobot_chunk_labimus_policy import LerobotChunkLabimusPolicy
from labimus.policies.dp_contract import validate_dp_schedule, validate_dp_chunk_length


class DpLabimusPolicy(LerobotChunkLabimusPolicy):
    name = "dp_labimus"

    # Matches Tianyi2DpPolicy's defaults exactly so the same checkpoint
    # behaves identically on the Arena-native and Labimus-wrapped paths.
    TEMPORAL_AGG: bool = False
    ACTION_HORIZON: int = 8

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        temporal_agg: bool | None = None,
        action_horizon: int | None = None,
        loaded: tuple[Any, Any, Any, list[str], int, int] | None = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        if temporal_agg is not None:
            self.TEMPORAL_AGG = temporal_agg
        if action_horizon is not None:
            self.ACTION_HORIZON = action_horizon

        if loaded is not None:
            (self._policy, self._preprocessor, self._postprocessor,
             self._image_feature_keys, self._img_h, self._img_w) = loaded
        else:
            self._load_model()

        validate_dp_schedule(getattr(self._policy, 'config', None), self.ACTION_HORIZON, self.TEMPORAL_AGG)
        super().__init__()

    def _load_model(self) -> None:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )
        from lerobot.utils.constants import OBS_IMAGES

        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from labimus.policies.checkpoint_config import load_local_config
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
        from benchmark.configs.tianyi2_hands import action_dim_from_policy
        self.action_dim = action_dim_from_policy(policy)
        image_feature_keys = [k for k in cfg.input_features if k.startswith(OBS_IMAGES)]
        img_h, img_w = (int(dim) for dim in cfg.input_features[image_feature_keys[0]].shape[1:])

        self._policy, self._preprocessor, self._postprocessor = policy, preprocessor, postprocessor
        self._image_feature_keys, self._img_h, self._img_w = image_feature_keys, img_h, img_w

        print(f"[DpLabimusPolicy] Loaded lerobot DiffusionPolicy from {self.model_path}")
        print(f"[DpLabimusPolicy] image_features={image_feature_keys} resolution={img_w}x{img_h} "
              f"n_action_steps={cfg.n_action_steps}")

    def _reset_model_state(self) -> None:
        self._policy.reset()

    def _observe(self, observation: LabimusObservation) -> None:
        """Match native select_action's per-frame observation history update."""
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES

        obs_dict = self._build_lerobot_observation(observation)
        processed = self._preprocessor(obs_dict)

        # This runs even when the scheduler replays a cached action. Updating
        # only on inference would turn adjacent frames into chunk-spaced ones.
        b = dict(processed)
        b.pop(ACTION, None)
        b[OBS_IMAGES] = torch.stack([b[k] for k in self._image_feature_keys], dim=-4)
        self._policy._queues = populate_queues(self._policy._queues, b)
        self._prepared_observation = b

    def _run_model(self, observation: LabimusObservation) -> np.ndarray:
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
