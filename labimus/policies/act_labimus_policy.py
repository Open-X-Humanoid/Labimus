# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""ACT inference, Labimus-schema (Spec-02 S3.3): loads the same lerobot-native
ACTPolicy checkpoint format benchmark/policies/tianyi2_act_policy.py's
Tianyi2ActPolicy does (this file's _load_model is a deliberate near-duplicate
of that one, per Spec-02 S3.1 -- reusing Tianyi2ActPolicy directly would put
its internal order-1->order-2 reorder on the wrong side of the Labimus schema
boundary and make ArenaObservationAdapter dead code for this policy, the same
issue Pi0LabimusPolicy's docstring already documents for pi0).

_run_model's output is an absolute order-1 joint-position chunk -- the same
semantics the HDF5->LeRobot converter's action[t]=state[t+1] training target
uses (Spec-02 S2.2) -- never reinterpreted as a delta or current-state
correction anywhere in this class or LerobotChunkLabimusPolicy.

ACTPolicy.predict_action_chunk is queue-free (unlike DiffusionPolicy's -- see
dp_labimus_policy.py): it reads directly off the preprocessed batch, no
populate_queues/OBS_IMAGES stacking needed.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from labimus.interfaces.observation import LabimusObservation
from labimus.policies.lerobot_chunk_labimus_policy import LerobotChunkLabimusPolicy


class ActLabimusPolicy(LerobotChunkLabimusPolicy):
    name = "act_labimus"

    # Matches Tianyi2ActPolicy's defaults exactly so the same checkpoint
    # behaves identically on the Arena-native and Labimus-wrapped paths.
    TEMPORAL_AGG: bool = True
    ACTION_HORIZON: int = 1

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

        # `loaded` is a test-only injection point; production callers never pass
        # it, so the real checkpoint load always runs for them.
        if loaded is not None:
            (self._policy, self._preprocessor, self._postprocessor,
             self._image_feature_keys, self._img_h, self._img_w) = loaded
        else:
            self._load_model()
        from benchmark.policies.act_schedule import apply_act_schedule
        apply_act_schedule(
            self, getattr(self._policy, "config", None),
            temporal_agg_set=temporal_agg is not None,
            horizon_set=action_horizon is not None,
        )

        super().__init__()

    def _load_model(self) -> None:
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )
        from lerobot.utils.constants import OBS_IMAGES

        from lerobot.policies.act.configuration_act import ACTConfig
        from labimus.policies.checkpoint_config import load_local_config
        config = load_local_config(self.model_path, ACTConfig, "act")
        policy = ACTPolicy.from_pretrained(str(self.model_path), config=config).eval().to(self.device)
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

        print(f"[ActLabimusPolicy] Loaded lerobot ACTPolicy from {self.model_path}")
        print(f"[ActLabimusPolicy] image_features={image_feature_keys} resolution={img_w}x{img_h} "
              f"chunk_size={cfg.chunk_size} n_action_steps={cfg.n_action_steps}")

    def _reset_model_state(self) -> None:
        self._policy.reset()

    def _run_model(self, observation: LabimusObservation) -> np.ndarray:
        """One ACT forward pass; returns (chunk_size, 26) numpy, order-1, real units."""
        obs_dict = self._build_lerobot_observation(observation)
        processed = self._preprocessor(obs_dict)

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
