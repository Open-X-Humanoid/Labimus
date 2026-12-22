# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""LerobotChunkLabimusPolicy: shared chunk-replay / temporal-aggregation
scheduling for lerobot-native chunk-producing policies (ACT, DP), at the
Labimus schema boundary. This is the "ActionChunkExecutor" from the original
Labimus v1 design doc's S6, ported from
benchmark/policies/tianyi2_lerobot_policy_base.py's
Tianyi2LerobotChunkPolicyBase (which does the equivalent scheduling for the
Arena-native ACT/DP classes) to operate on LabimusObservation -> PolicyOutput
instead of Arena's raw (env, obs_dict) -> torch.Tensor. See Spec-02 S3.2 for
the full design rationale.

This class never redefines Spec-01's get_action()/PolicyOutput contract:
get_action() always returns exactly one single-step (26,) order-1 action --
the [H, 26] chunk _run_model() returns only ever lives inside this class's
own scheduling state (self._chunk_buf / self._pred_history), the same way
Pi0LabimusPolicy's self._cached_chunk works. The chunk's shape is exposed via
PolicyOutput.aux["chunk_shape"] for latency/logging instrumentation only
(mirroring Pi0LabimusPolicy exactly), never as something ArenaActionAdapter
converts.

Never imports benchmark.utils.joint_reorder's order1_to_order2/order2_to_order1
-- everything here stays in order-1 space; ArenaActionAdapter remains the sole
order-1 -> order-2 conversion point, downstream of this class's PolicyOutput.
"""
from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np
import torch

from benchmark.utils import joint_reorder as jr
from labimus.interfaces.observation import LabimusObservation, TaskContext
from labimus.interfaces.policy_base import LabimusPolicy
from labimus.interfaces.policy_output import PolicyOutput
from labimus.training.image_contract import uses_saved_resize


class LerobotChunkLabimusPolicy(LabimusPolicy):
    """Shared base for Labimus-schema ACT/DP policies.

    Subclasses must, before calling ``super().__init__()``:
      - define class attrs ``TEMPORAL_AGG: bool`` and ``ACTION_HORIZON: int``
        (their own defaults; instance-overridable, see ``ActLabimusPolicy``/
        ``DpLabimusPolicy``'s constructors),
      - set ``self._image_feature_keys`` (must be a single-entry list -- this
        spec's real data only has one camera, ``camera_head``; see Spec-02
        S2.1/S3.3 for why a speculative multi-camera schema is deliberately
        not built here), ``self._img_h``, ``self._img_w`` (the checkpoint's
        trained resolution),
      - and implement ``_run_model(self, observation: LabimusObservation) ->
        np.ndarray``: one model forward pass, returning ``(chunk, 26)`` order-1
        actions in real (denormalized) units.

    Checkpoint loading (``_load_model``) is entirely a subclass concern this
    base never touches -- different models need different loaded-object
    shapes (see each subclass's own docstring for exactly what its
    ``_load_model`` sets).
    """

    TEMPORAL_AGG: bool
    ACTION_HORIZON: int

    def __init__(self) -> None:
        assert len(self._image_feature_keys) == 1, (
            f"{type(self).__name__} only supports a single camera (head) checkpoint "
            f"-- Spec-02 does not build a speculative multi-camera schema; got "
            f"image_feature_keys={self._image_feature_keys}"
        )
        self._task_context: TaskContext | None = None
        if not hasattr(self, "action_dim"):
            self.action_dim = jr.ACTION_DIM
        self._init_buffers()

    def _build_lerobot_observation(self, observation: LabimusObservation) -> dict[str, torch.Tensor]:
        """LabimusObservation.state/images['head'] -> one lerobot-format
        observation frame (no batch dim -- the preprocessor pipeline adds
        it). Mirrors Tianyi2LerobotChunkPolicyBase._build_observation's real-
        units/HWC/CHW handling exactly, since LabimusObservation carries the
        same raw material (order-1 state, uint8 CHW head image) that method
        reads off the raw Arena obs dict via ArenaObservationAdapter --
        preprocessing must stay identical to what the checkpoint was trained
        with (Spec-02's engineering requirement #5)."""
        state_t = observation.state.to(dtype=torch.float32).cpu()
        if state_t.shape != (self.action_dim,) or not torch.isfinite(state_t).all():
            raise ValueError(f"observation.state must be finite with shape ({self.action_dim},)")
        head = observation.images["head"].cpu().numpy()  # (3, H, W) uint8 CHW
        frame = head.transpose(1, 2, 0)  # -> (H, W, 3) uint8 HWC
        # New checkpoints own their resize. Keep the historical OpenCV path
        # only for checkpoints without the serialized image processor.
        if not uses_saved_resize(self._preprocessor) and frame.shape[:2] != (self._img_h, self._img_w):
            frame = cv2.resize(frame, (self._img_w, self._img_h))  # cv2.resize takes (W, H)
        img_chw = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        return {"observation.state": state_t, self._image_feature_keys[0]: img_chw}

    def _run_model(self, observation: LabimusObservation) -> np.ndarray:
        raise NotImplementedError

    def _observe(self, observation: LabimusObservation) -> None:
        """Update model history once per control step, including chunk replay."""
        pass

    def _reset_model_state(self) -> None:
        """Clear subclass-owned model history; the scheduling base is model-agnostic."""
        pass

    def _init_buffers(self) -> None:
        self._t = -1
        if self.TEMPORAL_AGG:
            self._pred_history: deque = deque()
        else:
            self._chunk_buf: np.ndarray | None = None
            self._chunk_start_t: int = 0

    def reset(self, task_context: TaskContext) -> None:
        self._task_context = task_context
        self._reset_model_state()
        self._init_buffers()

    def _assert_valid_chunk(self, chunk: np.ndarray) -> None:
        assert chunk.ndim == 2 and chunk.shape[1] == self.action_dim, (
            f"{type(self).__name__}._run_model must return (H, {self.action_dim}); got "
            f"{getattr(chunk, 'shape', type(chunk))}"
        )

    def _infer_chunk_replay(self, observation: LabimusObservation, t: int) -> tuple[np.ndarray, tuple[int, int], bool]:
        did_fetch = self._chunk_buf is None or (t - self._chunk_start_t) >= self.ACTION_HORIZON
        if did_fetch:
            chunk = self._run_model(observation)
            self._assert_valid_chunk(chunk)
            self._chunk_buf = chunk
            self._chunk_start_t = t
        idx = min(t - self._chunk_start_t, len(self._chunk_buf) - 1)
        return self._chunk_buf[idx].copy(), tuple(self._chunk_buf.shape), did_fetch

    def _infer_temporal_agg(self, observation: LabimusObservation, t: int) -> tuple[np.ndarray, tuple[int, int], bool]:
        chunk = self._run_model(observation)
        self._assert_valid_chunk(chunk)
        self._pred_history.append((t, chunk))
        while self._pred_history and t - self._pred_history[0][0] >= len(self._pred_history[0][1]):
            self._pred_history.popleft()

        actions_for_t = []
        for base_t, pred in self._pred_history:
            offset = t - base_t
            if 0 <= offset < len(pred):
                actions_for_t.append(pred[offset])
        actions_for_t = np.array(actions_for_t)
        k = 0.01
        weights = np.exp(-k * np.arange(len(actions_for_t)))
        weights /= weights.sum()
        step_action = (actions_for_t * weights[:, np.newaxis]).sum(0)
        return step_action.astype(np.float32), tuple(chunk.shape), True

    def get_action(self, observation: LabimusObservation) -> PolicyOutput:
        assert self._task_context is not None, "call reset(task_context) before get_action()"
        self._t += 1
        t0 = time.monotonic()
        self._observe(observation)
        if self.TEMPORAL_AGG:
            step_action, chunk_shape, did_fetch = self._infer_temporal_agg(observation, self._t)
        else:
            step_action, chunk_shape, did_fetch = self._infer_chunk_replay(observation, self._t)
        latency_ms = (time.monotonic() - t0) * 1000.0
        native_config = getattr(getattr(self, "_policy", None), "config", None)
        # DP predicts config.horizon frames but returns only n_action_steps.
        # Keep model horizon distinct from the returned, executable chunk.
        prediction_horizon = getattr(native_config, "horizon", chunk_shape[0])

        output = PolicyOutput(
            actions=torch.from_numpy(np.ascontiguousarray(step_action, dtype=np.float32)),
            aux={
                "latency_ms": latency_ms,
                "chunk_shape": chunk_shape,
                "prediction_horizon": prediction_horizon,
                "execution_horizon": self.ACTION_HORIZON,
                "did_fetch": did_fetch,
            },
        )
        return output.validate(dimension=self.action_dim)

    def close(self) -> None:
        pass
