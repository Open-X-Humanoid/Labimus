# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Shared chunk-replay / temporal-aggregation machinery for TianYi2's
lerobot-native policies (ACT, DP).

Factored out after ``tianyi2_act_policy.py`` and ``tianyi2_dp_policy.py``
turned out ~150 near-identical lines each: state building, image assembly,
chunk-replay/temporal-agg bookkeeping, and the ``get_action``/order1-order2/
``num_envs=1`` boundary are policy-agnostic. Only checkpoint loading
(``_load_model``) and the per-step model call (``_run_model``) genuinely
differ between ACT (queue-free ``predict_action_chunk``) and DP (needs
``populate_queues``/``OBS_IMAGES`` stacking) -- those two stay in each
subclass. Matches this codebase's existing precedent for chunk-based
policies: ``isaaclab_arena/policy/remote_policy_base.py``'s
``RemoteChunkReplayPolicy`` mixin factors the shared chunk-replay bookkeeping
out from policy-specific ``_fetch_action_chunk``, leaving
``tianyi2_pi0_policy.py`` a thin subclass.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np
import torch

from isaaclab_arena.policy.policy_base import PolicyBase

from benchmark.configs.tianyi2_hands import action_dim_from_policy, hand_for_action_dim, hand_spec
from benchmark.utils import joint_reorder as jr
from labimus.training.image_contract import uses_saved_resize


class Tianyi2LerobotChunkPolicyBase(PolicyBase):
    """Shared base for TianYi2's lerobot-native ACT/DP policies.

    Subclasses must define class attributes ``TEMPORAL_AGG: bool`` and
    ``ACTION_HORIZON: int`` (their own defaults), and implement:

    - ``_load_model(self)``: loads the wrapped lerobot policy + pre/post
      processor pipeline; must also set ``self._image_feature_keys`` (ordered
      list of ``observation.images.*`` keys, in checkpoint training order),
      ``self._img_h``, ``self._img_w``. Returns
      ``(policy, preprocessor, postprocessor)``.
    - ``_run_model(self, obs, env) -> np.ndarray``: one model forward pass;
      returns ``(chunk, 26)`` order-1 actions in real (denormalized) units.

    Args (constructor, shared by all subclasses):
        model_path: HF ``from_pretrained``-style checkpoint directory
            (``config.json``, ``model.safetensors``, ``policy_preprocessor.json``,
            ``policy_postprocessor.json``).
        device: torch device string.
        camera_names: Arena ``camera_obs`` short names, positionally aligned
            with the checkpoint's own ordered image features. Only needed
            when an Arena camera's short name differs from what the
            checkpoint was trained with; must have exactly one entry per
            checkpoint image feature, in the checkpoint's training order.
            Defaults to the checkpoint's own short names unchanged.
        temporal_agg: whether to use temporal-aggregation (query every step,
            exp-weighted blend: ``exp(-m*i)``, ``m=0.01``) vs. chunk-replay
            (query every ``action_horizon`` steps). ``None`` keeps the
            subclass's own default.
        action_horizon: chunk-replay re-query interval. ``None`` keeps the
            subclass's own default.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        camera_names: list[str] | None = None,
        temporal_agg: bool | None = None,
        action_horizon: int | None = None,
    ) -> None:
        super().__init__(config=None)
        self.model_path = model_path
        self.device = device
        if temporal_agg is not None:
            self.TEMPORAL_AGG = temporal_agg
        if action_horizon is not None:
            self.ACTION_HORIZON = action_horizon

        self._order1_cols: list[int] | None = None
        self._policy, self._preprocessor, self._postprocessor = self._load_model()
        self.action_dim = action_dim_from_policy(self._policy)
        spec = hand_spec(hand_for_action_dim(self.action_dim))
        self.hand_dof = spec["hand_dof"]
        self.joint_names = list(spec["joint_names"])
        if type(self).name == "tianyi2_act":
            from benchmark.policies.act_schedule import apply_act_schedule
            apply_act_schedule(
                self, getattr(self._policy, "config", None),
                temporal_agg_set=temporal_agg is not None,
                horizon_set=action_horizon is not None,
            )

        # self._image_feature_keys is fixed by the checkpoint's own training
        # order (set in _load_model) -- it is what OBS_IMAGES stacking in a
        # DP-style _run_model keys off of. CAM_NAMES is a positionally-aligned
        # list of which Arena camera_obs short name to read pixels from for
        # each of those feature slots; overriding it must never reorder them.
        if camera_names is not None:
            assert len(camera_names) == len(self._image_feature_keys), (
                f"camera_names must have exactly {len(self._image_feature_keys)} "
                f"entries (one per checkpoint image feature, in training order "
                f"{self._image_feature_keys}); got {camera_names}"
            )
            self.CAM_NAMES = list(camera_names)
        else:
            # Dataset feature "head" is the TianYi2 camera_head sensor.
            # Explicit camera_names stay as given and keep checkpoint order.
            self.CAM_NAMES = [
                "camera_head" if cam == "head" else cam
                for cam in (k.rsplit(".", 1)[-1] for k in self._image_feature_keys)
            ]

        self._init_buffers()

    # --- subclass hooks ---

    def _load_model(self):
        raise NotImplementedError

    def _run_model(self, obs: dict[str, Any], env: Any) -> np.ndarray:
        raise NotImplementedError

    def _observe(self, obs: dict[str, Any], env: Any) -> None:
        """Update model history once per control step, including chunk replay."""
        pass

    # --- shared buffer lifecycle ---

    def _init_buffers(self):
        self.t = -1
        self._policy.reset()  # rebuilds the wrapped lerobot policy's own queues/action buffer
        if self.TEMPORAL_AGG:
            self._pred_history: deque = deque()
        else:
            self._chunk_buf: np.ndarray | None = None
            self._chunk_start_t: int = 0

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._init_buffers()

    # --- obs pre-processing ---

    def _build_state(self, env: Any, observation: dict[str, Any]) -> torch.Tensor:
        """Build the (num_envs, 26) order-1 policy state tensor.

        # TODO(decision-1): implements decision-1 option A -- all 26 dims
        (7 l_arm + 6 l_hand + 7 r_arm + 6 r_hand) are read straight from the
        simulated ``observation["policy"]["robot_joint_pos"]``, with no
        special-casing of the hand dims.

        The old ZMQ-era code instead overwrote the 12 hand dims with the
        policy's own last *commanded* action, seeded on the first frame from
        a per-task HOME table. Its stated reason: "EE joints without USD
        position drives are physically stuck at 0 in sim, so measured obs is
        wrong." That premise does not hold on x-Arena: n1 gating measured the
        6 driven hand joints per side (thumb_metacarpal, thumb_proximal,
        index_proximal, middle_proximal, ring_proximal, pinky_proximal) at
        stiffness=1e5, damping=1e3 -- high-stiffness position drives that
        track commanded targets, not free joints stuck at 0. So there is no
        "physically stuck" hand state to work around here, and reading sim
        directly avoids carrying hidden per-task state into this port.
        Revisit this method if decision-1 is later resolved to option B/C
        (last-commanded-action hand state) instead.
        """
        robot = env.unwrapped.scene["robot"]
        if self._order1_cols is None:
            names = getattr(self, "joint_names", None) or hand_spec("h2")["joint_names"]
            ids, _ = robot.find_joints(names, preserve_order=True)
            self._order1_cols = list(ids)
        joint_pos = observation["policy"]["robot_joint_pos"]  # (N, 53)
        return joint_pos[:, self._order1_cols]  # (N, 26) order-1

    def _build_observation(self, obs: dict[str, Any], env: Any) -> dict[str, torch.Tensor]:
        """Assemble one lerobot-format observation frame (no batch dim -- the
        preprocessor pipeline adds it), mirroring xlerobot's
        ``build_lerobot_observation``."""
        state_t = self._build_state(env, obs)[0].detach()
        state_t = state_t.float().cpu()
        if state_t.shape != (self.action_dim,) or not torch.isfinite(state_t).all():
            raise ValueError(f"observation.state must be finite with shape ({self.action_dim},)")
        out: dict[str, torch.Tensor] = {"observation.state": state_t}
        for feature_key, cam in zip(self._image_feature_keys, self.CAM_NAMES):
            frame = obs["camera_obs"][f"{cam}_rgb"][0].detach().cpu().numpy()  # (H, W, 3) uint8 RGB
            # Let new checkpoint processors resize the raw RGB exactly as in training.
            if not uses_saved_resize(self._preprocessor) and frame.shape[:2] != (self._img_h, self._img_w):
                frame = cv2.resize(frame, (self._img_w, self._img_h))  # cv2.resize takes (W, H)
            img_chw = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            out[feature_key] = img_chw
        return out

    # --- main inference ---

    def _infer_chunk_replay(self, obs: dict[str, Any], t: int, env: Any) -> np.ndarray:
        if self._chunk_buf is None or (t - self._chunk_start_t) >= self.ACTION_HORIZON:
            self._chunk_buf = self._run_model(obs, env)
            self._chunk_start_t = t
        idx = min(t - self._chunk_start_t, len(self._chunk_buf) - 1)
        return self._chunk_buf[idx]

    def _infer_temporal_agg(self, obs: dict[str, Any], t: int, env: Any) -> np.ndarray:
        all_actions = self._run_model(obs, env)  # (chunk, 26)
        chunk = len(all_actions)
        self._pred_history.append((t, all_actions))
        while self._pred_history and t - self._pred_history[0][0] >= chunk:
            self._pred_history.popleft()

        actions_for_t = []
        for base_t, pred in self._pred_history:
            offset = t - base_t
            if 0 <= offset < len(pred):
                actions_for_t.append(pred[offset])
        if not actions_for_t:
            return all_actions[0]

        actions_for_t = np.array(actions_for_t)
        k = 0.01
        weights = np.exp(-k * np.arange(len(actions_for_t)))
        weights /= weights.sum()
        return (actions_for_t * weights[:, np.newaxis]).sum(0)

    def infer(self, obs: dict[str, Any], env: Any) -> np.ndarray:
        """Run one policy step; returns the (26,) order-1 action in real units
        (lerobot's postprocessor already denormalized it)."""
        self.t += 1
        self._observe(obs, env)
        if self.TEMPORAL_AGG:
            return self._infer_temporal_agg(obs, self.t, env)
        return self._infer_chunk_replay(obs, self.t, env)

    def get_action(self, env: Any, observation: dict[str, Any]) -> torch.Tensor:
        num_envs = env.unwrapped.num_envs
        assert num_envs == 1, (
            f"{type(self).__name__} only supports num_envs=1: the chunk / "
            "temporal-aggregation buffers and the wrapped lerobot policy's own "
            f"observation queues are single-instance state; got num_envs={num_envs}."
        )
        action_o1 = self.infer(observation, env)      # (26,) order-1
        action_o2 = jr.order1_to_order2(action_o1, hand_dof=self.hand_dof)
        action_t = torch.tensor(action_o2, dtype=torch.float32, device=env.unwrapped.device)
        return action_t.unsqueeze(0).repeat(num_envs, 1)  # (num_envs, 26)
