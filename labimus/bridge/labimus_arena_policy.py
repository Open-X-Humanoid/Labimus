# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Bridges Arena's PolicyBase contract to a LabimusPolicy.

ArenaObservationAdapter -> LabimusPolicy.get_action -> ArenaActionAdapter, the
data flow in Spec-01 §2/§4. This is the only thing rollout_policy
(isaaclab_arena.evaluation.policy_runner) ever calls.

Call-order note: rollout_policy calls reset() BEFORE set_task_description(), so
the very first reset() happens before the instruction is known. This class holds
one mutable TaskContext for the whole rollout and passes the SAME object (by
reference) to inner_policy.reset() every time; set_task_description mutates that
object's .instruction field in place, so by the time get_action() is first
called (always after set_task_description(), per rollout_policy's own order)
the inner policy already sees the right instruction.
"""
from __future__ import annotations

from typing import Any

import torch

from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from labimus.adapters.arena_action_adapter import ArenaActionAdapter
from labimus.adapters.arena_observation_adapter import ArenaObservationAdapter
from labimus.interfaces.observation import TaskContext
from labimus.interfaces.policy_base import LabimusPolicy


class LabimusArenaPolicy(PolicyBase):
    def __init__(
        self,
        inner_policy: LabimusPolicy,
        obs_adapter: ArenaObservationAdapter,
        action_adapter: ArenaActionAdapter,
        task_id: str,
        latency_sink: dict | None = None,
    ) -> None:
        super().__init__(PolicyCfg())
        self._inner_policy = inner_policy
        self._obs_adapter = obs_adapter
        self._action_adapter = action_adapter
        self._latency_sink = latency_sink
        self.task_description: str | None = None
        self._task_context = TaskContext(task_id=task_id, instruction=None)
        self._steps = self._inferences = 0
        self._latency_total = 0.0

    def set_task_description(self, task_description: str | None) -> str:
        result = super().set_task_description(task_description)
        self._task_context.instruction = result
        return result

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._steps = self._inferences = 0
        self._latency_total = 0.0
        self._inner_policy.reset(self._task_context)

    def get_action(self, env: Any, observation: dict[str, Any]) -> torch.Tensor:
        labimus_obs = self._obs_adapter.to_labimus_observation(observation, env, self._task_context)
        output = self._inner_policy.get_action(labimus_obs)
        output.validate(dimension=getattr(self._inner_policy, "action_dim", output.actions.shape[-1]))
        if self._latency_sink is not None and output.aux:
            self._steps += 1
            if output.aux.get("did_fetch", True):
                self._inferences += 1
                self._latency_total += float(output.aux.get("latency_ms") or 0)
                self._latency_sink["inference_latency_ms"] = output.aux.get("latency_ms")
            self._latency_sink["action_latency_ms"] = output.aux.get("latency_ms")
            self._latency_sink["action_chunk_shape"] = list(output.aux.get("chunk_shape") or [])
            self._latency_sink["execution_horizon"] = output.aux.get("execution_horizon")
            self._latency_sink["prediction_horizon"] = output.aux.get(
                "prediction_horizon", (output.aux.get("chunk_shape") or [None])[0])
            self._latency_sink["episode_steps"] = self._steps
            self._latency_sink["inference_count"] = self._inferences
            self._latency_sink["mean_inference_latency_ms"] = self._latency_total / self._inferences if self._inferences else None
            dt = getattr(env.unwrapped, "step_dt", None)
            self._latency_sink["inference_frequency_hz"] = self._inferences / (self._steps * dt) if dt else None
        return self._action_adapter.to_arena_action(output.actions)

    def close(self) -> None:
        close = getattr(self._inner_policy, "close", None)
        if close is not None:
            close()
