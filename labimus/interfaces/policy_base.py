# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""LabimusPolicy: the model-facing interface every Labimus model wraps.

Deliberately independent of Arena's PolicyBase (isaaclab_arena.policy.policy_base) --
this ABC never sees ``env`` or a gym observation dict, only the Labimus schema. The
Arena-facing bridge is ``labimus.bridge.labimus_arena_policy.LabimusArenaPolicy``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from labimus.interfaces.observation import LabimusObservation, TaskContext
from labimus.interfaces.policy_output import PolicyOutput


class LabimusPolicy(ABC):
    @abstractmethod
    def reset(self, task_context: TaskContext) -> None:
        """Called once at rollout start and once per episode boundary thereafter."""
        raise NotImplementedError

    @abstractmethod
    def get_action(self, observation: LabimusObservation) -> PolicyOutput:
        """Called once per env step."""
        raise NotImplementedError
