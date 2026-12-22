# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic observation schema (Labimus v1 Spec-01 §3).

``LabimusObservation.state`` is always order-1: [l_arm(7)|l_hand(6)|r_arm(7)|r_hand(6)],
see ``benchmark/utils/joint_reorder.py`` for the canonical definition. ``images`` only
has a ``"head"`` key today because TianYi2 collection only records ``camera_head`` --
wrist cameras are not fabricated here even though the field name is generic.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TaskContext:
    """Identifies what the policy is being asked to do right now.

    Mutable and shared by reference between ``LabimusArenaPolicy`` and the wrapped
    ``LabimusPolicy`` for the lifetime of one eval_tianyi2.py run: ``instruction`` is
    filled in once (via ``LabimusArenaPolicy.set_task_description``, called once by
    ``rollout_policy`` right after the first ``env.reset()``) and both sides see the
    same object afterward -- see labimus_arena_policy.py's docstring for why this
    matters given the reset()-before-set_task_description() call order.
    """

    task_id: str
    instruction: str | None = None
    step_id: str | None = None
    workflow_id: str | None = None
    mode: str = "atomic"


@dataclass
class LabimusObservation:
    """One env step's observation, already order-1 and already Labimus-shaped."""

    images: dict[str, torch.Tensor]
    state: torch.Tensor
    task: TaskContext
    timestamp: float | None = None
