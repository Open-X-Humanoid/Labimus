# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""What a LabimusPolicy.get_action() returns (Labimus v1 Spec-01 §3)."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PolicyOutput:
    """order-1 actions; (D,) for this spec's single-step Pi0LabimusPolicy, (H,D)
    reserved for a future chunk-producing model.

    ``world_prediction`` / ``value`` are always ``None`` in this spec (no WAM model
    is wired up yet). ``aux`` carries latency instrumentation only -- see
    ``pi0_labimus_policy.py`` -- never anything the caller needs for correctness.
    """

    actions: torch.Tensor
    world_prediction: object | None = None
    value: torch.Tensor | None = None
    aux: dict | None = None

    def validate(self, dimension: int = 26) -> "PolicyOutput":
        if not isinstance(self.actions, torch.Tensor) or self.actions.ndim not in (1, 2):
            raise ValueError("PolicyOutput.actions must have shape (D,) or (H,D)")
        if self.actions.shape[-1] != dimension or not torch.isfinite(self.actions).all():
            raise ValueError("invalid output dimension or non-finite value")
        return self
