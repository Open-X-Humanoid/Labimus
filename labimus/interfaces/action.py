# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic action schema (Labimus v1 Spec-01 §3)."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LabimusAction:
    """order-1 action; shape (26,) for a single step or (H, 26) for a chunk.

    This spec's only policy (``Pi0LabimusPolicy``) always produces a single step;
    the (H, 26) shape is left available for a future model that moves its chunk
    execution logic into the Labimus layer instead of handling it internally.
    """

    action: torch.Tensor
    mode: str = "joint_position"

    def validate(self, dimension: int = 26) -> "LabimusAction":
        if self.mode != "joint_position":
            raise ValueError(f"unsupported Labimus action mode: {self.mode!r}")
        if not isinstance(self.action, torch.Tensor) or self.action.ndim not in (1, 2):
            raise ValueError("action must have shape (D,) or (H,D)")
        if self.action.shape[-1] != dimension or not torch.isfinite(self.action).all():
            raise ValueError("invalid action dimension or non-finite value")
        return self
