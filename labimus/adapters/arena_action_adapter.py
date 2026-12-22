# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""LabimusAction/PolicyOutput.actions (order-1) -> Arena action tensor (order-2).

Pure format conversion. Deliberately does NOT truncate a chunk to
execution_horizon steps -- that is the policy/chunk-executor's job (Spec-01 §2),
kept out of here so ACT/DP/π0's differing chunk semantics never leak into this
adapter. ``joint_reorder.order1_to_order2`` stays the single source of truth for
the reorder; this file never re-implements the slicing.
"""
from __future__ import annotations

import torch

from benchmark.utils import joint_reorder as jr


class ArenaActionAdapter:
    def __init__(self, hand: str = "h2") -> None:
        from benchmark.configs.tianyi2_hands import hand_spec
        spec = hand_spec(hand)
        self.action_dim = spec["action_dim"]
        self.hand_dof = spec["hand_dof"]

    def to_arena_action(self, action_order1: torch.Tensor) -> torch.Tensor:
        """Single-step order-1 (26,) -> Arena order-2 (1, 26), num_envs==1 only."""
        assert action_order1.shape == (self.action_dim,), (
            f"ArenaActionAdapter (Spec-01) only handles a single-step order-1 action of "
            f"shape ({self.action_dim},); got {tuple(action_order1.shape)}. Chunk execution "
            "belongs to the policy, not this adapter (Spec-01 §2)."
        )
        order1_np = action_order1.detach().cpu().numpy()
        order2_np = jr.order1_to_order2(order1_np, hand_dof=self.hand_dof)
        return torch.from_numpy(order2_np).to(dtype=torch.float32).unsqueeze(0)
