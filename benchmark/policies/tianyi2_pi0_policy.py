# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""TianYi2 openpi remote policy.

Thin subclass of ``Pi0RemotePolicy`` that keeps every change out of the upstream
framework and out of the shared collection embodiment:

1. ``__init__`` builds :class:`Tianyi2Pi0Adapter` directly and calls
   ``RemoteChunkReplayPolicy.__init__`` (the grandparent), skipping
   ``Pi0RemotePolicy.__init__``'s ``_resolve_openpi_embodiment_adapter`` step
   (which only knows "droid" and has no injection point for a custom adapter).
2. ``get_action`` resolves the 26-joint index map from the robot on first use.
3. ``_fetch_action_chunk`` reorders the returned chunk from pi0 order 1 to the
   Arena action order 2 (the reorder lives here, not in the embodiment config).
"""
from __future__ import annotations

from typing import Any

from isaaclab_arena_openpi.policy.pi0_remote_policy import (
    Pi0RemotePolicy,
    Pi0RemotePolicyCfg,
    RemoteChunkReplayPolicy,
)

from benchmark.policies.tianyi2_pi0_adapter import Tianyi2Pi0Adapter
from benchmark.utils import joint_reorder as jr


class Tianyi2Pi0RemotePolicy(Pi0RemotePolicy):
    name = "tianyi2_pi0_remote"
    _joint_map_ready = False

    def __init__(self, config: Pi0RemotePolicyCfg, *, hand: str = "h2") -> None:
        adapter = Tianyi2Pi0Adapter(hand=hand)
        assert config.policy_variant in adapter.open_loop_horizon_by_variant, (
            f"Unknown policy_variant {config.policy_variant!r} for adapter"
            f" {type(adapter).__name__}; known: {sorted(adapter.open_loop_horizon_by_variant)}"
        )
        RemoteChunkReplayPolicy.__init__(
            self, config, adapter, adapter.open_loop_horizon_by_variant[config.policy_variant]
        )

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "Tianyi2Pi0RemotePolicy":
        config_dict = dict(config_dict)
        config_dict.pop("openpi_embodiment_adapter", None)  # ignored; we always use tianyi2
        hand = config_dict.pop("hand", "h2")
        return cls(Pi0RemotePolicyCfg(**config_dict), hand=hand)

    def get_action(self, env: Any, observation: dict[str, Any]) -> Any:
        if not self._joint_map_ready:
            self._adapter.set_joint_index_map(env.unwrapped.scene["robot"])
            self._joint_map_ready = True
        return super().get_action(env, observation)

    def _fetch_action_chunk(self, observation: dict[str, Any], env_id: int) -> Any:
        chunk_order1 = super()._fetch_action_chunk(observation, env_id)  # (H, 26) pi0 order 1
        return jr.order1_to_order2(chunk_order1)  # -> Arena action order 2
