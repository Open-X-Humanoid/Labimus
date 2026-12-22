# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Labimus-schema wrapper around the TianYi2 pi0/pi05 remote server.

Deliberately does NOT delegate to Tianyi2Pi0RemotePolicy.get_action(env, obs)
(Spec-01 §4's original sketch): that method needs `env` (LabimusPolicy.get_action
does not take one) and internally reorders its returned chunk order-1 -> order-2
before ever handing control back, which would put the order-2 conversion on the
wrong side of the Labimus schema boundary (ArenaActionAdapter's job per Spec-01
§2) and would make ArenaObservationAdapter dead code (Tianyi2Pi0RemotePolicy
builds its own request straight from the raw Arena dict via
Tianyi2Pi0Adapter.extract).

Instead, this class reuses exactly the two reusable, embodiment-specific pieces
of the existing pi0 integration -- Tianyi2Pi0Adapter.pack_request (wire format)
and Tianyi2Observation (the dataclass it expects) -- plus the contract-checked
TianyiWebsocketClient transport, and reimplements RemoteChunkReplayPolicy's
cache-and-replay loop (single-env, order-1 space, no reorder) so the order-1 <->
order-2 boundary lands exactly at ArenaActionAdapter, matching every other model
this schema is meant to support.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from benchmark.policies.tianyi2_pi0_adapter import Tianyi2Observation, Tianyi2Pi0Adapter
from benchmark.utils import joint_reorder as jr
from labimus.policies.openpi_transport import TianyiWebsocketClient
from labimus.interfaces.observation import LabimusObservation, TaskContext
from labimus.interfaces.policy_base import LabimusPolicy
from labimus.interfaces.policy_output import PolicyOutput


class Pi0LabimusPolicy(LabimusPolicy):
    def __init__(
        self,
        remote_host: str,
        remote_port: int,
        policy_variant: str = "pi05",
        ping_interval: float | None = 20.0,
        ping_timeout: float | None = 20.0,
        client: Any | None = None,
        hand: str = "h2",
        connect_timeout: float = 30.0,
        inference_timeout: float = 120.0,
    ) -> None:
        self._adapter = Tianyi2Pi0Adapter(hand=hand)
        self.action_dim = self._adapter.action_dim
        if policy_variant not in self._adapter.open_loop_horizon_by_variant:
            raise ValueError(
            f"Unknown policy_variant {policy_variant!r}; known: "
            f"{sorted(self._adapter.open_loop_horizon_by_variant)}"
            )
        self._open_loop_horizon = self._adapter.open_loop_horizon_by_variant[policy_variant]
        # Production transport checks the TianYi2 contract and bounds connection/reply waits.
        self._client = client if client is not None else TianyiWebsocketClient(
            host=remote_host, port=remote_port, variant=policy_variant,
            ping_interval=ping_interval, ping_timeout=ping_timeout, hand=hand,
            connect_timeout=connect_timeout, inference_timeout=inference_timeout,
        )
        self._cached_chunk: np.ndarray | None = None  # order-1, (open_loop_horizon, action_dim)
        self._chunk_shape: tuple[int, ...] | None = None
        self._next_step = 0
        self._task_context: TaskContext | None = None

    def reset(self, task_context: TaskContext) -> None:
        self._task_context = task_context
        self._cached_chunk = None
        self._chunk_shape = None
        self._next_step = 0

    def get_action(self, observation: LabimusObservation) -> PolicyOutput:
        if self._task_context is None:
            raise RuntimeError("call reset(task_context) before get_action()")
        instruction = self._task_context.instruction
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Pi0LabimusPolicy requires a non-empty TaskContext.instruction")

        did_fetch = self._cached_chunk is None or self._next_step >= self._open_loop_horizon
        t0 = time.monotonic()
        if did_fetch:
            if (not isinstance(observation.state, torch.Tensor) or observation.state.shape != (self.action_dim,)
                    or not torch.isfinite(observation.state).all()):
                raise ValueError(f'Expected finite state of shape ({self.action_dim},)')
            head = observation.images.get('head')
            if (not isinstance(head, torch.Tensor) or head.dtype != torch.uint8
                    or head.ndim != 3 or head.shape[0] != 3 or min(head.shape) == 0):
                raise ValueError('Expected head image as nonempty CHW RGB uint8')
            extracted = Tianyi2Observation(
                state=observation.state.detach().cpu().numpy().astype(np.float32),
                head_image=head.detach().cpu().numpy(),
            )
            request = self._adapter.pack_request(extracted, instruction)
            response = self._client.infer(request)
            if not isinstance(response, dict) or "actions" not in response:
                raise ValueError("Pi0 response must contain actions")
            chunk = np.asarray(response["actions"], dtype=np.float32)
            if chunk.ndim != 2 or chunk.shape[1] != self.action_dim:
                raise ValueError(
                f"expected actions of shape (H, {self.action_dim}); got {chunk.shape}"
                )
            if chunk.shape[0] != self._open_loop_horizon or not np.isfinite(chunk).all():
                raise ValueError(
                f"server returned invalid action chunk: shape={chunk.shape}, finite={np.isfinite(chunk).all()}"
                )
            self._chunk_shape = tuple(chunk.shape)
            self._cached_chunk = chunk.copy()
            self._next_step = 0
        latency_ms = (time.monotonic() - t0) * 1000.0

        step_action = self._cached_chunk[self._next_step].copy()
        self._next_step += 1

        return PolicyOutput(
            actions=torch.from_numpy(step_action),
            aux={
                "latency_ms": latency_ms,
                "chunk_shape": self._chunk_shape,
                "execution_horizon": self._open_loop_horizon,
                "did_fetch": did_fetch,
            },
        ).validate(dimension=self.action_dim)

    def get_server_metadata(self):
        return self._client.metadata

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
            return

        # openpi's WebsocketClientPolicy has no public close(), so close its
        # underlying connection directly as a pragmatic lifecycle workaround.
        websocket = getattr(self._client, "_ws", None)
        websocket_close = getattr(websocket, "close", None)
        if callable(websocket_close):
            websocket_close()
