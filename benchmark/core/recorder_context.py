# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for preserving shared dict identity through Arena recorder cfg assembly."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaaclab_arena.metrics.metric_base import MetricBase


def rebind_metric_recorder_contexts(
    metrics: list[MetricBase] | None,
    recorder_manager_cfg: Any,
) -> None:
    """Rebind live metric context dicts onto nested recorder term cfgs.

    Isaac Lab ``@configclass`` deep-copies mutable field defaults when
    ``metrics_to_recorder_manager_cfg`` / ``combine_configclass_instances`` build
    ``RecorderManagerCfg``, breaking shared-context semantics needed when a policy
    mutates the same dict in place between episodes (``SopEpisodeLogRecorder``).
    """
    if not metrics or recorder_manager_cfg is None:
        return
    for metric in metrics:
        context = getattr(metric, "context", None)
        if context is None:
            continue
        term_cfg = getattr(recorder_manager_cfg, metric.name, None)
        if term_cfg is not None and hasattr(term_cfg, "context"):
            term_cfg.context = context
