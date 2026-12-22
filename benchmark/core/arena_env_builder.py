from __future__ import annotations

import argparse
from typing import Any

from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse
from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

from benchmark.core.recorder_context import rebind_metric_recorder_contexts


class BenchmarkArenaEnvBuilder(ArenaEnvBuilder):
    """Benchmark-local Arena env builder that avoids importing Arena embodiment packages."""

    def __init__(
        self,
        arena_env: IsaacLabArenaEnvironment,
        cfg: ArenaEnvBuilderCfg | argparse.Namespace,
        hydra_overrides: list[str] | None = None,
    ):
        if isinstance(cfg, argparse.Namespace):
            cfg = arena_env_builder_cfg_from_argparse(cfg)
        super().__init__(arena_env, cfg, hydra_overrides)

    def compose_manager_cfg(self) -> tuple[Any, dict[str, Any]]:
        env_cfg, env_kwargs = super().compose_manager_cfg()
        task = self.arena_env.task
        metrics = task.get_metrics() if task is not None else None
        recorders = getattr(env_cfg, "recorders", None)
        rebind_metric_recorder_contexts(metrics, recorders)
        return env_cfg, env_kwargs
