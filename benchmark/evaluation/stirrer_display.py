"""Drive the task-109 speed display during evaluation and record its reading."""

from __future__ import annotations

from typing import Any

from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from isaaclab.utils.configclass import configclass

import torch

from benchmark.evaluation.motor_reading import motor_rpm_fields
from benchmark.evaluation.sop.episode_log import compute_mean
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.metric_term_cfg import MetricTermCfg


class StirrerDisplayRecorder(RecorderTerm):
    """Update the collection stirrer behavior after each physics step.

    ``record_post_step`` runs after the step that moved the knob and before
    ``record_pre_reset`` writes the episode row, so the logged rpm is the
    reading on screen when the episode ends.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.name = cfg.name
        self.task_name = cfg.task_name
        self.context = cfg.context if cfg.context is not None else {}
        self._behavior: Any = None

    def _behavior_ready(self):
        if self._behavior is None:
            from benchmark.collection.runtime_behaviors import create_runtime_behavior

            self._behavior = create_runtime_behavior(self.task_name, self._env)
        return self._behavior

    def record_post_step(self):
        behavior = self._behavior_ready()
        behavior.update()
        self._env._stirrer_reading = motor_rpm_fields(behavior.displayed_motor_rpm())
        return None, None

    def record_pre_reset(self, env_ids):
        fields = getattr(self._env, "_stirrer_reading", None)
        if fields is None:
            return None, None
        self.context.update(fields)
        return self.name, torch.tensor(
            [float(fields["motor_rpm_pass"])], dtype=torch.float32, device=self._env.device
        )

    def record_post_reset(self, env_ids):
        self._behavior_ready().reset()
        return None, None


@configclass
class StirrerDisplayRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = StirrerDisplayRecorder
    name: str = "stirrer_display"
    task_name: str = ""
    context: Any = None


class StirrerDisplayMetric(MetricBase):
    recorder_term_name = "stirrer_display"

    def __init__(self, task_name: str, context: dict[str, Any] | None = None):
        self.task_name = task_name
        self.context = context or {}
        self.name = "motor_rpm_pass"

    def get_recorder_term_cfg(self) -> RecorderTermCfg:
        cfg = StirrerDisplayRecorderCfg(name=self.recorder_term_name, task_name=self.task_name)
        cfg.context = self.context
        return cfg

    def get_metric_term_cfg(self) -> MetricTermCfg:
        return MetricTermCfg(
            compute_metric_func=compute_mean,
            params={},
            recorder_term_name=self.recorder_term_name,
        )
