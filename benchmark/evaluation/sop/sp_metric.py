# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Arena metrics for SOP step progress: SP and the per-stage breakdown SP^(k).

Wiring mirrors ``SuccessRateMetric``: a ``RecorderTerm`` captures one value per
episode just before reset, and a module-level compute function averages those
values across episodes.

One ``SopStepTracker`` is shared by all SOP metrics and cached on the env, so the
step chain is advanced exactly once per control step no matter how many metrics
are reported. Only :class:`SopStepProgressMetric` drives it:

* ``record_post_step``  -> advance the tracker
* ``record_pre_reset``  -> emit the episode's SP
* ``record_post_reset`` -> clear the tracker for the reset envs

Stage metrics only read at ``record_pre_reset``. That is safe because
``RecorderManager`` runs ``record_pre_reset`` on *every* term before it runs any
``record_post_reset``, so no stage metric can observe cleared state.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np
import torch

from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from isaaclab.utils.configclass import configclass

from benchmark.evaluation.sop import sp_math
from benchmark.evaluation.sop.step_tracker import SopStepTracker
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.metric_term_cfg import MetricTermCfg

_TRACKER_ATTR = "_sop_step_tracker"


def ensure_sop_tracker(
    env: Any,
    spec: Any,
    predicates: Dict[str, Callable[[Any], torch.Tensor]],
) -> SopStepTracker:
    """Return the env's SOP tracker, creating and caching it on first use."""
    tracker = getattr(env, _TRACKER_ATTR, None)
    if tracker is None:
        tracker = SopStepTracker(
            spec=spec, num_envs=env.num_envs, device=env.device, predicates=predicates
        )
        setattr(env, _TRACKER_ATTR, tracker)
    return tracker


def get_sop_tracker(env: Any) -> SopStepTracker:
    tracker = getattr(env, _TRACKER_ATTR, None)
    if tracker is None:
        raise RuntimeError(
            "No SOP tracker on the env. SopStageProgressMetric requires "
            "SopStepProgressMetric to be reported alongside it -- that metric owns the tracker."
        )
    return tracker


def _episode_dt(env: Any) -> float:
    """Seconds per control step."""
    dt = getattr(env, "step_dt", None)
    if dt is None:
        dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
    return float(dt)


# --------------------------------------------------------------------------- #
#  SP
# --------------------------------------------------------------------------- #


class SopStepProgressRecorder(RecorderTerm):
    """Drives the shared tracker and records each episode's SP."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.name = cfg.name
        self.spec = cfg.spec
        self.predicates = cfg.predicates
        self.settle_seconds = float(getattr(cfg, "settle_seconds", 0.0) or 0.0)
        self.first_reset = True
        ensure_sop_tracker(env, self.spec, self.predicates)

    def record_pre_step(self):
        # Capture restored state before physics moves the object on step one.
        get_sop_tracker(self._env).observe(self._env)
        return None, None

    def record_post_step(self):
        tracker = get_sop_tracker(self._env)
        step_index = getattr(self._env, "episode_length_buf", None)
        if step_index is None:
            step_index = 0
        dt = _episode_dt(self._env)
        # Resetting an episode teleports the robot to its home pose, and that
        # contact shoves scene geometry around before the solver settles -- on the
        # tare scene it drives the balance door past its own threshold for ~16
        # control steps. Scoring during that window hands the step to every policy
        # for free. The original benchmark guarded the same transient with its
        # `start_flag`; this is that guard, expressed in seconds.
        mask = None
        if self.settle_seconds > 0.0:
            settle_steps = int(self.settle_seconds / dt)
            elapsed = torch.as_tensor(step_index, device=tracker.device).reshape(-1)
            mask = elapsed >= settle_steps
        tracker.tick(self._env, step_index, dt, active_mask=mask)
        return None, None

    def record_pre_reset(self, env_ids):
        if self.first_reset:
            self.first_reset = False
            return None, None
        tracker = get_sop_tracker(self._env)
        return self.name, tracker.sp_tensor()[env_ids].clone()

    def record_post_reset(self, env_ids):
        get_sop_tracker(self._env).reset(env_ids)
        return None, None


@configclass
class SopStepProgressRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = SopStepProgressRecorder
    name: str = "sop_sp"
    spec: Any = None
    predicates: Any = None
    settle_seconds: float = 0.0


def compute_mean_step_progress(recorded_metric_data: List[np.ndarray]) -> float:
    """Mean SP across episodes (paper eq:step_progress, averaged over N episodes)."""
    if not recorded_metric_data:
        return 0.0
    values = np.concatenate([np.asarray(d).reshape(-1) for d in recorded_metric_data])
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


class SopStepProgressMetric(MetricBase):
    """SP -- SOP-weighted fraction of protocol steps passed, averaged over episodes.

    Owns the shared ``SopStepTracker``; stage metrics read from it.
    """

    name = "sp"
    recorder_term_name = "sop_sp"

    def __init__(
        self,
        spec: Any,
        predicates: Dict[str, Callable[[Any], torch.Tensor]],
        settle_seconds: float = 0.0,
    ):
        self.spec = spec
        self.predicates = predicates
        self.settle_seconds = settle_seconds

    def get_recorder_term_cfg(self) -> RecorderTermCfg:
        return SopStepProgressRecorderCfg(
            name=self.recorder_term_name,
            spec=self.spec,
            predicates=self.predicates,
            settle_seconds=self.settle_seconds,
        )

    def get_metric_term_cfg(self) -> MetricTermCfg:
        return MetricTermCfg(
            compute_metric_func=compute_mean_step_progress,
            params={},
            recorder_term_name=self.recorder_term_name,
        )


# --------------------------------------------------------------------------- #
#  SP^(k)
# --------------------------------------------------------------------------- #


class SopStageProgressRecorder(RecorderTerm):
    """Records one stage's SP^(k) per episode. Read-only; never advances the tracker."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.name = cfg.name
        self.stage = cfg.stage
        self.first_reset = True

    def record_pre_reset(self, env_ids):
        if self.first_reset:
            self.first_reset = False
            return None, None
        tracker = get_sop_tracker(self._env)
        # unrounded: these feed an average, and the 4-dp reporting rounding would
        # otherwise accumulate (see sp_math.compute_sp_by_stage)
        values = [
            tracker.sp_by_stage(int(i), round_digits=None).get(self.stage, 0.0) for i in env_ids
        ]
        return self.name, torch.tensor(values, dtype=torch.float32, device=self._env.device)


@configclass
class SopStageProgressRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = SopStageProgressRecorder
    name: str = "sop_sp_stage"
    stage: str = ""


class SopStageProgressMetric(MetricBase):
    """SP^(k) for one stage, averaged over episodes (paper eq:sp_stage)."""

    def __init__(self, stage: str):
        self.stage = stage
        self.name = f"sp_{stage}"
        self.recorder_term_name = f"sop_sp_{stage}"

    def get_recorder_term_cfg(self) -> RecorderTermCfg:
        return SopStageProgressRecorderCfg(name=self.recorder_term_name, stage=self.stage)

    def get_metric_term_cfg(self) -> MetricTermCfg:
        return MetricTermCfg(
            compute_metric_func=compute_mean_step_progress,
            params={},
            recorder_term_name=self.recorder_term_name,
        )


def build_sop_metrics(
    spec: Any,
    predicates: Dict[str, Callable[[Any], torch.Tensor]],
    settle_seconds: float = 0.0,
) -> List[MetricBase]:
    """SP plus one SP^(k) per stage declared in the spec, ordered as declared."""
    metrics: List[MetricBase] = [SopStepProgressMetric(spec, predicates, settle_seconds)]
    seen: List[str] = []
    for step in spec.steps:
        key = step.stage or sp_math.UNSTAGED_KEY
        if key not in seen:
            seen.append(key)
    metrics += [SopStageProgressMetric(stage) for stage in seen]
    return metrics
