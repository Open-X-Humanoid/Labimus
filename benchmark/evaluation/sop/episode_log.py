# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Per-episode result rows -- the input the paper's Table needs.

The run-level metrics Arena reports are means over episodes, which is enough for S
and SP but not for P_cond or the error statistics: P_cond conditions on the
successful subset, so it cannot be recovered from a mean once the per-episode
values are gone. This recorder keeps the rows themselves.

One row per episode per env, in the schema ``aggregate.aggregate_episodes`` reads:

    {task, condition, baseline, seed, tier, episode, env,
     success, step_score, sp_by_stage,
     precision_error, precision_pass, precision_error_unit}

``precision_pass`` follows eq:precision_pass exactly -- it is the *conjunction*
S_i = 1 and e_i <= tau, not the tolerance test alone. The original produced the
same conjunction implicitly, by only ever writing the field on episodes that
succeeded; stating it explicitly keeps a failed-but-well-placed episode from
counting toward P.

e_i is latched when the precision step first passes, not read at episode end. The
placement is what is being measured, and after it the arm goes on to close the
door and press tare -- knocking the pan is a later failure, not a worse placement.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from isaaclab.utils.configclass import configclass

from benchmark.evaluation.sop.sp_metric import get_sop_tracker
from benchmark.evaluation.sop.success import evaluate_sop_success
from benchmark.evaluation.stage_evidence import tracker_stage_events
from benchmark.evaluation.stage_evidence import continuous_108_stage_events
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.metric_term_cfg import MetricTermCfg


class SopEpisodeLogRecorder(RecorderTerm):
    """Latches e_i during the episode and writes one result row per episode."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.name = cfg.name
        self.success_step = cfg.success_step
        self.probe = cfg.probe
        self.log_path = cfg.log_path
        # Kept by reference (not copied): a policy (e.g. labimus's LabimusArenaPolicy)
        # may mutate this same dict in place after each get_action() call so the next
        # episode-end row written by _write() picks up fresh per-episode fields
        # (inference_latency_ms etc.) without a second output file. Existing callers
        # never mutate their context dict after construction, so this is a no-op for them.
        self.context = cfg.context if cfg.context is not None else {}
        self.tier = cfg.tier
        self.first_reset = True
        self.episode_index = 0
        num_envs = env.num_envs
        self._error = torch.full((num_envs,), float("nan"), dtype=torch.float32, device=env.device)
        self._latched = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        self._native_108 = None
        self._native_108_tracker = None
        self._native_108_ticks = 0
        if self.context.get("sop_protocol_name") == "pass_flask_with_both_hands":
            from benchmark.evaluation.continuous_108 import ABCTracker
            from benchmark.evaluation.continuous_108_support_native import Native108Support
            if num_envs != 1:
                raise ValueError("native 108 ABC audit supports one environment")
            self._native_108 = Native108Support(env)
            self._native_108_tracker = ABCTracker()
            self._native_108_settle_s = float(self.context.get("sop_settle_seconds", 0.0))
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)) or ".", exist_ok=True)

    # -- during the episode ------------------------------------------------- #

    def record_post_step(self):
        """Latch e_i on the tick the precision step first passes.

        Runs after ``SopStepProgressRecorder`` has ticked the tracker (recorder
        terms fire in registration order, and this metric is appended last), so
        ``passed`` already reflects this step.
        """
        if self._native_108 is not None:
            self._native_108_ticks += 1
            if self._native_108_tracker.status == "running":
                elapsed = self._native_108_ticks * float(self._env.step_dt)
                observation = self._native_108.sample(elapsed)
                if elapsed >= self._native_108_settle_s:
                    self._native_108_tracker.update(observation)
        if self.probe is not None:
            tracker = get_sop_tracker(self._env)
            index = tracker.step_names.index(self.probe.step_name)
            newly = tracker.passed[:, index] & ~self._latched
            if bool(newly.any().item()):
                error = self.probe.measure(self._env)
                self._error[newly] = error[newly].to(self._error.dtype)
                self._latched[newly] = True
        return None, None

    # -- episode boundary --------------------------------------------------- #

    def record_pre_reset(self, env_ids):
        if self.first_reset:
            self.first_reset = False
            return None, None

        tracker = get_sop_tracker(self._env)
        successes, failure_steps = evaluate_sop_success(self._env, tracker, self.success_step)
        rows: List[Dict[str, Any]] = []
        values: List[float] = []

        for env_id in [int(i) for i in env_ids]:
            success = bool(successes[env_id].item())
            row: Dict[str, Any] = {
                **self.context,
                "tier": self.tier,
                "episode": self.episode_index,
                "env": env_id,
                # A row is emitted only at the episode boundary after rollout
                # completed. Task success is recorded separately below.
                "validity": True,
                "success": success,
                "failure_step": failure_steps[env_id],
                "step_score": float(tracker.sp_tensor()[env_id].item()),
                "sp_by_stage": tracker.sp_by_stage(env_id, round_digits=None),
                "stage_events": tracker_stage_events(tracker, env_id),
            }
            if self._native_108_tracker is not None:
                native_report = self._native_108_tracker.finish("time_limit")
                native_report["protocol"] = "108_continuous_abc_support10mm_v6"
                native_report["acceptance"] = "formal_v6_stage_audit"
                row["stage_events"] = continuous_108_stage_events(native_report)
                row["native_108_abc_audit"] = native_report
                row["native_108_abc_validity"] = (
                    "valid" if native_report["status"] in ("success", "failure") else "invalid"
                )
            procedure = self.context.get("paper_procedure")
            if procedure:
                from benchmark.evaluation.paper_continuous import checkpoint_progress

                if procedure == "08":
                    success = native_report["success"]
                    row.update(success=success, failure_step=native_report["first_failed_stage"],
                               validity=native_report["status"] in ("success", "failure"))
                checkpoints, contributions = checkpoint_progress(procedure, row["stage_events"])
                row.update(paper_checkpoints=checkpoints, step_score=sum(contributions.values()),
                           sp_by_stage=contributions)
            reading = getattr(self._env, "_stirrer_reading", None)
            if reading:
                row.update(reading)
            if self.probe is not None:
                measured = float(self._error[env_id].item())
                has_measurement = not np.isnan(measured)
                # eq:precision_pass -- the conjunction, not the tolerance alone
                precision_pass = bool(success and has_measurement and measured <= self.probe.threshold)
                # `precision_error` keeps the original's population: successful
                # episodes only, so the aggregated error statistics stay comparable
                # to the numbers the benchmark repo produced. The raw measurement is
                # kept separately -- a good placement that later knocked over at the
                # tare press is worth seeing, and discarding it would hide exactly
                # the failure mode the paper is about.
                row["precision_error"] = round(measured, 3) if (success and has_measurement) else None
                row["placement_error_mm"] = round(measured, 3) if has_measurement else None
                row["precision_pass"] = precision_pass
                row["precision_error_unit"] = self.probe.unit
                values.append(float(precision_pass))
            else:
                values.append(float(success))
            rows.append(row)

        self.episode_index += 1
        self._write(rows)
        return self.name, torch.tensor(values, dtype=torch.float32, device=self._env.device)

    def record_post_reset(self, env_ids):
        idx = torch.as_tensor([int(i) for i in env_ids], device=self._env.device).reshape(-1)
        self._error[idx] = float("nan")
        self._latched[idx] = False
        if self._native_108_tracker is not None:
            from benchmark.evaluation.continuous_108 import ABCTracker
            self._native_108_tracker = ABCTracker()
            if self.context.get("paper_procedure") == "08":
                self._env._paper_108_tracker = self._native_108_tracker
            self._native_108_ticks = 0
            # Capture the initial flask bottom as the lift baseline. This sample
            # initializes geometry only and is intentionally not scored.
            self._native_108.sample(0.0)
        return None, None

    # -- output ------------------------------------------------------------- #

    def _write(self, rows: List[Dict[str, Any]]) -> None:
        """Append rows as JSONL, so a run that dies mid-sweep keeps what it measured."""
        if not self.log_path or not rows:
            return
        with open(self.log_path, "a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


@configclass
class SopEpisodeLogRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = SopEpisodeLogRecorder
    name: str = "sop_episode_log"
    success_step: str = ""
    probe: Any = None
    log_path: str = ""
    context: Any = None
    tier: int = 3


def compute_mean(recorded_metric_data: List[np.ndarray]) -> float:
    if not recorded_metric_data:
        return 0.0
    values = np.concatenate([np.asarray(d).reshape(-1) for d in recorded_metric_data])
    return float(np.mean(values)) if values.size else 0.0


class SopEpisodeLogMetric(MetricBase):
    """Writes the per-episode rows; reports P (eq:precision_pass) as its value.

    When the protocol declares no precision step there is no P to report, so the
    metric falls back to the success rate rather than inventing one -- the rows are
    the point either way.
    """

    recorder_term_name = "sop_episode_log"

    def __init__(
        self,
        success_step: str,
        probe: Any = None,
        log_path: str = "",
        context: Optional[Dict[str, Any]] = None,
        tier: int = 3,
    ):
        self.success_step = success_step
        self.probe = probe
        self.log_path = log_path
        self.context = context or {}
        self.tier = tier
        self.name = "p_all" if probe is not None else "episode_success"

    def get_recorder_term_cfg(self) -> RecorderTermCfg:
        cfg = SopEpisodeLogRecorderCfg(
            name=self.recorder_term_name,
            success_step=self.success_step,
            probe=self.probe,
            log_path=self.log_path,
            tier=self.tier,
        )
        # Assign after construction: @configclass deepcopies mutable kwargs in __post_init__.
        cfg.context = self.context
        return cfg

    def get_metric_term_cfg(self) -> MetricTermCfg:
        return MetricTermCfg(
            compute_metric_func=compute_mean,
            params={},
            recorder_term_name=self.recorder_term_name,
        )
