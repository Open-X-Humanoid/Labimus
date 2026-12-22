# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Arena task driven by an SOP protocol spec (the paper's Tier 3 shape).

Success is the final protocol step passing, and the reported metrics are the
paper's SP plus one SP^(k) per stage. The step chain itself lives in
``SopStepTracker`` (see ``step_tracker``); this class only wires it into a
``TaskBase`` so the env builder picks it up.

Scene-agnostic on purpose: the spec, the per-step predicates and their scene
bindings are all injected. Swapping the toy spec used for wiring validation for
the real 7-step solid-weighing protocol is a config change, not a code change.
"""
from __future__ import annotations

from dataclasses import MISSING
from typing import Any, Callable, Dict, List

import isaaclab.envs.mdp as mdp_isaac_lab
import torch
from isaaclab.managers import EventTermCfg, TerminationTermCfg
from isaaclab.utils.configclass import configclass

from benchmark.evaluation.reset_events import enforce_joint_positions
from benchmark.evaluation.sop.episode_log import SopEpisodeLogMetric
from benchmark.evaluation.sop.success import evaluate_sop_success
from benchmark.evaluation.sop.sp_metric import build_sop_metrics, get_sop_tracker
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.tasks.task_base import TaskBase


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out: TerminationTermCfg = TerminationTermCfg(func=mdp_isaac_lab.time_out)
    success: TerminationTermCfg = MISSING


@configclass
class EventsCfg:
    """Reset the scene between episodes.

    The collection task ships no events, which is correct for teleoperation: one
    episode per launch, and the operator resets the bench. Evaluation runs N
    episodes back to back in one process, and Isaac Lab's own reset only clears
    buffers -- object and joint state carry over. Without this term, episode 2 of a
    tare run starts with the door already open and the pan already on the balance,
    so two of the five steps score before the policy acts. Gate N8b caught exactly
    that: an undriven second episode opened at SP = 0.4545 instead of 0.

    ``reset_joint_targets`` matters as much as the poses: leaving the previous
    episode's targets in place would have the arm resume driving toward them.
    """

    reset_scene: EventTermCfg = EventTermCfg(
        func=mdp_isaac_lab.reset_scene_to_default,
        mode="reset",
        params={"reset_joint_targets": True},
    )
    # Runs after `reset_scene`, which is what makes it an override: the default it
    # corrects is the one that term just restored. Field order is the term order.
    enforce_joint_positions: EventTermCfg = EventTermCfg(
        func=enforce_joint_positions,
        mode="reset",
        params={"joint_positions": {}},
    )


def final_step_passed(env: Any, step_name: str, native_handover: bool = False) -> torch.Tensor:
    """Terminal success with any task-specific final-state requirement.

    Returns all-False before the tracker exists (the first control step, when the
    recorder that owns it has not run yet) rather than raising, so termination
    evaluation stays safe at episode start.
    """
    if native_handover:
        native = getattr(env, "_paper_108_tracker", None)
        return torch.full(
            (env.num_envs,), native is not None and native.status == "success",
            dtype=torch.bool, device=env.device,
        )
    tracker = getattr(env, "_sop_step_tracker", None)
    if tracker is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return evaluate_sop_success(env, tracker, step_name)[0]


class Tianyi2SopTask(TaskBase):
    """Runs an SOP protocol and reports SP / SP^(k)."""

    def __init__(
        self,
        spec: Any,
        predicates: Dict[str, Callable[[Any], torch.Tensor]],
        episode_length_s: float | None = None,
        task_description: str | None = None,
        success_step: str | None = None,
        precision_probe: Any = None,
        episode_log_path: str = "",
        episode_log_context: Dict[str, Any] | None = None,
        reset_joint_positions: Dict[str, Dict[str, float]] | None = None,
        settle_seconds: float = 0.0,
        runtime_behavior_task: str | None = None,
    ):
        super().__init__(episode_length_s=episode_length_s)
        if not spec.steps:
            raise ValueError("SOP spec has no steps")
        self.spec = spec
        self.predicates = predicates
        self.settle_seconds = settle_seconds
        self.precision_probe = precision_probe
        self.episode_log_path = episode_log_path
        self.episode_log_context = episode_log_context or {}
        self.runtime_behavior_task = runtime_behavior_task
        self.success_step = success_step or spec.steps[-1].name
        if self.success_step not in [s.name for s in spec.steps]:
            raise ValueError(f"success_step {self.success_step!r} is not a step in the spec")
        self.task_description = task_description or f"Execute the {spec.task_name} protocol."
        self.scene_config = None
        self.events_cfg = EventsCfg()
        self.events_cfg.enforce_joint_positions.params = {
            "joint_positions": reset_joint_positions or {}
        }
        self.termination_cfg = TerminationsCfg(
            success=TerminationTermCfg(
                func=final_step_passed,
                params={"step_name": self.success_step,
                        "native_handover": self.episode_log_context.get("paper_procedure") == "08"},
            )
        )

    def get_scene_cfg(self):
        return self.scene_config

    def get_termination_cfg(self):
        return self.termination_cfg

    def get_events_cfg(self):
        return self.events_cfg

    def get_mimic_env_cfg(self, arm_mode):
        raise NotImplementedError(f"{self.get_mimic_env_cfg.__name__} not implemented for eval-only task.")

    def get_metrics(self) -> List[MetricBase]:
        # The episode log goes last on purpose: its recorder reads the step tracker
        # in `record_post_step`, and recorder terms fire in registration order, so
        # it must come after the metric that advances the tracker.
        metrics: List[MetricBase] = (
            [SuccessRateMetric()]
            + build_sop_metrics(self.spec, self.predicates, self.settle_seconds)
        )
        if self.runtime_behavior_task == "pipette_liquid_transfer_task":
            from benchmark.evaluation.pipette_liquid import PipetteLiquidMetric

            metrics.append(PipetteLiquidMetric())
        elif self.runtime_behavior_task == "open-door-of-balance-with-right-arm":
            from benchmark.evaluation.balance_display_metric import BalanceDisplayMetric

            metrics.append(BalanceDisplayMetric(self.runtime_behavior_task))
        elif self.runtime_behavior_task:
            from benchmark.evaluation.stirrer_display import StirrerDisplayMetric

            metrics.append(
                StirrerDisplayMetric(self.runtime_behavior_task, self.episode_log_context)
            )
        metrics.append(
            SopEpisodeLogMetric(
                success_step=self.success_step,
                probe=self.precision_probe,
                log_path=self.episode_log_path,
                context=self.episode_log_context,
            )
        )
        return metrics

    def tracker(self, env: Any):
        """The shared step tracker, once the env has been built."""
        return get_sop_tracker(env)
