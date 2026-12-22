# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Perturbation conditions wired into the env lifecycle (paper Sec. 4.3).

The benchmark applies the randomizer twice -- once at task init and again on every
in-process reset -- so each episode faces a fresh draw. Applying it only at
startup would make an N-episode run report a single lighting/texture sample
dressed up as N, which understates the variance the condition is meant to expose.

Isaac Lab auto-resets a terminated env inside ``env.step``, not through an
``env.reset`` the driver could wrap, so the re-draw hangs off a recorder term's
``record_post_reset`` -- the same hook the SOP tracker uses.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from isaaclab.utils.configclass import configclass

from benchmark.evaluation.env_randomizer import EnvRandomizer

_RANDOMIZER_ATTR = "_condition_randomizer"


def _ensure_randomizer_logging() -> None:
    """Make the randomizer's per-draw log visible.

    It logs the sampled colour temperature, intensity factor and rotation deltas at
    INFO. The benchmark used loguru, which prints INFO by default; the migrated
    module uses stdlib ``logging``, which does not -- so without this the draws
    happen invisibly and a run offers no record of what perturbation it faced.
    """
    log = logging.getLogger("benchmark.evaluation.env_randomizer")
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


class ConditionRandomizerRecorder(RecorderTerm):
    """Draws a new perturbation for every episode. Records nothing."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        _ensure_randomizer_logging()
        self.conditions = list(cfg.conditions)
        self.randomizer = EnvRandomizer(
            conditions=self.conditions, config=dict(cfg.randomization_config), seed=int(cfg.seed)
        )
        self.randomizer.apply()
        setattr(env, _RANDOMIZER_ATTR, self.randomizer)

    def record_post_reset(self, env_ids):
        # re-sample so consecutive episodes do not share one draw
        self.randomizer.apply()
        return None, None


@configclass
class ConditionRandomizerRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = ConditionRandomizerRecorder
    name: str = "condition_randomizer"
    conditions: Any = ()
    randomization_config: Any = None
    seed: int = 0


def validate_conditions(conditions: list[str], randomization_spec) -> None:
    """Refuse a condition that would silently do nothing.

    Condition D binds materials onto named prims; with none configured it would
    run, bind nothing, and report success -- the failure mode that hides a broken
    perturbation behind a green log line. C needs no prims: an empty list means
    "discover every light on the stage".
    """
    upper = {c.upper() for c in conditions}
    if "D" in upper and not (randomization_spec.table_prims or randomization_spec.wall_prims):
        raise ValueError(
            "condition D requested but the task's RandomizationSpec lists no table_prims or "
            "wall_prims, so no material would be swapped. Populate them in eval_tasks.py "
            "(they are scene-specific and must be refreshed when the scene USDs change)."
        )


def attach_condition_randomizer(env_cfg, conditions: list[str], randomization_spec, seed: int) -> bool:
    """Add the per-episode randomizer to ``env_cfg.recorders``. Returns whether it was added."""
    upper = [c.upper() for c in conditions]
    if not upper:
        return False
    validate_conditions(upper, randomization_spec)
    env_cfg.recorders.condition_randomizer = ConditionRandomizerRecorderCfg(
        conditions=tuple(upper),
        randomization_config=randomization_spec.to_config(),
        seed=seed,
    )
    return True
