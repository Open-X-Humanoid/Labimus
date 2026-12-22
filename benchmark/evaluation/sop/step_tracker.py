# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized SOP step tracker -- the runtime half of the benchmark's ProtocolMonitor.

Semantics ported verbatim from ``common/utils/protocol_monitor.py``:

* Steps run in the order declared in the spec. A step is *active* once every
  earlier step is done, where "done" means passed **or** timed out.
* Each step carries its own deadline (``step_timeout``, else the tracker default).
  On expiry the step is marked failed, scores 0, and the sequence **advances** so
  later steps can still be attempted and scored.
* SP counts only genuinely passed steps (see ``sp_math``).

Why this is not built on Arena's ``ProgressObjective``/``ProgressTracker``:
that tracker couples advancement with scoring -- ``_step_group`` does
``group_score += advance_mask * score_weight`` on every advance. Advancing a
timed-out step would therefore award its weight, inflating SP. Since the
timeout-advance behaviour is required (paper Sec. 4 addendum), SP has to be
derived from a genuine-pass record rather than from ``group_score``, and keeping
a second parallel state machine around would only add a source of truth that can
disagree with this one.

Only torch is imported here (no isaaclab), so the semantics can be unit tested
without launching a simulator.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence

import torch

from benchmark.evaluation.sop import sp_math

# Matches DEFAULT_STEP_TIMEOUT_SECONDS in the original ProtocolMonitor.
DEFAULT_STEP_TIMEOUT_SECONDS = 60.0


class SopStepTracker:
    """Tracks per-env SOP step progress with per-step deadlines.

    Args:
        spec: parsed ``ProtocolSpec``.
        num_envs: number of parallel envs.
        device: torch device for the state tensors.
        predicates: maps step name -> callable(env) -> bool tensor of shape (num_envs,).
            A step with no predicate can never pass and will time out.
        default_timeout_seconds: deadline for steps whose spec omits ``step_timeout``.
    """

    def __init__(
        self,
        spec: Any,
        num_envs: int,
        device: Any,
        predicates: Dict[str, Callable[[Any], torch.Tensor]] | None = None,
        default_timeout_seconds: float = DEFAULT_STEP_TIMEOUT_SECONDS,
    ):
        self.spec = spec
        self.num_envs = num_envs
        self.device = device
        self.predicates = predicates or {}
        self.default_timeout_seconds = default_timeout_seconds

        self.step_names: List[str] = [s.name for s in spec.steps]
        self.num_steps = len(self.step_names)

        self.timeouts = torch.tensor(
            [
                s.step_timeout if s.step_timeout is not None else default_timeout_seconds
                for s in spec.steps
            ],
            dtype=torch.float32,
            device=device,
        )
        self.weights = torch.tensor([s.weight for s in spec.steps], dtype=torch.float32, device=device)

        self.passed = torch.zeros((num_envs, self.num_steps), dtype=torch.bool, device=device)
        self.failed = torch.zeros((num_envs, self.num_steps), dtype=torch.bool, device=device)
        # Control-step index at which each step became active; -1 = not yet active.
        # Deadlines are compared in integer steps, exactly as the original does
        # (``elapsed_steps >= int(timeout_seconds / dt)``). Doing it in float seconds
        # instead lets float32 rounding shift an expiry by a tick.
        self.active_since = torch.full((num_envs, self.num_steps), -1, dtype=torch.long, device=device)
        self.satisfied_since = torch.full_like(self.active_since, -1)
        self.last_sample = torch.full_like(self.active_since, -1)
        # Order in which steps genuinely passed, per env (for ordering diagnostics).
        self.completion_order: List[List[str]] = [[] for _ in range(num_envs)]

    # ------------------------------------------------------------------ #
    #  state queries
    # ------------------------------------------------------------------ #

    def done_mask(self) -> torch.Tensor:
        """(num_envs, K) -- step finished, whether by passing or timing out."""
        return self.passed | self.failed

    def current_index(self) -> torch.Tensor:
        """(num_envs,) index of each env's active step; == num_steps when all are done."""
        return self.done_mask().float().cumprod(dim=1).sum(dim=1).long()

    def all_done(self) -> torch.Tensor:
        return self.done_mask().all(dim=1)

    # ------------------------------------------------------------------ #
    #  per-step update
    # ------------------------------------------------------------------ #

    def _as_step_tensor(self, step_index: Any) -> torch.Tensor:
        """Normalize a scalar or per-env step counter to a (num_envs,) long tensor."""
        t = torch.as_tensor(step_index, dtype=torch.long, device=self.device).reshape(-1)
        if t.numel() == 1 and self.num_envs > 1:
            t = t.expand(self.num_envs)
        if t.numel() != self.num_envs:
            raise ValueError(f"step_index has {t.numel()} entries, expected 1 or {self.num_envs}")
        return t

    def observe(self, env: Any) -> None:
        """Capture episode reference poses without advancing or scoring steps."""
        for predicate in self.predicates.values():
            observe = getattr(predicate, "observe", None)
            if observe is not None:
                observe(env)

    def tick(
        self, env: Any, step_index: Any, dt: float, active_mask: torch.Tensor | None = None
    ) -> None:
        """Advance the tracker one control step.

        Args:
            env: passed through to the predicates.
            step_index: control-step counter, either a scalar or one entry per env
                (e.g. ``env.episode_length_buf``, which resets per env).
            dt: seconds per control step, used to convert each step's deadline into
                a step count (``int(timeout / dt)``), matching the original.
            active_mask: per-env bool tensor; envs that are False are skipped
                entirely this tick -- no step becomes active, none passes, and no
                deadline advances. Used to hold scoring off while a freshly reset
                scene is still settling. ``None`` means every env is active, which
                is the original's behaviour.

        Mirrors the original's two phases in order, which matters on the exact
        tick a deadline expires: ``ProtocolMonitor.tick()`` fails the active step
        first, and only then does the caller check the (now next) active step for
        completion. Doing the completion check first would let a step pass on the
        very tick it should have expired.
        """
        self.observe(env)
        step_t = self._as_step_tensor(step_index)
        if active_mask is None:
            active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            active = torch.as_tensor(active_mask, dtype=torch.bool, device=self.device).reshape(-1)
            if active.numel() != self.num_envs:
                raise ValueError(
                    f"active_mask has {active.numel()} entries, expected {self.num_envs}"
                )
            self.satisfied_since[~active] = -1
            self.last_sample[~active] = -1
            if not bool(active.any().item()):
                for predicate in self.predicates.values():
                    if hasattr(predicate, "evaluate_active"):
                        predicate.reset(torch.arange(self.num_envs, device=self.device))
                return

        # phase 1 -- deadline, mirroring ProtocolMonitor.tick()
        current = self.current_index()
        for j in range(self.num_steps):
            at_j = (current == j) & active
            if not bool(at_j.any().item()):
                continue
            # stamp activation on first arrival (the original does this inside tick())
            fresh = at_j & (self.active_since[:, j] < 0)
            if bool(fresh.any().item()):
                self.active_since[fresh, j] = step_t[fresh]
            timeout_steps = int(float(self.timeouts[j].item()) / dt)
            elapsed = step_t - self.active_since[:, j]
            expired = at_j & (self.active_since[:, j] >= 0) & (elapsed >= timeout_steps)
            if bool(expired.any().item()):
                self.failed[expired, j] = True

        # phase 2 -- completion check on the (possibly advanced) active step,
        # mirroring the caller's _check_step_completion + _complete_step
        current = self.current_index()
        for j in range(self.num_steps):
            at_j = (current == j) & active
            predicate = self.predicates.get(self.step_names[j])
            if predicate is None:
                continue
            if hasattr(predicate, "evaluate_active"):
                sample = predicate.evaluate_active(env, at_j)
            elif bool(at_j.any().item()):
                sample = predicate(env)
            else:
                continue
            result = torch.as_tensor(sample, dtype=torch.bool, device=self.device).reshape(-1)
            if result.shape[0] != self.num_envs:
                raise ValueError(
                    f"predicate for step {self.step_names[j]!r} returned shape "
                    f"{tuple(result.shape)}, expected ({self.num_envs},)"
                )
            valid = at_j & result
            continuous = (self.last_sample[:, j] >= 0) & (
                (step_t - self.last_sample[:, j] >= 0) & (step_t - self.last_sample[:, j] <= 1)
            )
            restart = valid & ((self.satisfied_since[:, j] < 0) | ~continuous)
            self.satisfied_since[restart, j] = step_t[restart]
            self.satisfied_since[~valid, j] = -1
            self.last_sample[at_j, j] = step_t[at_j]
            hold = float(getattr(self.spec.steps[j], "hold_seconds", 0.0))
            held = (step_t - self.satisfied_since[:, j]).double() * dt + 1e-9 >= hold
            newly_passed = valid & held
            if bool(newly_passed.any().item()):
                self.passed[newly_passed, j] = True
                for env_idx in torch.nonzero(newly_passed, as_tuple=False).flatten().tolist():
                    self.completion_order[int(env_idx)].append(self.step_names[j])

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Clear tracked state for the given envs (all envs when None)."""
        if env_ids is None:
            idx = torch.arange(self.num_envs, device=self.device)
        else:
            idx = torch.as_tensor(env_ids, device=self.device).reshape(-1)
        self.passed[idx] = False
        self.failed[idx] = False
        self.active_since[idx] = -1
        self.satisfied_since[idx] = -1
        self.last_sample[idx] = -1
        for predicate in self.predicates.values():
            reset = getattr(predicate, "reset", None)
            if reset is not None:
                reset(idx)
        for env_idx in idx.tolist():
            self.completion_order[int(env_idx)] = []

    # ------------------------------------------------------------------ #
    #  scoring
    # ------------------------------------------------------------------ #

    def passed_step_names(self, env_idx: int) -> List[str]:
        return [name for j, name in enumerate(self.step_names) if bool(self.passed[env_idx, j].item())]

    def sp(self, env_idx: int) -> float:
        """SP for one env (paper eq:step_progress)."""
        return sp_math.compute_sp(self.spec, self.passed_step_names(env_idx))

    def sp_tensor(self) -> torch.Tensor:
        """(num_envs,) SP for every env, computed on-device."""
        return (self.passed.float() * self.weights).sum(dim=1)

    def sp_by_stage(self, env_idx: int, round_digits: int | None = 4) -> Dict[str, float]:
        """SP^(k) for one env (paper eq:sp_stage)."""
        return sp_math.compute_sp_by_stage(
            self.spec, self.passed_step_names(env_idx), round_digits=round_digits
        )

    def ordering_compliant(self, env_idx: int) -> bool:
        """Diagnostic only -- never folded into SP, matching the paper."""
        return sp_math.check_ordering_compliance(self.spec, self.completion_order[env_idx])

    def summary(self, env_idx: int) -> Dict[str, Any]:
        return {
            "total_steps": self.num_steps,
            "completed_steps": list(self.completion_order[env_idx]),
            "failed_steps": [
                name for j, name in enumerate(self.step_names) if bool(self.failed[env_idx, j].item())
            ],
            "sp": self.sp(env_idx),
            "sp_by_stage": self.sp_by_stage(env_idx),
            "score_breakdown": sp_math.score_breakdown(self.spec, self.passed_step_names(env_idx)),
            "ordering_compliant": self.ordering_compliant(env_idx),
            "all_done": bool(self.all_done()[env_idx].item()),
        }
