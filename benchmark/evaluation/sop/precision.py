# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Placement precision e_i -- the quantity behind P and P_cond (paper Sec. 4).

Ports ``_compute_placement_error_mm`` from the benchmark's ``lab_task_02``, which
is the only place the original ever computed e_i (it was per-task code, not a
framework capability). Its definition, kept exactly:

    e = 1000 * || xy(object origin) - xy(reference centre) ||     [mm]

Two details of that definition are load-bearing and easy to get wrong:

* **XY only.** The pan rests on the balance's weighing disk, so the vertical gap
  is the disk thickness, not a placement error. Including Z would add a constant
  ~10 mm bias to every episode and, against a 15 mm tolerance, would swamp the
  measurement it is supposed to make.
* **Origin vs. AABB centre.** The object is tracked by its rigid-body *origin*
  (measured 2.2 mm from its mesh centroid, where the AABB centre sits 9 mm off),
  while the reference is the disk's *AABB centre* (the disk is symmetric, so that
  is its geometric centre). The original comments record both measurements; using
  the same convention on both sides would be wrong for one of them.

The reference is read from USD once and cached. That is safe here precisely
because it is static geometry -- the balance does not move (probe N1 measured
0.0 m of AABB drift over 100 steps) -- and it is what lets the reference be a
*sub-prim* (the weighing disk) rather than the balance root. Anchoring on the
root instead would shift every measurement by the disk's 28 mm offset from it,
which alone exceeds the tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import torch


@dataclass
class PrecisionProbe:
    """How to measure, and judge, one protocol step's placement precision.

    Deliberately not frozen: it travels inside a ``RecorderTermCfg``, and Isaac
    Lab's ``configclass`` post-init walks nested dataclass fields and reassigns
    them, which a frozen instance rejects outright.
    """

    step_name: str
    threshold: float
    unit: str
    measure: Callable[[Any], torch.Tensor]

    def passed(self, error: torch.Tensor) -> torch.Tensor:
        """e <= tau, elementwise. Not the same as ``precision_pass``, which also
        requires the episode to have succeeded (paper eq:precision_pass)."""
        return error <= self.threshold


def _placement_error_mm(
    object_asset_name: str, reference_prim_path: str
) -> Callable[[Any], torch.Tensor]:
    """XY distance in mm from a rigid body's origin to a static prim's AABB centre."""

    def measure(env: Any) -> torch.Tensor:
        import warp as wp

        from benchmark.evaluation.terminations import _resolve_env_prim_path, _world_aabb

        key = (0, reference_prim_path)
        if key not in _REFERENCE_CENTRE_CACHE:
            path = _resolve_env_prim_path(reference_prim_path, 0)
            lo, hi = _world_aabb(env.scene.stage, path, str(env.device))
            _REFERENCE_CENTRE_CACHE[key] = (lo + hi) * 0.5
        centre = _REFERENCE_CENTRE_CACHE[key]

        object_pos_w = wp.to_torch(env.scene[object_asset_name].data.root_pos_w)  # (N, 3)
        return torch.linalg.norm(object_pos_w[:, :2] - centre[:2], dim=-1) * 1000.0

    return measure


# World-frame centre of each static reference prim, keyed like the caches in
# ``terminations`` (env 0 stands for every env; the layout is identical per env).
_REFERENCE_CENTRE_CACHE: Dict[tuple, torch.Tensor] = {}


def build_precision_probe(
    spec: Any, bindings: Dict[str, Dict[str, Any]]
) -> Optional[PrecisionProbe]:
    """Compile the spec's precision-bearing step into a probe, or None if it has none.

    A step declares precision by carrying ``precision_threshold``; its binding must
    then name the object asset and the reference prim. Requiring the binding rather
    than defaulting to the ``inside`` container is deliberate: the container is the
    whole balance, whose centre is 28 mm from the weighing disk the pan actually
    lands on, so a default would silently measure the wrong thing.

    Raises:
        ValueError: more than one step declares a precision threshold. The paper's
            e_i is a single per-episode scalar, so which one it refers to has to be
            unambiguous.
        KeyError: the precision step's binding is missing its reference wiring.
    """
    steps = [s for s in spec.steps if getattr(s, "precision_threshold", None) is not None]
    if not steps:
        return None
    if len(steps) > 1:
        names = ", ".join(s.name for s in steps)
        raise ValueError(
            f"protocol {spec.task_name!r} declares precision_threshold on {len(steps)} steps "
            f"({names}); e_i is one scalar per episode, so exactly one step may carry it"
        )
    step = steps[0]
    binding = bindings.get(step.name)
    if binding is None:
        raise KeyError(f"precision step {step.name!r} has no scene binding")

    reference = binding.get("precision_ref_prim_path")
    object_asset = binding.get("object_asset_name")
    if not reference or not object_asset:
        raise KeyError(
            f"precision step {step.name!r} needs 'object_asset_name' and "
            f"'precision_ref_prim_path' in its binding to measure e_i"
        )
    return PrecisionProbe(
        step_name=step.name,
        threshold=float(step.precision_threshold),
        unit=step.precision_unit or "",
        measure=_placement_error_mm(object_asset, reference),
    )
