"""Perturbation conditions must not be able to silently do nothing.

The stage-level effects are checked against a live scene by
``tools/sop_audit/t8_conditions.py`` in the benchmark repo; these cover the parts
that need no simulator -- the guards and the path resolution -- because those are
where a condition turns into a no-op without anyone noticing.
"""
from __future__ import annotations

import pytest

from benchmark.evaluation.conditions import validate_conditions
from benchmark.evaluation.eval_tasks import RandomizationSpec, get_eval_task_spec


def test_condition_d_without_prims_is_refused() -> None:
    """D binds materials onto named prims; with none listed it would bind nothing."""
    with pytest.raises(ValueError) as excinfo:
        validate_conditions(["D"], RandomizationSpec())
    assert "table_prims" in str(excinfo.value)


def test_condition_c_needs_no_prims() -> None:
    """C discovers lights on the stage, so an empty list is the intended default --
    that is what keeps it working when the scene USDs are replaced."""
    validate_conditions(["C"], RandomizationSpec())


def test_standard_condition_is_always_valid() -> None:
    validate_conditions([], RandomizationSpec())


def test_tare_task_ships_material_prims_for_condition_d() -> None:
    spec = get_eval_task_spec("101-electronic_balance_tare_task")
    assert spec.randomization.table_prims, "condition D would be a no-op for the tare task"
    assert spec.randomization.wall_prims
    validate_conditions(["C", "D"], spec.randomization)


def test_prim_templates_resolve_to_concrete_paths() -> None:
    """The randomizer looks prims up literally, so an unresolved template finds
    nothing and perturbs nothing."""
    spec = get_eval_task_spec("101-electronic_balance_tare_task")
    config = spec.randomization.to_config(env_index=0)
    all_paths = (
        config["lighting"]["light_prims"]
        + config["texture"]["table_prims"]
        + config["texture"]["wall_prims"]
    )
    assert all_paths
    for path in all_paths:
        assert "{ENV_REGEX_NS}" not in path, path
        assert path.startswith("/World/envs/env_0/"), path


def test_env_index_is_honoured() -> None:
    spec = get_eval_task_spec("101-electronic_balance_tare_task")
    config = spec.randomization.to_config(env_index=3)
    assert all(p.startswith("/World/envs/env_3/") for p in config["texture"]["table_prims"])
