"""Lazy registry for Labimus policies.

Evaluators depend on this module instead of importing a model implementation.
External policies can register a builder without changing evaluator code.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any
from importlib import import_module

from labimus.interfaces.policy_base import LabimusPolicy

PolicyBuilder = Callable[..., LabimusPolicy]
_BUILDERS: dict[str, PolicyBuilder] = {}
_BUILTINS = {
    'act': ('act_labimus_policy', 'ActLabimusPolicy'),
    'dp': ('dp_labimus_policy', 'DpLabimusPolicy'),
    'pi05': ('pi0_labimus_policy', 'Pi0LabimusPolicy'),
    'gr00t': ('gr00t_labimus_policy', 'Gr00tLabimusPolicy'),
    'lingbot': ('lingbot_labimus_policy', 'LingbotLabimusPolicy'),
    'lingbot_h3': ('lingbot_h3_labimus_policy', 'LingbotLabimusPolicy'),
    'fastwam': ('fastwam_labimus_policy', 'FastWAMPolicy'),
}


def register_policy(name: str, builder: PolicyBuilder, *, replace: bool = False) -> None:
    if not isinstance(name, str) or not name.strip() or not callable(builder):
        raise ValueError('Policy registration requires a nonempty name and callable builder')
    if (name in _BUILDERS or name in _BUILTINS) and not replace:
        raise ValueError(f"policy {name!r} is already registered")
    _BUILDERS[name] = builder


def available_policies() -> tuple[str, ...]:
    return tuple(sorted(set(_BUILTINS) | set(_BUILDERS)))


def create_policy(name: str, **kwargs: Any) -> LabimusPolicy:
    builder = _BUILDERS.get(name)
    if builder is None:
        try:
            module_name, class_name = _BUILTINS[name]
        except KeyError:
            raise KeyError(f"unknown Labimus policy {name!r}; available: {available_policies()}") from None
        builder = getattr(import_module(f'labimus.policies.{module_name}'), class_name)
    return builder(**kwargs)
