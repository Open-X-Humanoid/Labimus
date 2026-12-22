"""Serializable, model-agnostic Labimus v1 runtime configuration."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from copy import deepcopy
from types import MappingProxyType
from collections.abc import Mapping
import math
from numbers import Integral, Real
from typing import Any


@dataclass(frozen=True)
class LabimusConfig:
    policy: str
    task: str
    checkpoint: str | None = None
    cameras: tuple[str, ...] = ("head",)
    state: tuple[str, ...] = ("left_arm_joint_pos", "left_hand_joint_pos", "right_arm_joint_pos", "right_hand_joint_pos")
    action_mode: str = "joint_position"
    prediction_horizon: int | None = None
    execution_horizon: int = 1
    control_frequency_hz: float = 30.0
    inference_frequency_hz: float | None = None
    language_mode: str = "va"
    num_episodes: int = 1
    seeds: tuple[int, ...] = (0,)
    extras: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ('policy', 'task'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be a nonempty string')
        if self.checkpoint is not None and (not isinstance(self.checkpoint, str) or not self.checkpoint.strip()):
            raise ValueError('checkpoint must be null or a nonempty string')
        for name in ('cameras', 'state', 'seeds'):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)):
                raise ValueError(f'{name} must be a sequence')
            object.__setattr__(self, name, tuple(value))
        if self.action_mode != 'joint_position' or self.cameras != ('head',):
            raise ValueError('Current verified interface requires joint_position and head RGB')
        if self.state != type(self).__dataclass_fields__['state'].default:
            raise ValueError('State ordering must match the canonical order-1 schema')
        for name in ('num_episodes', 'execution_horizon', 'prediction_horizon'):
            value = getattr(self, name)
            if value is None and name == 'prediction_horizon':
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.prediction_horizon is not None and self.execution_horizon > self.prediction_horizon:
            raise ValueError('execution_horizon cannot exceed prediction_horizon')
        for name in ('control_frequency_hz', 'inference_frequency_hz'):
            value = getattr(self, name)
            if value is None and name == 'inference_frequency_hz':
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.inference_frequency_hz is not None and self.inference_frequency_hz > self.control_frequency_hz:
            raise ValueError('inference_frequency_hz cannot exceed control_frequency_hz')
        if not self.seeds or any(isinstance(x, bool) or not isinstance(x, Integral) or not 0 <= x < 2**32 for x in self.seeds):
            raise ValueError('seeds must be nonempty uint32 integers')
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError('seeds must not contain duplicates')
        if self.language_mode not in ('va', 'oracle_atomic', 'global_workflow'):
            raise ValueError('Unsupported language_mode')
        if not isinstance(self.extras, Mapping) or not all(isinstance(k, str) for k in self.extras):
            raise ValueError('extras must be a mapping with string keys')
        reserved = {f.name for f in fields(self)} | {'action_horizon', 'decimation', 'seed'}
        if reserved.intersection(self.extras):
            raise ValueError(f'extras cannot override core fields: {sorted(reserved.intersection(self.extras))}')

        object.__setattr__(self, 'extras', MappingProxyType(deepcopy(dict(self.extras))))

    def to_dict(self) -> dict[str, Any]:
        return {f.name: deepcopy(dict(self.extras) if f.name == 'extras' else getattr(self, f.name))
                for f in fields(self)}

    @classmethod
    def load(cls, path):
        from pathlib import Path
        import yaml
        with Path(path).open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        if not isinstance(data, dict):
            raise ValueError("Labimus config must be a mapping")
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown Labimus config fields: {sorted(map(str, unknown))}')
        if 'policy' not in data or 'task' not in data:
            raise ValueError('Labimus config requires policy and task')
        return cls(**data)
