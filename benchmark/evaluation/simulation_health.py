"""Reject numerical simulation divergence without changing task success criteria.

Checks run after reset/step and before Isaac auto-reset clears terminal state.
The pre-reset hook is active only inside step, allowing explicit recovery resets.
"""
from __future__ import annotations

import math

import gymnasium as gym
import torch


class SimulationDivergenceError(RuntimeError):
    """A rollout has invalid physical state and must not count as a task failure."""


class SimulationHealthWrapper(gym.Wrapper):
    """Check articulated joints and physical object poses using broad limits.

    Limits detect numerical explosions, not joint-limit violations, dropped
    objects, missed goals, or ordinary failed tasks. All flags are transferred
    together, making one GPU synchronization per check on a normal scene.
    """

    def __init__(self, env, *, max_abs_joint_position=1e4, max_abs_world_position=1e3):
        super().__init__(env)
        for name, value in (("max_abs_joint_position", max_abs_joint_position),
                            ("max_abs_world_position", max_abs_world_position)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.max_abs_joint_position = float(max_abs_joint_position)
        self.max_abs_world_position = float(max_abs_world_position)
        self._steps = 0
        self._inside_step = False
        # Isaac resets within step; inspect before its recorder/reset path runs.
        reset_idx = getattr(self.unwrapped, "_reset_idx", None)
        if reset_idx is not None:
            def checked_reset_idx(*args, **kwargs):
                if self._inside_step:
                    self.check_health("before_auto_reset")
                return reset_idx(*args, **kwargs)
            self.unwrapped._reset_idx = checked_reset_idx

    @staticmethod
    def _as_tensor(value):
        if isinstance(value, torch.Tensor):
            return value
        import warp as wp
        return wp.to_torch(value)

    @torch.no_grad()
    def check_health(self, phase="manual"):
        scene = self.unwrapped.scene
        assets = dict(scene.rigid_objects)
        assets.update(scene.articulations)
        flags, labels = [], []
        for name, asset in assets.items():
            fields = [("root_pos_w", self.max_abs_world_position), ("root_quat_w", None)]
            if name in scene.articulations:
                fields.append(("joint_pos", self.max_abs_joint_position))
            for field, limit in fields:
                value = self._as_tensor(getattr(asset.data, field))
                flags.append((~torch.isfinite(value)).any())
                labels.append(f"{name}.{field}: nonfinite state")
                if limit is not None:
                    flags.append((value.abs() > limit).any())
                    labels.append(f"{name}.{field}: absolute value exceeds {limit:g}")
        if not flags:
            return
        # Scene objects normally share one device. Moving scalar flags handles
        # mixed CPU/GPU diagnostic scenes without per-object .item() calls.
        device = flags[0].device
        failed = torch.stack([flag.to(device=device) for flag in flags]).cpu().tolist()
        errors = [label for label, bad in zip(labels, failed, strict=True) if bad]
        if errors:
            raise SimulationDivergenceError(
                f"Simulation diverged during {phase} at policy step {self._steps}: "
                + "; ".join(errors)
            )

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._steps = 0
        self.check_health("reset")
        return result

    def step(self, action):
        self._steps += 1
        self._inside_step = True
        try:
            result = self.env.step(action)
            self.check_health("step")
            return result
        finally:
            self._inside_step = False
