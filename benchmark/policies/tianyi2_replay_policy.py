"""Replay one collected TianYi2 HDF5 as absolute joint targets."""
from __future__ import annotations

import h5py
import numpy as np
import torch

from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg

from benchmark.policies.tianyi2_pi0_adapter import ORDER1_JOINT_NAMES
from benchmark.utils import joint_reorder as jr


def load_command_actions(hdf5_path: str) -> np.ndarray:
    """Collection commands converted to Arena joint order, including H3 fingers."""
    with h5py.File(hdf5_path, "r") as demo:
        master = demo["master"]
        actions = np.concatenate(
            [
                np.asarray(master["arm_left_position_align/data"]),
                np.asarray(master["arm_right_position_align/data"]),
                np.asarray(master["end_effector_left_position_align/data"]),
                np.asarray(master["end_effector_right_position_align/data"]),
            ],
            axis=1,
        ).astype(np.float32)
    if actions.ndim != 2 or actions.shape[1] not in (jr.ACTION_DIM, 56) or not np.isfinite(actions).all():
        raise ValueError(f"Replay file must contain finite (T, 26) or (T, 56) master commands: {hdf5_path}")
    if actions.shape[1] == jr.ACTION_DIM:
        from benchmark.configs.tianyi2_robot import TIANYI2_ROBOT_CONFIG
        from benchmark.teleop.tianyi2_hands import _LEFT_HAND_TELECORE_KEYS, _RIGHT_HAND_TELECORE_KEYS

        # H2 master stores TeleCore stretch-key order; puppet and Arena use
        # physical joint order. Only reorder command fingers, never the arms
        # or the measured initialization below.
        command_suffix = {
            "thumb_metacarpal_joint": "thumb_spread",
            "thumb_proximal_joint": "thumb_stretch",
            "index_proximal_joint": "index_stretch",
            "middle_proximal_joint": "middle_stretch",
            "ring_proximal_joint": "ring_stretch",
            "pinky_proximal_joint": "pinky_stretch",
        }
        for side, start, keys in (("left", 14, _LEFT_HAND_TELECORE_KEYS),
                                  ("right", 20, _RIGHT_HAND_TELECORE_KEYS)):
            joints = TIANYI2_ROBOT_CONFIG[f"{side[0]}_ee_joint_name"]
            indices = [keys.index(f"{side}_{command_suffix[name.removeprefix(side + '_')]}")
                       for name in joints]
            actions[:, start:start + 6] = actions[:, [start + index for index in indices]]
    else:
        from benchmark.configs.tianyi2_revo3_robot import (
            LEFT_HAND_TELECORE_KEYS, RIGHT_HAND_TELECORE_KEYS,
            LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS,
        )
        for start, keys, joints in ((14, LEFT_HAND_TELECORE_KEYS, LEFT_HAND_JOINTS),
                                    (35, RIGHT_HAND_TELECORE_KEYS, RIGHT_HAND_JOINTS)):
            actions[:, start:start + 21] = actions[:, [start + keys.index(name) for name in joints]]
    return actions


def _arena_joint_names(action_dim: int) -> list[str]:
    if action_dim == jr.ACTION_DIM:
        return list(ORDER1_JOINT_NAMES)
    from benchmark.configs.tianyi2_revo3_robot import TIANYI2_REVO3_ROBOT_CONFIG
    from benchmark.configs.tianyi2_robot import TIANYI2_ROBOT_CONFIG

    return [
        *TIANYI2_ROBOT_CONFIG["l_arm_joint_name"],
        *TIANYI2_ROBOT_CONFIG["r_arm_joint_name"],
        *TIANYI2_REVO3_ROBOT_CONFIG["l_ee_joint_name"],
        *TIANYI2_REVO3_ROBOT_CONFIG["r_ee_joint_name"],
    ]


def initial_joint_positions(hdf5_path: str) -> dict[str, float]:
    # Commands are targets, not the pose actually reached at the first camera
    # frame. They can exceed limits; H3 also stores command and measured hand
    # vectors with different semantic ordering. Seed from measured joint state.
    with h5py.File(hdf5_path, "r") as demo:
        measured = "puppet" in demo
        if measured:
            first = np.concatenate([
                np.asarray(demo[f"puppet/{key}_position_align/data"])[0]
                for key in ("arm_left", "arm_right", "end_effector_left", "end_effector_right")
            ]).astype(np.float32)
            if first.shape not in ((26,), (56,)) or not np.isfinite(first).all():
                raise ValueError("Replay initial measured state must be finite and 26-D or 56-D")
            # PhysX observations can drift a few microradians below a zero
            # limit; the reset validator is strict. Only remove near-zero
            # numerical noise, never clip substantial out-of-range poses.
            first[np.abs(first) < 1e-5] = 0.0
        else:
            first = load_command_actions(hdf5_path)[0]
    if first.shape[0] == jr.ACTION_DIM:
        first = jr.order2_to_order1(first)
    names = _arena_joint_names(int(first.shape[0]))
    pairs = zip(names, first, strict=True)
    if int(first.shape[0]) == 56 and not measured:
        # Without measured state, command targets can exceed physical limits.
        # Retain the legacy arm-only fallback for command-only H3 recordings.
        pairs = list(pairs)[:14]
    return {name: float(value) for name, value in pairs}


class ReplayJointPolicy(PolicyBase):
    """Open-loop playback of the demo's teleop commands, in Arena order."""

    def __init__(self, hdf5_path: str, *, sample_rate_hz: float | None = None):
        super().__init__(PolicyCfg())
        self.actions = load_command_actions(hdf5_path)
        if not len(self.actions):
            raise ValueError('Replay trajectory is empty')
        if sample_rate_hz is not None and (not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0):
            raise ValueError('Replay sample rate must be finite and positive')
        self.timestamps = []
        with h5py.File(hdf5_path, 'r') as demo:
            mode = demo.get('metadata/acquisition_mode')
            mode = mode[()] if mode is not None else None
            if isinstance(mode, bytes):
                mode = mode.decode('utf-8')
            verified = demo.get('metadata/physically_continuous_verified')
            if mode == 'ordered_posthoc_concat' and (verified is None or not bool(verified[()])):
                raise ValueError('Replay physical continuity is unverified: replay original segments with their start snapshots')
            for key in ('arm_left', 'arm_right', 'end_effector_left', 'end_effector_right'):
                name = f'master/{key}_position_align/timestamp'
                if name in demo:
                    # xRocs stores milliseconds. Preserve inter-stream offsets.
                    times = np.asarray(demo[name], dtype=np.float64) / 1000.0
                elif sample_rate_hz is not None:
                    times = np.arange(len(self.actions), dtype=np.float64) / sample_rate_hz
                else:
                    raise ValueError(f'Missing replay timestamp: {name}; supply the verified sample_rate_hz explicitly')
                if (times.shape != (len(self.actions),) or not np.isfinite(times).all()
                        or times[0] < 0 or np.any(np.diff(times) <= 0)):
                    raise ValueError(f'Invalid replay timestamps: {name}')
                self.timestamps.append(times)
        self.index = 0
        self.elapsed_s = 0.0

    def reset(self, env_ids=None) -> None:
        del env_ids
        self.index = 0
        self.elapsed_s = 0.0

    def get_action(self, env, observation):
        del observation
        dt = float(env.unwrapped.step_dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Replay requires a finite positive simulation step_dt')
        fingers = (self.actions.shape[1] - 14) // 2
        blocks = (slice(0, 7), slice(7, 14), slice(14, 14 + fingers), slice(14 + fingers, None))
        # Hold the last sample at simulated time, not one row per policy call.
        # The tiny tolerance only absorbs floating-point boundary roundoff.
        row = np.concatenate([
            self.actions[int(np.clip(np.searchsorted(times, self.elapsed_s + 1e-9,
                                                      side='right') - 1, 0, len(times) - 1)), block]
            for times, block in zip(self.timestamps, blocks)
        ])
        self.index += 1
        self.elapsed_s += dt
        action = torch.tensor(row, dtype=torch.float32, device=env.unwrapped.device)
        if env.action_space.shape == (1, row.shape[0]):
            action = action.unsqueeze(0)
        if tuple(action.shape) != tuple(env.action_space.shape):
            raise ValueError(f"Replay action shape {tuple(action.shape)} != {env.action_space.shape}")
        return action
