# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Unit coverage for the ``grasped`` check_method (Tier 1: fingertip proximity +
finger-joint closure + object/hand velocity coupling; task-owner directive,
2026-09-04).

Exercises the real ``_grasped_predicate`` / ``build_predicates`` code against a
minimal fake articulation standing in for Tianyi2's ``env.scene["robot"]`` and
a fake rigid object for the grasped target -- no Isaac Sim needed, since the
predicate only ever touches ``find_bodies``/``find_joints`` and
``body_pos_w``/``joint_pos``/``body_lin_vel_w``/``root_pos_w``/``root_lin_vel_w``.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch
import warp as wp

wp.init()

from benchmark.evaluation.sop.check_methods import build_predicates
from benchmark.evaluation.sop.protocol_parser import ProtocolParser

# Body layout for the fake left hand, in find_bodies-return order.
_BODY_NAMES = [
    "left_base_link",
    "left_thumb_tip_link",
    "left_thumb_touch_link",
    "left_index_tip_link",
    "left_index_touch_link",
    "left_middle_tip_link",
]
_JOINT_NAMES = [
    "left_thumb_proximal_joint",
    "left_index_proximal_joint",
    "left_middle_proximal_joint",
]

_BASE_IDX = 0
_THUMB_TIP_IDX = 1
_INDEX_TIP_IDX = 3


@pytest.mark.parametrize("thumb_flexion", ["MCP", "PIP"])
def test_h3_named_fingers_are_checked_for_actual_closure(thumb_flexion):
    from benchmark.evaluation.sop.check_methods import _grasped_predicate
    env = _make_env(body_positions={1: (.01, 0, 0), 3: (-.01, 0, 0)},
                    joint_positions={0: .6, 1: .6})
    robot = env.scene["robot"]
    body_names = [x.replace("_link", "_Link") if "base" not in x else x for x in _BODY_NAMES]
    joint_names = [x.replace("proximal", "MCP") for x in _JOINT_NAMES]
    joint_names[0] = f"left_thumb_{thumb_flexion}_joint"
    def find(names, pattern):
        ids = [i for i, n in enumerate(names) if re.fullmatch(pattern, n)]
        return ids, [names[i] for i in ids]
    robot.find_bodies = lambda pattern: find(body_names, pattern)
    robot.find_joints = lambda pattern: find(joint_names, pattern)
    pred = _grasped_predicate(SimpleNamespace(threshold=None, tolerance=None), "robot", "left", "Bottle_brown_body_7")
    assert bool(pred(env)[0])
    robot.data.joint_pos = wp.from_torch(torch.zeros((1, 3)))
    assert not bool(pred(env)[0])


def test_long_tool_grasp_uses_rotating_grip_region_not_body_origin():
    from benchmark.evaluation.sop.check_methods import _grasped_predicate
    env = _make_env(body_positions={1: (.20, 0, 0), 3: (.15, 0, 0)},
        joint_positions={0: .6, 1: .6}, object_body_positions={1: (0, 0, 0)})
    obj = env.scene['Bottle_brown_body_7']
    obj.data.body_quat_w = wp.from_torch(torch.tensor([[[0.,0.,0.,1.], [0.,2**-.5,0.,2**-.5]]]))
    pred = _grasped_predicate(SimpleNamespace(threshold=None, tolerance=None),
        'robot', 'left', 'Bottle_brown_body_7', 'spout',
        object_grasp_bounds=((-0.02,-0.02,0.10),(0.02,0.02,0.20)))
    assert bool(pred(env)[0])
    obj.data.body_quat_w = wp.from_torch(torch.tensor([[[0.,0.,0.,1.], [0.,0.,0.,1.]]]))
    assert not bool(pred(env)[0])


def _find_bodies(pattern: str):
    ids = [i for i, name in enumerate(_BODY_NAMES) if re.fullmatch(pattern, name)]
    return ids, [_BODY_NAMES[i] for i in ids]


def _find_joints(pattern: str):
    ids = [i for i, name in enumerate(_JOINT_NAMES) if re.fullmatch(pattern, name)]
    return ids, [_JOINT_NAMES[i] for i in ids]


def _make_env(
    *,
    body_positions: dict[int, tuple[float, float, float]] | None = None,
    joint_positions: dict[int, float] | None = None,
    hand_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_body_positions: dict[int, tuple[float, float, float]] | None = None,
    object_body_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    """A minimal stand-in for ``env`` exposing exactly what the predicate reads."""
    bodies = [[999.0, 999.0, 999.0] for _ in _BODY_NAMES]
    for idx, xyz in (body_positions or {}).items():
        bodies[idx] = list(xyz)
    bodies[_BASE_IDX] = list((body_positions or {}).get(_BASE_IDX, (0.0, 0.0, 0.0)))
    body_pos_w = wp.from_torch(torch.tensor([bodies], dtype=torch.float32))

    body_vel = [[0.0, 0.0, 0.0] for _ in _BODY_NAMES]
    body_vel[_BASE_IDX] = list(hand_vel)
    body_lin_vel_w = wp.from_torch(torch.tensor([body_vel], dtype=torch.float32))

    joints = [0.0 for _ in _JOINT_NAMES]
    for idx, pos in (joint_positions or {}).items():
        joints[idx] = pos
    joint_pos = wp.from_torch(torch.tensor([joints], dtype=torch.float32))

    robot = SimpleNamespace(
        data=SimpleNamespace(body_pos_w=body_pos_w, body_lin_vel_w=body_lin_vel_w, joint_pos=joint_pos),
        find_bodies=_find_bodies,
        find_joints=_find_joints,
    )

    if object_body_positions is not None:
        obj_bodies = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for idx, xyz in object_body_positions.items():
            obj_bodies[idx] = list(xyz)
        obj_body_pos_w = wp.from_torch(torch.tensor([obj_bodies], dtype=torch.float32))
        obj_vel_list = [[0.0, 0.0, 0.0], list(object_body_vel)]
        obj_body_lin_vel_w = wp.from_torch(torch.tensor([obj_vel_list], dtype=torch.float32))

        def obj_find_bodies(pattern: str):
            if pattern == "spout":
                return [1], ["spout"]
            if pattern == ".*ambiguous.*":
                return [0, 1], ["a", "b"]
            return [], []

        obj = SimpleNamespace(
            data=SimpleNamespace(body_pos_w=obj_body_pos_w, body_lin_vel_w=obj_body_lin_vel_w),
            find_bodies=obj_find_bodies,
        )
    else:
        root_pos_w = wp.from_torch(torch.tensor([list(object_pos)], dtype=torch.float32))
        root_lin_vel_w = wp.from_torch(torch.tensor([list(object_vel)], dtype=torch.float32))
        obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=root_pos_w, root_lin_vel_w=root_lin_vel_w))

    return SimpleNamespace(scene={"robot": robot, "Bottle_brown_body_7": obj}, device="cpu")


def _spec_with_one_step(*, tolerance: float = 0.0, threshold: float = 0.0):
    config = {
        "protocol": {
            "task_name": "probe",
            "experiment_type": "probe",
            "steps": [
                {
                    "name": "grasp_bottle",
                    "weight": 1.0,
                    "check_method": "grasped",
                    "tolerance": tolerance,
                    "threshold": threshold,
                }
            ],
        }
    }
    return ProtocolParser.parse(config)


def _bindings(**extra):
    b = {"robot_asset_name": "robot", "hand_side": "left", "object_asset_name": "Bottle_brown_body_7"}
    b.update(extra)
    return {"grasp_bottle": b}


def test_all_three_conditions_met_passes() -> None:
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings())
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (-0.01, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},  # thumb + index proximal both closed
        hand_vel=(0.2, 0.0, 0.0),
        object_pos=(0.0, 0.0, 0.0),
        object_vel=(0.2, 0.0, 0.0),  # matches hand velocity
    )
    assert bool(predicates["grasp_bottle"](env)[0])


def test_object_too_far_from_fingertips_fails() -> None:
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings())
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.5, 0.0, 0.0), _INDEX_TIP_IDX: (-0.5, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},
        object_pos=(0.0, 0.0, 0.0),
    )
    assert not bool(predicates["grasp_bottle"](env)[0])


def test_only_thumb_close_fails_needs_a_second_finger() -> None:
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings())
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (0.9, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},
        object_pos=(0.0, 0.0, 0.0),
    )
    assert not bool(predicates["grasp_bottle"](env)[0])


def test_fingers_open_fails_even_when_near_object() -> None:
    """Object bracketed by fingertip positions but joints never actually
    curled past the closure threshold -- e.g. hand paused open right next to
    the object, not gripping it."""
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings())
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (-0.01, 0.0, 0.0)},
        joint_positions={0: 0.0, 1: 0.0},  # still at the open pose
        object_pos=(0.0, 0.0, 0.0),
    )
    assert not bool(predicates["grasp_bottle"](env)[0])


def test_velocity_mismatch_fails_even_with_proximity_and_closure() -> None:
    """Fingers curled near the object and it happens to be close enough, but
    the hand is moving and the object is not following it -- not actually
    held, just passing nearby."""
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings())
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (-0.01, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},
        hand_vel=(0.5, 0.0, 0.0),
        object_pos=(0.0, 0.0, 0.0),
        object_vel=(0.0, 0.0, 0.0),  # object stayed put -- not being carried
    )
    assert not bool(predicates["grasp_bottle"](env)[0])


def test_stationary_hand_and_object_do_not_falsely_pass_velocity_alone() -> None:
    """Both velocities are ~0 (a legitimate static hold), but closure is
    absent -- proves velocity coupling being trivially satisfied does not by
    itself pass the step."""
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings())
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (-0.01, 0.0, 0.0)},
        joint_positions={0: 0.0, 1: 0.0},
        object_pos=(0.0, 0.0, 0.0),
    )
    assert not bool(predicates["grasp_bottle"](env)[0])


def test_custom_tolerance_and_threshold_override_defaults() -> None:
    # Default distance threshold (0.08 m) would reject this 0.1 m gap; a
    # wider explicit tolerance should let it through.
    spec = _spec_with_one_step(tolerance=0.2, threshold=0.35)
    predicates = build_predicates(spec, _bindings())
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.1, 0.0, 0.0), _INDEX_TIP_IDX: (-0.1, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},
        object_pos=(0.0, 0.0, 0.0),
    )
    assert bool(predicates["grasp_bottle"](env)[0])


def test_object_body_name_reads_a_sub_body_not_the_root() -> None:
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings(object_body_name="spout"))
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (-0.01, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},
        object_body_positions={1: (0.0, 0.0, 0.0)},
    )
    assert bool(predicates["grasp_bottle"](env)[0])


def test_ambiguous_object_body_pattern_raises() -> None:
    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings(object_body_name=".*ambiguous.*"))
    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (-0.01, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},
        object_body_positions={1: (0.0, 0.0, 0.0)},
    )
    with pytest.raises(RuntimeError, match="more than one body"):
        predicates["grasp_bottle"](env)


def test_invalid_hand_side_rejected_at_compile_time() -> None:
    spec = _spec_with_one_step()
    with pytest.raises(ValueError, match="hand_side"):
        build_predicates(spec, _bindings(hand_side="both"))


def test_right_hand_side_uses_right_prefixed_names() -> None:
    """Swap the fake robot's body/joint names to a `right_*` layout and confirm
    hand_side='right' resolves against those, not the left-hand patterns."""
    right_bodies = [name.replace("left_", "right_", 1) for name in _BODY_NAMES]
    right_joints = [name.replace("left_", "right_", 1) for name in _JOINT_NAMES]

    def find_bodies(pattern: str):
        ids = [i for i, name in enumerate(right_bodies) if re.fullmatch(pattern, name)]
        return ids, [right_bodies[i] for i in ids]

    def find_joints(pattern: str):
        ids = [i for i, name in enumerate(right_joints) if re.fullmatch(pattern, name)]
        return ids, [right_joints[i] for i in ids]

    bodies = [[999.0, 999.0, 999.0] for _ in right_bodies]
    bodies[_THUMB_TIP_IDX] = [0.01, 0.0, 0.0]
    bodies[_INDEX_TIP_IDX] = [-0.01, 0.0, 0.0]
    bodies[_BASE_IDX] = [0.0, 0.0, 0.0]
    body_pos_w = wp.from_torch(torch.tensor([bodies], dtype=torch.float32))
    body_lin_vel_w = wp.from_torch(torch.tensor([[[0.0, 0.0, 0.0]] * len(right_bodies)], dtype=torch.float32))
    joints = [0.0, 0.0, 0.0]
    joints[0] = 0.6
    joints[1] = 0.6
    joint_pos = wp.from_torch(torch.tensor([joints], dtype=torch.float32))

    robot = SimpleNamespace(
        data=SimpleNamespace(body_pos_w=body_pos_w, body_lin_vel_w=body_lin_vel_w, joint_pos=joint_pos),
        find_bodies=find_bodies,
        find_joints=find_joints,
    )
    root_pos_w = wp.from_torch(torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32))
    root_lin_vel_w = wp.from_torch(torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32))
    obj = SimpleNamespace(data=SimpleNamespace(root_pos_w=root_pos_w, root_lin_vel_w=root_lin_vel_w))
    env = SimpleNamespace(scene={"robot": robot, "Bottle_brown_body_7": obj}, device="cpu")

    spec = _spec_with_one_step()
    predicates = build_predicates(spec, _bindings(hand_side="right"))
    assert bool(predicates["grasp_bottle"](env)[0])


def test_missing_thumb_bodies_raises() -> None:
    spec = _spec_with_one_step()
    bindings = _bindings()

    def find_bodies(pattern: str):
        return [], []

    def find_joints(pattern: str):
        return _find_joints(pattern)

    env = _make_env(
        body_positions={_THUMB_TIP_IDX: (0.01, 0.0, 0.0), _INDEX_TIP_IDX: (-0.01, 0.0, 0.0)},
        joint_positions={0: 0.6, 1: 0.6},
        object_pos=(0.0, 0.0, 0.0),
    )
    env.scene["robot"].find_bodies = find_bodies
    predicates = build_predicates(spec, bindings)
    with pytest.raises(RuntimeError, match="left_thumb"):
        predicates["grasp_bottle"](env)
