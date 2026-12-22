"""Regression coverage of 108 acquisition and full-task success."""
import pytest
import torch
from benchmark.evaluation.sop.protocol_loader import load_protocol_spec
from benchmark.evaluation.sop.check_methods import build_predicates
from benchmark.evaluation.sop.step_tracker import SopStepTracker
from benchmark.tests.test_grasped_check_method import _make_env
from labimus.evaluation.atomic import select_atomic_protocol


def tracker():
    spec=load_protocol_spec('grasp_flask_left')
    pred=build_predicates(spec, {'grasp_flask_left': {
        'robot_asset_name':'robot','hand_side':'left','object_asset_name':'Bottle_brown_body_7'}})
    return SopStepTracker(spec,1,'cpu',pred)


def held(z, thumb=.6):
    return _make_env(body_positions={0:(0,0,z),1:(.01,0,z),3:(-.01,0,z)},
                     joint_positions={0:thumb,1:.7},object_pos=(0,0,z))


def test_108_a_lift_completed_during_settle_should_still_count():
    t=tracker()
    for i in range(10):
        t.tick(held(0 if i<3 else .06),i,.1,active_mask=torch.tensor([False]))
    for i in range(10,25):
        t.tick(held(.06),i,.1)
    assert t.passed.all()


def test_108_a_observed_grip_pose_with_low_thumb_flexion_should_count():
    t=tracker()
    t.tick(held(0,thumb=.26),0,.1)
    for i in range(1,20):
        t.tick(held(.06,thumb=.26),i,.1)
    assert t.passed.all()


def test_108_has_two_atomic_protocols_and_b_does_not_require_handoff_predicate():
    a=select_atomic_protocol(load_protocol_spec('grasp_flask_left'),'grasp_flask_left')
    b=select_atomic_protocol(load_protocol_spec('place_flask_on_heater'),'place_flask')
    assert [s.name for s in a.steps]==['grasp_flask_left']
    assert [s.name for s in b.steps]==['place_flask']
    assert b.steps[0].check_method=='placed'
    assert b.steps[0].hold_seconds==.5


def test_full108_cannot_succeed_after_required_left_grasp_times_out():
    from types import SimpleNamespace
    from benchmark.evaluation.sop.sop_task import final_step_passed
    spec=load_protocol_spec('pass_flask_with_both_hands')
    predicates={s.name:(lambda env:torch.tensor([True])) for s in spec.steps}
    predicates['grasp_flask_left']=lambda env:torch.tensor([False])
    t=SopStepTracker(spec,1,'cpu',predicates)
    for i in range(620):
        t.tick(None,i,.1)
    assert t.failed[0,0]
    env=SimpleNamespace(_sop_step_tracker=t)
    assert not final_step_passed(env,'place_flask').any()
