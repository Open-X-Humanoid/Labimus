"""CPU reproductions of unresolved 101 scoring risks, not physical validation."""
from types import SimpleNamespace
import pytest
import torch

from benchmark.evaluation.sop.protocol_loader import load_protocol_spec
from benchmark.evaluation.sop.step_tracker import SopStepTracker
from benchmark.evaluation.sop.check_methods import _joint_state_predicate


def test_t1_can_finish_after_failed_boat_placement():
    """Document current behavior: terminal-step scoring can ignore failed B."""
    spec = load_protocol_spec('electronic_balance_tare')
    values = {s.name: True for s in spec.steps}
    values['place_weigh_boat'] = False
    tracker = SopStepTracker(spec, 1, 'cpu', {n: lambda env, n=n: torch.tensor([values[n]]) for n in values})
    for i in range(65):
        tracker.tick(None, i, 1.)
    assert tracker.failed[0,1]
    assert tracker.passed[0,-1]
    assert not tracker.passed.all()


def test_tare_accepts_button_already_held_before_its_step(monkeypatch):
    import warp as wp
    monkeypatch.setattr(wp, 'to_torch', lambda value: value)
    step = load_protocol_spec('balance_press_tare').steps[0]
    obj = SimpleNamespace(find_joints=lambda _: ([0], ['tare']), data=SimpleNamespace(joint_pos=torch.tensor([[-.0005]])))
    env = SimpleNamespace(scene={'balance': obj})
    predicate = _joint_state_predicate(step, 'balance', 'tare')
    assert predicate(env).item()  # no prior released sample / fresh press required


def test_authored_open_close_offsets_require_right_panel_to_close(monkeypatch):
    import warp as wp
    monkeypatch.setattr(wp, 'to_torch', lambda value: value)
    step = load_protocol_spec('balance_close_door').steps[0]
    names=['left','up','right']
    obj=SimpleNamespace(find_joints=lambda _:([0,1,2],names), data=SimpleNamespace(joint_pos=torch.tensor([[0.,0.,0.]])))
    env=SimpleNamespace(scene={'balance':obj})
    predicate=_joint_state_predicate(step,'balance','any',{'right':.15})
    assert not predicate(env).item()
    obj.data.joint_pos[0,2]=-.15
    assert predicate(env).item()
    obj.data.joint_pos[0,0]=.05
    assert not predicate(env).item()


def test_t1_keeps_boat_passed_after_it_leaves_scale():
    spec=load_protocol_spec('electronic_balance_tare')
    values={s.name:True for s in spec.steps}
    tracker=SopStepTracker(spec,1,'cpu',{n:lambda env,n=n:torch.tensor([values[n]]) for n in values})
    for i in range(3):tracker.tick(None,i,1.)
    assert tracker.passed[0,1]
    values['place_weigh_boat']=False
    for i in range(3,6):tracker.tick(None,i,1.)
    assert tracker.passed.all()
