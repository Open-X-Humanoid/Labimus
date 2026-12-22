from types import SimpleNamespace
import pytest

from labimus.evaluation.atomic import select_atomic_protocol


def _protocol():
    return SimpleNamespace(steps=[SimpleNamespace(name='A', weight=0.3, preconditions=['a'], postconditions=['b']),
                                  SimpleNamespace(name='B', weight=0.7, preconditions=['c'], postconditions=['d'])],
                           ordering={'required_sequence': ['A', 'B']})


def test_later_atomic_step_requires_restored_boundary():
    with pytest.raises(ValueError, match='restored boundary'):
        select_atomic_protocol(_protocol(), 'B')


def test_restored_later_atomic_step_selects_only_requested_sop_step():
    source = _protocol()
    selected = select_atomic_protocol(source, 'B', boundary_restored=True)
    assert [step.name for step in selected.steps] == ['B']
    assert selected.steps[0].weight == 1.0
    assert selected.steps[0].preconditions == []
    assert source.steps[1].weight == 0.7
