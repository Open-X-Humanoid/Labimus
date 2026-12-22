"""Regression: failed acquisition cannot become full-task success."""
from types import SimpleNamespace
import torch
from benchmark.evaluation.sop.protocol_loader import load_protocol_spec
from benchmark.evaluation.sop.step_tracker import SopStepTracker
from benchmark.evaluation.sop.sop_task import final_step_passed


def test_full106_rejects_terminal_success_after_failed_grasp():
    spec = load_protocol_spec('pipette_liquid_transfer_task')
    checks = {s.name: (lambda env: torch.tensor([True])) for s in spec.steps}
    checks['grasp_pipette'] = lambda env: torch.tensor([False])
    tracker = SopStepTracker(spec, 1, 'cpu', checks)
    for i in range(650):
        tracker.tick(None, i, .1)
    assert tracker.failed[0, 0]
    assert not final_step_passed(SimpleNamespace(_sop_step_tracker=tracker), 'place_pipette_back').item()
