"""Shared SOP termination/logging success, including full T1's retained boat."""
from __future__ import annotations

import torch


def evaluate_sop_success(env, tracker, success_step):
    """Return per-env success and failure labels without changing step progress.

    Full 101 and 106 require every protocol operation to have passed. Full
    108 requires its left grasp and final placement, with no handoff gate.
    Complete electronic_balance_tare also adds a final-state guard. Its boat
    must have passed the original sustained placement check and still satisfy
    that same predicate (geometry and both hands clear) at completion.
    Placement precision remains a separate quality metric.
    """
    index = tracker.step_names.index(success_step)
    success = tracker.passed[:, index].clone()
    required_names = tracker.step_names
    if tracker.spec.task_name in {"electronic_balance_tare", "pipette_liquid_transfer_task"}:
        success &= tracker.passed.all(dim=1)
    elif tracker.spec.task_name == "pass_flask_with_both_hands":
        required_names = [name for name in tracker.step_names if name != "hand_off"]
        required_indices = [tracker.step_names.index(name) for name in required_names]
        success &= tracker.passed[:, required_indices].all(dim=1)
    boat_index = None
    final_boat_ok = None
    if (
        tracker.spec.task_name == 'electronic_balance_tare'
        and len(tracker.step_names) > 1
        and 'place_weigh_boat' in tracker.step_names
    ):
        boat_index = tracker.step_names.index('place_weigh_boat')
        candidates = success & tracker.passed[:, boat_index]
        success &= tracker.passed[:, boat_index]
        if bool(candidates.any().item()):
            predicate = tracker.predicates.get('place_weigh_boat')
            if predicate is None:
                raise RuntimeError('Full T1 requires the place_weigh_boat predicate at completion')
            final_boat_ok = torch.as_tensor(predicate(env), dtype=torch.bool, device=success.device).reshape(-1)
            if final_boat_ok.shape != success.shape:
                raise ValueError('Full T1 placement predicate returned an unexpected shape')
            success &= final_boat_ok
    failures = []
    for env_id in range(success.numel()):
        if bool(success[env_id].item()):
            failures.append(None)
        elif (boat_index is not None and final_boat_ok is not None
              and bool(candidates[env_id].item())
              and not bool(final_boat_ok[env_id].item())):
            failures.append('place_weigh_boat_final_state')
        else:
            failures.append(next((name for j, name in enumerate(tracker.step_names)
                                  if name in required_names and not bool(tracker.passed[env_id, j].item())), None))
    return success, failures
