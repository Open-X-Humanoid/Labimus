"""Select a standalone SOP predicate without scoring workflow predecessors."""
from copy import deepcopy


def select_atomic_protocol(protocol, step_name, *, boundary_restored=False):
    names = [step.name for step in protocol.steps]
    if step_name not in names:
        raise ValueError(f"Unknown atomic step {step_name!r}; available: {names}")
    if step_name != names[0] and not boundary_restored:
        raise ValueError("Later atomic steps require an explicit restored boundary snapshot")
    selected = deepcopy(protocol)
    selected.steps = [selected.steps[names.index(step_name)]]
    selected.steps[0].weight = 1.0
    # User-approved 108-A criterion; workflow and other atomic tasks retain proximity.
    if step_name == 'grasp_flask_left':
        selected.steps[0].require_fingertip_proximity = False
    selected.steps[0].preconditions = []
    selected.steps[0].postconditions = []
    selected.ordering = {"required_sequence": [step_name]}
    return selected
