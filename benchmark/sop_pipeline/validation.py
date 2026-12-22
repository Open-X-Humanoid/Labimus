"""Strict authoring checks. Runtime scoring/legacy parser semantics stay untouched."""
from dataclasses import fields
import math
from benchmark.evaluation.sop.protocol_parser import StepSpec, ProtocolParser

# Mirrors build_predicates' actual requirements; no invented detector implementations.
DETECTORS = {
    'joint_state': (('threshold',), ('asset_name', 'joint_name')),
    'inside': (('inside_tolerance',), ('object_asset_name', 'object_prim_path', 'container_prim_path')),
    'placed': (('inside_tolerance', 'hold_seconds', 'release_clearance'), ('object_asset_name', 'object_prim_path', 'container_prim_path')),
    'point_in_container': (('inside_tolerance',), ('asset_name', 'body_name', 'container_prim_path')),
    'pipette_operation': (('threshold', 'threshold_high', 'action_type', 'inside_tolerance'), ('asset_name', 'body_name', 'joint_name', 'container_prim_path')),
    'grasped': ((), ('robot_asset_name', 'hand_side', 'object_asset_name')),
    'grasped_lifted': (('hold_seconds', 'lift_height'), ('robot_asset_name', 'hand_side', 'object_asset_name')),
    'robot_at_location': (('threshold',), ('target_xy',)),
    'particles_in_weighing_region': (('threshold',), ('particles_task_id',)),
    'particles_in_container': (('threshold',), ('particles_task_id', 'container_prim_path')),
}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_protocol(config: dict, bindings: dict | None = None) -> list[str]:
    errors = []
    proto = config.get('protocol') if isinstance(config, dict) else None
    if not isinstance(proto, dict):
        return ['protocol must be a table']
    if set(config) != {'protocol'}:
        errors.append('only the protocol top-level table is supported')
    allowed = {'task_name', 'experiment_type', 'description', 'steps', 'ordering', 'precision', 'check_methods'}
    if set(proto) - allowed:
        errors.append(f'protocol: unknown fields {sorted(set(proto)-allowed)}')
    if not isinstance(proto.get('task_name'), str) or not proto['task_name'].strip():
        errors.append('protocol.task_name is required')
    steps = proto.get('steps')
    if not isinstance(steps, list) or not steps:
        return errors + ['protocol.steps must be a nonempty list']
    names, weights, deps = set(), [], {}
    step_fields = {f.name for f in fields(StepSpec)}
    for index, step in enumerate(steps):
        prefix = f'protocol.steps[{index}]'
        if not isinstance(step, dict):
            errors.append(f'{prefix}: must be a table'); continue
        name = step.get('name'); prefix += f' ({name})'
        if not isinstance(name, str) or not name.strip():
            errors.append(f'{prefix}: name is required'); continue
        if name in names: errors.append(f'{prefix}: duplicate name')
        names.add(name)
        if set(step) - step_fields: errors.append(f'{prefix}: unknown fields {sorted(set(step)-step_fields)}')
        weight = step.get('weight')
        if not finite(weight) or weight < 0: errors.append(f'{prefix}: weight must be finite and nonnegative')
        else: weights.append(weight)
        for field in ('preconditions', 'postconditions'):
            refs = step.get(field, [])
            if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs):
                errors.append(f'{prefix}.{field}: must be a list of step names')
            elif field == 'preconditions': deps[name] = refs
            if isinstance(refs, list) and all(isinstance(r, str) for r in refs):
                if name in refs or len(set(refs)) != len(refs): errors.append(f'{prefix}.{field}: self or duplicate reference')
        method = step.get('check_method')
        if not isinstance(method, str) or method not in DETECTORS:
            errors.append(f'{prefix}: unsupported detector {method!r}'); continue
        required, required_bindings = DETECTORS[method]
        for key in required:
            if key not in step: errors.append(f'{prefix}: {method} requires {key}')
        for key in ('threshold', 'threshold_high', 'tolerance', 'precision_threshold', 'step_timeout', 'hold_seconds', 'lift_height', 'release_clearance', 'rebound_distance'):
            if key in step and not finite(step[key]): errors.append(f'{prefix}.{key}: must be finite')
        for key in ('step_timeout', 'lift_height', 'release_clearance', 'rebound_distance'):
            if key in step and finite(step[key]) and step[key] <= 0: errors.append(f'{prefix}.{key}: must be positive')
        for key in ('hold_seconds', 'tolerance', 'precision_threshold'):
            if key in step and finite(step[key]) and step[key] < 0: errors.append(f'{prefix}.{key}: must be nonnegative')
        if method in ('placed', 'grasped_lifted') and (not finite(step.get('hold_seconds')) or step['hold_seconds'] <= 0):
            errors.append(f'{prefix}: {method} requires positive hold_seconds')
        if 'inside_tolerance' in step:
            tol = step['inside_tolerance']
            if not isinstance(tol, list) or len(tol) != 6 or not all(finite(v) for v in tol): errors.append(f'{prefix}: inside_tolerance requires six finite values')
        if method == 'joint_state' and step.get('comparison') not in (None, 'above', 'below', 'between'):
            errors.append(f'{prefix}: invalid comparison')
        if step.get('comparison') == 'between' and ('threshold_high' not in step or (finite(step.get('threshold')) and finite(step.get('threshold_high')) and step['threshold'] > step['threshold_high'])):
            errors.append(f'{prefix}: invalid between bounds')
        if method == 'pipette_operation':
            if step.get('action_type') not in ('aspirate', 'dispense'): errors.append(f'{prefix}: invalid pipette action')
            lo, hi = step.get('threshold'), step.get('threshold_high')
            if not (finite(lo) and finite(hi) and lo < hi <= 0): errors.append(f'{prefix}: invalid plunger thresholds')
        if bindings is not None:
            binding = bindings.get(name)
            if not isinstance(binding, dict): errors.append(f'{prefix}: missing binding'); continue
            for key in required_bindings:
                if key not in binding or binding[key] is None or binding[key] == '': errors.append(f'{prefix}: binding requires {key}')
            if step.get('precision_threshold') is not None:
                for key in ('object_asset_name', 'precision_ref_prim_path'):
                    if not binding.get(key): errors.append(f'{prefix}: precision binding requires {key}')
    if len(weights) == len(steps) and abs(sum(weights)-1) > 1e-6:
        errors.append('protocol.steps: weights must sum to 1 (no automatic normalization)')
    for name, refs in deps.items():
        for ref in refs:
            if ref not in names: errors.append(f'{name}: unknown precondition {ref}')
    for step in steps:
        if isinstance(step, dict) and isinstance(step.get('postconditions', []), list):
            for ref in step.get('postconditions', []):
                if isinstance(ref, str) and ref not in names: errors.append(f'{step.get("name")}: unknown postcondition {ref}')
    visited, active = set(), set()
    def visit(name):
        if name in active: errors.append(f'{name}: dependency cycle'); return
        if name in visited: return
        active.add(name)
        for ref in deps.get(name, []):
            if ref in names: visit(ref)
        active.remove(name); visited.add(name)
    for name in names: visit(name)
    ordering = proto.get('ordering', {})
    sequence = ordering.get('required_sequence', []) if isinstance(ordering, dict) else None
    if not isinstance(sequence, list) or any(not isinstance(v, str) or v not in names for v in sequence): errors.append('ordering: unknown step or invalid sequence')
    elif len(set(sequence)) != len(sequence): errors.append('ordering: duplicate step')
    if not errors:
        try: errors.extend(ProtocolParser.validate(ProtocolParser.parse(config)))
        except (TypeError, ValueError, KeyError) as exc: errors.append(f'protocol: {exc}')
    return errors
