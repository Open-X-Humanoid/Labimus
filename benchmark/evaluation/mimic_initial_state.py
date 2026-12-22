"""Complete passive revolute joint reset positions from authored PhysX mimic rules."""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path


def complete_mimic_initial_positions(
    robot_usd_path: str | Path,
    joint_positions: Mapping[str, float],
    *,
    consistency_tolerance: float = 1e-6,
) -> dict[str, float]:
    """Return a copy with missing mimic positions in radians filled consistently.

    Pass explicit initial joint positions, before adding passive zero defaults.
    Existing follower values are preserved if consistent, otherwise rejected.
    Missing references, ambiguous names, cycles, unsupported joint types, invalid
    numbers and out-of-limit results raise ValueError. No clamping is performed.
    A USD without mimic joints leaves the mapping unchanged.

    PhysX's authored relation is q + gearing*q_reference + offset = 0.
    Angular USD offsets/limits are degrees, while this function accepts radians.
    This helper handles revolute-to-revolute mimic rules only; it does not guess
    unit conversions or individual DOFs for prismatic/generic joints.
    """
    from pxr import Usd, UsdPhysics

    if not math.isfinite(consistency_tolerance) or consistency_tolerance < 0:
        raise ValueError("consistency_tolerance must be finite and nonnegative")
    result = dict(joint_positions)
    for name, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Initial joint {name} must have a finite numeric position")
    try:
        stage = Usd.Stage.Open(str(robot_usd_path))
    except Exception as exc:
        raise ValueError(f"Cannot open robot USD {robot_usd_path}") from exc
    if stage is None:
        raise ValueError(f"Cannot open robot USD {robot_usd_path}")

    by_name = {}
    rules = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            by_name.setdefault(prim.GetName(), []).append(prim)
        prefixes = {
            prop.GetName().rsplit(":", 1)[0]
            for prop in prim.GetProperties()
            if prop.GetName().startswith("physxMimicJoint:")
        }
        for prefix in prefixes:
            name = prim.GetName()
            references = prim.GetRelationship(prefix + ":referenceJoint").GetTargets()
            if len(references) != 1:
                raise ValueError(f"Mimic {name} requires exactly one reference joint")
            reference = stage.GetPrimAtPath(references[0])
            if not prim.IsA(UsdPhysics.RevoluteJoint) or not reference.IsA(UsdPhysics.RevoluteJoint):
                raise ValueError(f"Mimic {name} supports only revolute-to-revolute joints")
            if name in rules:
                raise ValueError(f"Multiple mimic rules for joint {name}")
            gearing = prim.GetAttribute(prefix + ":gearing").Get()
            offset_degrees = prim.GetAttribute(prefix + ":offset").Get()
            gearing = 1.0 if gearing is None else gearing
            offset_degrees = 0.0 if offset_degrees is None else offset_degrees
            if not math.isfinite(gearing) or not math.isfinite(offset_degrees):
                raise ValueError(f"Mimic {name} coefficients must be finite")
            joint = UsdPhysics.RevoluteJoint(prim)
            low, high = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
            low = -math.inf if low is None else math.radians(low)
            high = math.inf if high is None else math.radians(high)
            if math.isnan(low) or math.isnan(high) or low > high:
                raise ValueError(f"Mimic {name} has invalid joint limits")
            rules[name] = (reference.GetName(), float(gearing), math.radians(offset_degrees), low, high)

    for name, (reference, *_rest) in rules.items():
        if len(by_name.get(name, [])) != 1 or len(by_name.get(reference, [])) != 1:
            raise ValueError(f"Ambiguous mimic/reference joint name: {name}, {reference}")
    pending = dict(rules)
    while pending:
        progressed = False
        for name, (reference, gearing, offset, low, high) in list(pending.items()):
            # Resolve dependent mimic rules first, even if an explicit value was supplied.
            if reference in pending:
                continue
            if reference not in result:
                raise ValueError(f"Missing initial reference joint {reference} for mimic {name}")
            value = -gearing * result[reference] - offset
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Mimic {name} derived position {value} outside limits [{low}, {high}]")
            if name in result:
                if not low <= result[name] <= high or abs(result[name] - value) > consistency_tolerance:
                    raise ValueError(f"Initial state conflict for mimic {name}: {result[name]} != {value}")
            else:
                result[name] = value
            del pending[name]
            progressed = True
        if not progressed:
            raise ValueError(f"Cyclic mimic references: {sorted(pending)}")
    return result
