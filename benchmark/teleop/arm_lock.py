"""Freeze one arm (joints + dexterous hand) while the operator teleoperates the other.

The collection scripts build a ``{left_arm, right_arm, left_hand, right_hand}`` command
from the TianSuo master arms every frame. Locking a side means overwriting that side of
the command with a snapshot taken at subtask reset, so the master arm on that side has no
effect on the simulation for the rest of the episode.

Used by chained subtasks such as task 102, where subtask A grasps the reagent bottle with
the left arm and subtasks B/C/E must keep that arm exactly where A left it while the right
arm does the work.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

LOCK_ARM_NONE = "none"
LOCK_ARM_LEFT = "left"
LOCK_ARM_RIGHT = "right"
LOCK_ARM_BOTH = "both"
LOCK_ARM_CHOICES = (LOCK_ARM_NONE, LOCK_ARM_LEFT, LOCK_ARM_RIGHT, LOCK_ARM_BOTH)

# Freezing the arm joints without the fingers would open the dexterous hand as soon as the
# glove relaxes, dropping whatever the locked arm is holding.
_LEFT_KEYS = ("left_arm", "left_hand")
_RIGHT_KEYS = ("right_arm", "right_hand")
_LOCKED_KEYS: dict[str, tuple[str, ...]] = {
    LOCK_ARM_NONE: (),
    LOCK_ARM_LEFT: _LEFT_KEYS,
    LOCK_ARM_RIGHT: _RIGHT_KEYS,
    LOCK_ARM_BOTH: _LEFT_KEYS + _RIGHT_KEYS,
}


def normalize_lock_arm(value: Any) -> str:
    """Normalize a CLI/TOML lock value; blank and ``None`` mean "nothing locked"."""
    if value is None:
        return LOCK_ARM_NONE
    normalized = str(value).strip().lower()
    if not normalized:
        return LOCK_ARM_NONE
    if normalized not in _LOCKED_KEYS:
        raise ValueError(f"lock_arm must be one of {', '.join(LOCK_ARM_CHOICES)}; received {value!r}")
    return normalized


def locked_command_keys(lock_arm: Any) -> tuple[str, ...]:
    """Return the command keys frozen by ``lock_arm``."""
    return _LOCKED_KEYS[normalize_lock_arm(lock_arm)]


def capture_locked_command(
    command: Mapping[str, Any],
    lock_arm: Any,
) -> dict[str, list[float]]:
    """Snapshot the locked side of ``command``; returns ``{}`` when nothing is locked."""
    locked: dict[str, list[float]] = {}
    for key in locked_command_keys(lock_arm):
        values = command.get(key)
        if values is None:
            raise ValueError(f"Cannot lock {normalize_lock_arm(lock_arm)!r}: command has no {key!r} entry.")
        locked[key] = [float(value) for value in values]
    return locked


def apply_locked_command(
    command: dict[str, list[float]],
    locked: Mapping[str, list[float]],
) -> dict[str, list[float]]:
    """Overwrite the locked keys of ``command`` in place and return it."""
    for key, values in locked.items():
        command[key] = list(values)
    return command
