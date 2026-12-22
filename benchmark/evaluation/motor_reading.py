"""Knob display reading shared by the stirrer runtime behavior and eval results."""

from __future__ import annotations

# Same band as the 109 protocol: 275–325 rpm passes. The screen quantizes to
# 10 rpm steps, so the values that pass are 280, 290 and 300.
RPM_PASS_LOW = 275
RPM_PASS_HIGH = 325


def motor_rpm_fields(rpm: int | None) -> dict[str, int | bool | None]:
    return {
        "motor_rpm": rpm,
        "motor_rpm_pass": rpm is not None and RPM_PASS_LOW <= rpm <= RPM_PASS_HIGH,
    }
