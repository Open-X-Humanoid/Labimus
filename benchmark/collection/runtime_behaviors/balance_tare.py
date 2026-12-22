"""101's balance display: show the weighing pan's mass until the operator presses the
tare button, then hold zero -- across subtask boundaries.

Replaces the OmniScripting BehaviorScript that used to ship inside
``chemistry_lab_items/electronic_balance_001_T1/resource/tare_display.py``. Both the
binding and the script itself are gone from the asset now; git history keeps the original.
That script only ran under a Kit GUI and kept its tare flag in process memory, so a
headless run never showed anything and subtask E -- a fresh process -- always came up
untared.
"""

from __future__ import annotations

from typing import Any

from benchmark.collection.runtime_behaviors.balance_display import (
    _compute_world_to_balance_transform,
    _point_in_aabb,
    _transform_point_to_balance_local,
    ensure_balance_display,
    set_balance_display_grams,
)


TASK_NAME = "open-door-of-balance-with-right-arm"

# `PrismaticJoint_Electronic_balance_middle` is the tare/zero key. The asset has sibling
# joints named ...middle1 and ...middle2, so match the full name, not a prefix.
TARE_BUTTON_JOINT_SUFFIX = "/PrismaticJoint_Electronic_balance_middle"
TARE_TRIGGER_POSITION = -0.00035
# Ignore the reset oscillation: only start listening once the key has read released for a
# continuous window, or the settling twitch on frame one counts as a press.
TARE_ARM_RELEASE_STEPS = 30

PAN_INSTANCE_NAME_PREFIX = "weighingpan"
PAN_MASS_GRAMS = 0.7491
# Where the weighing pan has to sit to count as "on the scale", in the frame of
# `balance_prim_path` -- the prim that directly parents the digit slots (E_body_1).
#
# Deliberately NOT tare_display.py's numbers. That script resolved its own balance prim by
# walking up from the tare joint to the nearest ancestor containing all five digit slots,
# which lands on /root, ~16.75cm BELOW E_body_1; its +-0.080 z window is in that lower
# frame and reads ~0.076 too high here. Nor is this balance_display.py's AABB, which bounds
# loose particles in the weighing region rather than the pan itself.
#
# Calibrated from the recorded poses in 101_1's subtask archive (2026-08-25), pan position
# in this frame: on the bench [+0.2353, -0.1118, -0.1671], on the scale
# [-0.0033, +0.0241, -0.0915]. Lateral bounds already separate the two; the z window is
# centred on the on-scale reading with room for the pan to settle.
PAN_LOCAL_AABB_MIN = (-0.035, -0.055, -0.115)
PAN_LOCAL_AABB_MAX = (0.035, 0.055, -0.070)

DISPLAY_INTERVAL_STEPS = 60


class BalanceTareRuntimeBehavior:
    """Drive the balance display, latching zero on the first tare press."""

    def __init__(self, env: Any) -> None:
        import warp as wp

        self._wp = wp
        self._env = env
        self._env_prim_path = env.scene.env_prim_paths[0]
        self._display_state: dict[str, Any] = {}
        self._balance, self._button_index = self._find_button_joint(env)
        self._pan = self._find_weighing_pan(env)
        self._reset_state()

    @staticmethod
    def _find_button_joint(env: Any):
        matches = []
        for name, entity in env.scene.articulations.items():
            for index, path in enumerate(entity.root_view.dof_paths[0]):
                if str(path).endswith(TARE_BUTTON_JOINT_SUFFIX):
                    matches.append((name, str(path), entity, index))
        if len(matches) != 1:
            found = [(name, path) for name, path, _, _ in matches]
            raise RuntimeError(
                f"Expected exactly one joint ending in {TARE_BUTTON_JOINT_SUFFIX!r}, "
                f"found {len(matches)}: {found}"
            )
        _, _, entity, index = matches[0]
        return entity, index

    @staticmethod
    def _find_weighing_pan(env: Any):
        matches = [
            entity
            for name, entity in env.scene.rigid_objects.items()
            if name.casefold().startswith(PAN_INSTANCE_NAME_PREFIX)
        ]
        if len(matches) != 1:
            names = [name for name in env.scene.rigid_objects if name.casefold().startswith(PAN_INSTANCE_NAME_PREFIX)]
            raise RuntimeError(
                f"Expected exactly one weighing pan in the scene, found {len(matches)}: {names}"
            )
        return matches[0]

    def _reset_state(self) -> None:
        self._tared = False
        self._button_armed = False
        self._release_steps = 0
        self._button_was_pressed = False
        self._steps = 0

    def reset(self) -> None:
        self._reset_state()

    def capture_state(self) -> dict[str, Any]:
        """Handed to the subtask archive at the end of a subtask."""
        return {"balance_tared": self._tared}

    def restore_state(self, devices: dict[str, Any] | None) -> None:
        """Take the archive's device state from the upstream subtask. A missing or empty
        dict is the legacy case -- an archive written before this field existed -- and must
        leave the balance untared rather than raise."""
        if not devices:
            return
        if bool(devices.get("balance_tared")):
            self._tared = True
            # The operator already pressed the key in an earlier subtask; do not make them
            # wait out the arming window again before the display reads zero.
            self._button_armed = True
        self._refresh_display()

    def update(self) -> None:
        self._steps += 1
        position = self._button_position()
        pressed = position is not None and position < TARE_TRIGGER_POSITION
        just_tared = False

        if not self._button_armed:
            released = position is not None and not pressed
            self._release_steps = self._release_steps + 1 if released else 0
            self._button_armed = self._release_steps >= TARE_ARM_RELEASE_STEPS
            self._button_was_pressed = pressed
        else:
            if pressed and not self._button_was_pressed and not self._tared:
                self._tared = True
                just_tared = True
                print("[BalanceTare] tare button pressed; display latched to 0", flush=True)
            self._button_was_pressed = pressed

        # The button is sampled every step -- a press is short and 60-step throttling would
        # swallow it -- but redrawing digits is throttled, except on the frame that tares.
        if just_tared or self._steps % DISPLAY_INTERVAL_STEPS == 1:
            self._refresh_display()

    def _refresh_display(self) -> None:
        grams = 0.0 if self._tared or not self._pan_is_on_scale() else PAN_MASS_GRAMS
        self._show_grams(grams)

    def _show_grams(self, grams: float) -> None:
        set_balance_display_grams(self._env_prim_path, grams, self._display_state)

    def _button_position(self) -> float:
        positions = self._wp.to_torch(self._balance.root_view.get_dof_positions())
        return float(positions[0, self._button_index].item())

    def _pan_is_on_scale(self) -> bool:
        stage = ensure_balance_display(self._env_prim_path, self._display_state)
        world_to_balance = _compute_world_to_balance_transform(
            stage, self._display_state["balance_prim_path"]
        )
        pan_world = self._pan.data.root_pos_w[0]
        point = tuple(float(value.item()) for value in pan_world)
        local_point = _transform_point_to_balance_local(world_to_balance, point)
        return _point_in_aabb(local_point, PAN_LOCAL_AABB_MIN, PAN_LOCAL_AABB_MAX)
