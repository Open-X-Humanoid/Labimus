from __future__ import annotations

import math
from typing import Any


MOTOR_BUTTON_JOINT_SUFFIX = "/E_button_mot/PrismaticJoint_mot"
MOTOR_KNOB_JOINT_SUFFIX = "/mid_button_mot/RevoluteJoint_mot"
FLASK_STIR_JOINT_SUFFIX = (
    "/E_HeatingModule_282/knob/RevoluteJoint"
)

BUTTON_PRESS_POSITION_M = -0.003
BUTTON_RELEASE_POSITION_M = -0.0008
BUTTON_ARM_RELEASE_STEPS = 10

MOTOR_KNOB_CLOCKWISE_RANGE_DEG = 390.0
MOTOR_KNOB_SELECTION_DEADBAND_DEG = 0.5
MOTOR_KNOB_ENDPOINT_TOLERANCE_DEG = 0.5
MOTOR_KNOB_BOUNDARY_EPSILON_DEG = 0.001
MOTOR_RPM_MIN = 50
MOTOR_RPM_MAX = 300
MOTOR_RPM_STEP = 10
MOTOR_RPM_INTERVALS = (MOTOR_RPM_MAX - MOTOR_RPM_MIN) // MOTOR_RPM_STEP
MOTOR_KNOB_DEGREES_PER_STEP = (
    MOTOR_KNOB_CLOCKWISE_RANGE_DEG / MOTOR_RPM_INTERVALS
)
# Keep a held 300 RPM reading until the knob reverses by about one step.
# Finger presses on the start button commonly backdrive the knob a few degrees.
MOTOR_KNOB_MAX_HOLD_HYSTERESIS_DEG = MOTOR_KNOB_DEGREES_PER_STEP * 2

STIR_TARGET_VELOCITY_DEG_S = -1800.0
STIR_TARGET_VELOCITY_RAD_S = math.radians(STIR_TARGET_VELOCITY_DEG_S)
IDLE_TARGET_VELOCITY_RAD_S = 0.0

DISPLAY_ROOT_SUFFIX = "/E_body_268/model_number_69323"
TEMP_OFF_PRIM_SUFFIX = f"{DISPLAY_ROOT_SUFFIX}/E_off_temp"
MOTOR_OFF_PRIM_SUFFIX = f"{DISPLAY_ROOT_SUFFIX}/E_off_mot"
TEMP_DIGIT_SLOT_SUFFIXES = tuple(
    f"{DISPLAY_ROOT_SUFFIX}/E_num_{slot}_temp" for slot in ("a", "b", "c")
)
MOTOR_DIGIT_SLOT_SUFFIXES = tuple(
    f"{DISPLAY_ROOT_SUFFIX}/E_num_{slot}_mot" for slot in ("a", "b", "c")
)


def motor_knob_clockwise_degrees(position_rad: float) -> float:
    """Convert the motor-knob DOF position to its clamped clockwise travel."""
    return min(
        max(-math.degrees(float(position_rad)), 0.0),
        MOTOR_KNOB_CLOCKWISE_RANGE_DEG,
    )


def selected_motor_rpm(
    position_rad: float, *, held_rpm: int | None = None
) -> int:
    """Quantize the motor-knob position to the screen's 50..300 RPM scale.

    Once 300 is selected, small reverse rotations are ignored until the knob
    travels ``MOTOR_KNOB_MAX_HOLD_HYSTERESIS_DEG`` back from the end stop.
    """
    clockwise_degrees = motor_knob_clockwise_degrees(position_rad)
    if (
        clockwise_degrees
        >= MOTOR_KNOB_CLOCKWISE_RANGE_DEG - MOTOR_KNOB_ENDPOINT_TOLERANCE_DEG
    ):
        interval = MOTOR_RPM_INTERVALS
    else:
        # The epsilon keeps exact 15.6-degree boundaries stable after the
        # PhysX float32 radians -> Python degrees conversion.
        interval = math.floor(
            (clockwise_degrees + MOTOR_KNOB_BOUNDARY_EPSILON_DEG)
            / MOTOR_KNOB_DEGREES_PER_STEP
        )
    interval = min(max(interval, 0), MOTOR_RPM_INTERVALS)
    raw_rpm = MOTOR_RPM_MIN + interval * MOTOR_RPM_STEP

    if (
        held_rpm == MOTOR_RPM_MAX
        and raw_rpm < MOTOR_RPM_MAX
        and clockwise_degrees + MOTOR_KNOB_BOUNDARY_EPSILON_DEG
        >= MOTOR_KNOB_CLOCKWISE_RANGE_DEG - MOTOR_KNOB_MAX_HOLD_HYSTERESIS_DEG
    ):
        return MOTOR_RPM_MAX
    return raw_rpm


def rpm_to_velocity_rad_s(rpm: int | float) -> float:
    """Convert the displayed clockwise RPM setting to the driven joint target."""
    return -float(rpm) * 2.0 * math.pi / 60.0


class StirrerRuntimeBehavior:
    """Drive task 109's speed display and latch stirring on the first press."""

    def __init__(self, env: Any) -> None:
        import warp as wp

        self._wp = wp
        self._heater, self._button_index, button_path = self._find_joint(
            env, MOTOR_BUTTON_JOINT_SUFFIX
        )
        self._knob, self._knob_index, knob_path = self._find_joint(
            env, MOTOR_KNOB_JOINT_SUFFIX
        )
        self._flask, self._stir_index, stir_path = self._find_joint(
            env, FLASK_STIR_JOINT_SUFFIX
        )
        self._instance_root_path = button_path[: -len(MOTOR_BUTTON_JOINT_SUFFIX)]
        for path, suffix in (
            (knob_path, MOTOR_KNOB_JOINT_SUFFIX),
            (stir_path, FLASK_STIR_JOINT_SUFFIX),
        ):
            if path[: -len(suffix)] != self._instance_root_path:
                raise RuntimeError(
                    "Task 109 stirrer joints do not belong to the same asset instance: "
                    f"{button_path!r}, {knob_path!r}, {stir_path!r}"
                )

        targets = wp.to_torch(self._flask.root_view.get_dof_velocity_targets())
        self._env_indices = wp.array(
            list(range(targets.shape[0])),
            dtype=wp.int32,
            device=str(targets.device),
        )
        self._fabric_stage = None
        self._resolve_display_prims()
        self.reset()

    @staticmethod
    def _find_joint(env: Any, path_suffix: str):
        matches = []
        for name, entity in env.scene.articulations.items():
            for index, path in enumerate(entity.root_view.dof_paths[0]):
                if str(path).endswith(path_suffix):
                    matches.append((name, str(path), entity, index))
        if len(matches) != 1:
            paths = [(name, path) for name, path, _, _ in matches]
            raise RuntimeError(
                f"Expected exactly one articulation joint ending in {path_suffix!r}, "
                f"found {len(matches)}: {paths}"
            )
        _, path, entity, index = matches[0]
        return entity, index, path

    def reset(self) -> None:
        self._button_armed = False
        self._release_steps = 0
        self._button_was_pressed = False
        self._stirring = False
        knob_position = self._motor_knob_position()
        clockwise_degrees = motor_knob_clockwise_degrees(knob_position)
        self._selection_active = (
            clockwise_degrees + MOTOR_KNOB_BOUNDARY_EPSILON_DEG
            >= MOTOR_KNOB_SELECTION_DEADBAND_DEG
        )
        self._selected_rpm = selected_motor_rpm(knob_position)
        self._applied_rpm: int | None = None
        self._display_rendered = False
        self._set_stir_velocity(IDLE_TARGET_VELOCITY_RAD_S)
        self._render_display(
            self._selected_rpm if self._selection_active else None
        )

    def update(self) -> None:
        self._update_motor_display()

        if self._stirring:
            return

        position = self._button_position()
        if position <= BUTTON_PRESS_POSITION_M:
            pressed = True
        elif position >= BUTTON_RELEASE_POSITION_M:
            pressed = False
        else:
            pressed = self._button_was_pressed

        if not self._button_armed:
            released = not pressed and position >= BUTTON_RELEASE_POSITION_M
            self._release_steps = self._release_steps + 1 if released else 0
            self._button_armed = self._release_steps >= BUTTON_ARM_RELEASE_STEPS
            self._button_was_pressed = pressed
            return

        if pressed and not self._button_was_pressed:
            self._stirring = True
            self._apply_selected_stir_velocity()
            print(
                "[StirrerRuntimeBehavior] motor button pressed; "
                f"starting flask drive at {self._applied_rpm or 0} rpm",
                flush=True,
            )
        self._button_was_pressed = pressed

    def start_stirring(self) -> None:
        """Latch stirring without a button press. The collection loop never calls this --
        it is for headless verification (benchmark/tools/debug/render_probe.py), where nothing
        drives the motor button, so there is no other way to see the contents spin."""
        self._button_armed = True
        self._stirring = True
        self._apply_selected_stir_velocity()

    def stir_angle_rad(self) -> float:
        """Current angle of the driven flask joint for headless verification."""
        positions = self._wp.to_torch(self._flask.root_view.get_dof_positions())
        return float(positions[0, self._stir_index].item())

    def stir_velocity_rad_s(self) -> float:
        """Current measured flask-joint velocity for headless verification."""
        velocities = self._wp.to_torch(
            self._flask.root_view.get_dof_velocities()
        )
        return float(velocities[0, self._stir_index].item())

    def stir_target_velocity_rad_s(self) -> float:
        """Current flask-joint velocity target for headless verification."""
        targets = self._wp.to_torch(
            self._flask.root_view.get_dof_velocity_targets()
        )
        return float(targets[0, self._stir_index].item())

    def motor_knob_angle_rad(self) -> float:
        """Current control-knob angle, exposed for the task-109 probe."""
        return self._motor_knob_position()

    def displayed_motor_rpm(self) -> int | None:
        """Value represented by the right display, or None while it shows OFF."""
        return self._last_display_rpm if self._display_rendered else None

    def display_probe_state(self) -> dict[str, Any]:
        """Read authored display visibility for the task-109 integration probe."""
        from pxr import UsdGeom

        def is_visible(path: str) -> bool:
            prim = self._stage.GetPrimAtPath(path)
            return (
                prim.IsValid()
                and UsdGeom.Imageable(prim).GetVisibilityAttr().Get()
                != "invisible"
            )

        visible_digits = []
        for slot in self._motor_digit_paths:
            selected = [number for number, path in slot.items() if is_visible(path)]
            visible_digits.append(selected[0] if len(selected) == 1 else None)
        return {
            "temp_off": is_visible(self._temp_off_path),
            "motor_off": is_visible(self._motor_off_path),
            "motor_digits": tuple(visible_digits),
        }

    def set_motor_knob_for_probe(self, clockwise_degrees: float) -> None:
        """Set the real control DOF; only the headless probe calls this helper."""
        clamped_degrees = min(
            max(float(clockwise_degrees), 0.0),
            MOTOR_KNOB_CLOCKWISE_RANGE_DEG,
        )
        self._set_joint_position_for_probe(
            self._knob,
            self._knob_index,
            math.radians(-clamped_degrees),
        )

    def set_motor_button_for_probe(self, position_m: float) -> None:
        """Set the real button DOF so the probe exercises normal press detection."""
        self._set_joint_position_for_probe(
            self._heater,
            self._button_index,
            float(position_m),
        )

    def _button_position(self) -> float:
        positions = self._wp.to_torch(self._heater.root_view.get_dof_positions())
        return float(positions[0, self._button_index].item())

    def _motor_knob_position(self) -> float:
        positions = self._wp.to_torch(self._knob.root_view.get_dof_positions())
        return float(positions[0, self._knob_index].item())

    def _set_stir_velocity(self, velocity_rad_s: float) -> None:
        targets = self._wp.to_torch(
            self._flask.root_view.get_dof_velocity_targets()
        ).clone()
        targets[:, self._stir_index] = float(velocity_rad_s)
        self._flask.root_view.set_dof_velocity_targets(
            self._wp.from_torch(targets),
            self._env_indices,
        )

    def _apply_selected_stir_velocity(self) -> None:
        """Latch the current display setting as the animation speed at startup."""
        rpm = self._selected_rpm if self._selection_active else 0
        if rpm == self._applied_rpm:
            return
        self._set_stir_velocity(rpm_to_velocity_rad_s(rpm))
        self._applied_rpm = rpm

    def _set_joint_position_for_probe(
        self, entity: Any, joint_index: int, position: float
    ) -> None:
        positions = self._wp.to_torch(entity.root_view.get_dof_positions()).clone()
        velocities = self._wp.to_torch(
            entity.root_view.get_dof_velocities()
        ).clone()
        positions[:, joint_index] = float(position)
        velocities[:, joint_index] = 0.0
        entity.root_view.set_dof_positions(
            self._wp.from_torch(positions),
            self._env_indices,
        )
        entity.root_view.set_dof_velocities(
            self._wp.from_torch(velocities),
            self._env_indices,
        )

    def _motor_button_engaged(self) -> bool:
        """True once the start button has left its free position."""
        return self._button_position() <= BUTTON_RELEASE_POSITION_M

    def _update_motor_display(self) -> None:
        # Pressing the start button often backdrives the speed knob a few
        # degrees; freeze the reading for the whole press stroke.
        if self._motor_button_engaged():
            self._render_display(
                self._selected_rpm if self._selection_active else None
            )
            return

        position = self._motor_knob_position()
        clockwise_degrees = motor_knob_clockwise_degrees(position)
        if (
            not self._selection_active
            and clockwise_degrees + MOTOR_KNOB_BOUNDARY_EPSILON_DEG
            >= MOTOR_KNOB_SELECTION_DEADBAND_DEG
        ):
            self._selection_active = True
        if self._selection_active:
            self._selected_rpm = selected_motor_rpm(
                position, held_rpm=self._selected_rpm
            )
        self._render_display(
            self._selected_rpm if self._selection_active else None
        )

    def _resolve_display_prims(self) -> None:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("No active USD stage while resolving the stirrer display")
        self._stage = stage
        self._temp_off_path = self._display_path(TEMP_OFF_PRIM_SUFFIX)
        self._motor_off_path = self._display_path(MOTOR_OFF_PRIM_SUFFIX)
        self._temp_digit_paths, temp_extras = self._resolve_digit_slots(
            TEMP_DIGIT_SLOT_SUFFIXES
        )
        self._motor_digit_paths, motor_extras = self._resolve_digit_slots(
            MOTOR_DIGIT_SLOT_SUFFIXES
        )
        self._extra_digit_paths = [*temp_extras, *motor_extras]

        expected_digit_paths = [
            self._display_path(f"{slot_suffix}/E_{digit}")
            for slot_suffix in (
                *TEMP_DIGIT_SLOT_SUFFIXES,
                *MOTOR_DIGIT_SLOT_SUFFIXES,
            )
            for digit in range(10)
        ]
        required_paths = [
            self._temp_off_path,
            self._motor_off_path,
            *expected_digit_paths,
        ]
        missing = [
            path
            for path in required_paths
            if not self._stage.GetPrimAtPath(path).IsValid()
        ]
        if missing:
            raise RuntimeError(
                "Task 109 stirrer display is missing required prims: "
                + ", ".join(missing)
            )

        # Match the balance-display path: make every digit known to USD and
        # Fabric once before hiding the inactive meshes.
        for path in required_paths:
            self._set_visible(path, True)
        for path in self._extra_digit_paths:
            self._set_visible(path, False)

    def _resolve_digit_slots(
        self, slot_suffixes: tuple[str, ...]
    ) -> tuple[list[dict[int, str]], list[str]]:
        slots: list[dict[int, str]] = []
        extras: list[str] = []
        for suffix in slot_suffixes:
            slot_path = self._display_path(suffix)
            slot_prim = self._stage.GetPrimAtPath(slot_path)
            if not slot_prim.IsValid():
                slots.append({})
                continue
            digits: dict[int, str] = {}
            for child in slot_prim.GetChildren():
                name = child.GetName()
                if not name.startswith("E_"):
                    continue
                suffix_text = name[2:]
                if (
                    len(suffix_text) == 1
                    and suffix_text.isdigit()
                    and 0 <= int(suffix_text) <= 9
                ):
                    digits[int(suffix_text)] = str(child.GetPath())
                else:
                    extras.append(str(child.GetPath()))
            slots.append(digits)
        return slots, extras

    def _display_path(self, suffix: str) -> str:
        return f"{self._instance_root_path}{suffix}"

    def _render_display(self, rpm: int | None) -> None:
        if self._display_rendered and rpm == self._last_display_rpm:
            return

        self._set_visible(self._temp_off_path, True)
        self._set_visible(self._motor_off_path, rpm is None)
        digits = [int(value) for value in f"{rpm:03d}"] if rpm is not None else []

        for slot in self._temp_digit_paths:
            for path in slot.values():
                self._set_visible(path, False)
        for slot_index, slot in enumerate(self._motor_digit_paths):
            selected_digit = digits[slot_index] if digits else None
            for number, path in slot.items():
                self._set_visible(path, number == selected_digit)
        for path in self._extra_digit_paths:
            self._set_visible(path, False)

        self._last_display_rpm = rpm
        self._display_rendered = True

    def _set_visible(self, prim_path: str, visible: bool) -> None:
        from pxr import UsdGeom

        prim = self._stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return
        imageable = UsdGeom.Imageable(prim)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()
        self._set_fabric_visible(prim_path, visible)

    def _set_fabric_visible(self, prim_path: str, visible: bool) -> None:
        try:
            import omni.usd
            import usdrt

            if self._fabric_stage is None:
                stage_id = omni.usd.get_context().get_stage_id()
                if not stage_id:
                    return
                self._fabric_stage = usdrt.Usd.Stage.Attach(stage_id)
            rt_prim = self._fabric_stage.GetPrimAtPath(usdrt.Sdf.Path(prim_path))
            if not rt_prim:
                return
            attribute = rt_prim.GetAttribute("visibility")
            if not attribute:
                attribute = rt_prim.CreateAttribute(
                    "visibility",
                    usdrt.Sdf.ValueTypeNames.Token,
                    custom=False,
                )
            attribute.Set("inherited" if visible else "invisible")
        except Exception:
            # USD remains the renderer fallback when no Fabric stage is attached.
            pass
