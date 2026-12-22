"""Runtime helper: drive the electronic balance's digital display from live
particle physics during TianYi2 data collection.

Mirrors the reference display scripts that used to be bundled with the balance/
weighing-particles chemistry-lab assets (chemistry_lab_items/electronic_balance_001_T1/
resource/tare_display.py, chemistry_lab_items/electronic_balance_Weighing/
resource/weighing_display.py). Those two scripts have since been deleted from the
assets along with their BehaviorScript bindings -- every reference to them below is
to the original vendor implementation, which git history still holds. This module is
called directly from the collection main loop instead of relying on an
omni.behavior.scripting.core.BehaviorScript component -- that mechanism has
never been wired into this repo's automated collection pipeline and its
availability in the current Isaac Sim build is unverified.

Every omni.*/carb/warp/isaaclab_physx import is deferred inside function
bodies so this module stays importable outside a running Isaac Sim process
(e.g. under plain pytest).
"""

from __future__ import annotations

import math
from typing import Any

from benchmark.collection.scene_features.particles import (
    _environment_relative_root,
    particle_config_from_json,
)

_DIGIT_SLOT_NAMES = ("g", "gg", "ggg", "gggg", "ggggg")
_DIGIT_PRIM_PREFIX = "E_"
_DISPLAY_MAX_GRAMS = 9.9999
# Any [particles] TOML whose count*display_mass_kg*1000 exceeds this 9.9999g
# ceiling will saturate the display at 9.9999 and it only starts moving again
# once the counted mass drops back under the cap -- for most of a full pour
# the displayed number would not move. This is a property of the physical
# asset's 5-digit-mesh display, not fixable here -- tune
# count/display_mass_kg in the task's [particles] TOML table to stay under
# the cap if a fuller-range live readout is wanted. physx_mass_kg is the
# rigid-body mass used by PhysX and teleop feel; it does not enter this
# formula. All three particle tasks share display_mass_kg=6e-6, i.e. 0.006g
# per particle counted inside the weighing region. 103/104 spawn 30
# particles (0.180g when all of them are in), and 102 spawns 200 in the
# reagent bottle but targets the same 0.180g by scooping ~30 of them into
# the weighing boat -- even all 200 at once would only read 1.2g,
# comfortably under the ceiling. 104 originally used count=200 with no
# display scaling (30g total), which did saturate for most of a pour; that
# was changed specifically to fix this. See
# test_grams_to_digits_clamps_a_payload_above_the_display_ceiling
# in test_balance_display.py, which regression-anchors the clamping behavior
# itself (using an illustrative payload, not any currently-real task's
# numbers).
#
# Reused verbatim from task 102's chemistry_lab_items/electronic_balance_Weighing/
# resource/weighing_display.py -- electronic_balance_Weighing (task 102) and
# electronic_balance_001_T1 (task 104) share identical physical geometry, so
# this local-frame weighing-region bound transfers as-is. CRITICAL: this
# frame is E_body_1 -- the prim that directly parents the 5 digit slots
# (g/gg/ggg/gggg/ggggg) -- NOT the balance instance root (e.g.
# Electronic_balance_1, the direct child of grabable_items). E_body_1 sits
# ~16.75cm above the instance root in local Z; evaluating these bounds in the
# instance-root frame instead of the E_body_1 frame silently reads 0 forever
# because the weighing pan's true position never falls inside the window.
# _find_balance_digit_slots() below resolves to the E_body_1-equivalent
# prim specifically to keep this correct -- do not "simplify" it back to the
# instance root.
_WEIGHING_LOCAL_AABB_MIN = (-0.080, -0.080, -0.115)
_WEIGHING_LOCAL_AABB_MAX = (0.080, 0.080, -0.085)

_DIAGNOSTIC_INTERVAL_CALLS = 5


def _compute_grams(inside_count: int, display_mass_kg: float) -> float:
    return inside_count * display_mass_kg * 1000.0


def _should_skip_recompute(state: dict[str, Any]) -> bool:
    """True once a static-display task has computed its one-and-only reading.

    Tasks with no balance-related action (e.g. task 103) set
    ``particles.static_display = true`` so the digits are computed once from
    the particles' resting position and then left alone -- every later call
    (the collection main loop calls update_balance_display every ~60 sim
    steps for the whole episode) returns immediately, before any PhysX
    tensor-view read or AABB loop, to avoid paying that cost repeatedly for
    a reading that can never change (nothing in the task ever disturbs the
    particles sitting in the weighing pan).
    """
    return bool(state.get("static_display") and state.get("static_frozen"))


def _grams_to_digits(grams: float) -> list[int]:
    try:
        value = float(grams)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value):
        value = 0.0
    value = min(max(value, 0.0), _DISPLAY_MAX_GRAMS)
    scaled = min(max(int(round(value * 10000.0)), 0), 99999)
    return [int(character) for character in f"{scaled:05d}"]


def _point_in_aabb(
    point: tuple[float, float, float],
    minimum: tuple[float, float, float],
    maximum: tuple[float, float, float],
) -> bool:
    return all(minimum[axis] <= point[axis] <= maximum[axis] for axis in range(3))


def _point_in_weighing_aabb(point: tuple[float, float, float]) -> bool:
    return all(
        _WEIGHING_LOCAL_AABB_MIN[axis] <= point[axis] <= _WEIGHING_LOCAL_AABB_MAX[axis]
        for axis in range(3)
    )


def _particle_root_path(env_prim_path: str, config_root_path: str) -> str:
    """Build the environment-scoped particle root prim path, matching how
    particles.py's spawn_particles_prestartup constructs env_config.root_path
    for spawn_rigid_particles (same _environment_relative_root() + prefix-
    with-env_prim_path formula)."""
    root_suffix = _environment_relative_root(config_root_path)
    return f"{env_prim_path.rstrip('/')}/{root_suffix}"


def _find_digit_slots(root: Any) -> dict[str, Any]:
    from pxr import Usd

    slots: dict[str, Any] = {}
    if root is None:
        return slots
    for prim in Usd.PrimRange(root):
        name = prim.GetName()
        if name in _DIGIT_SLOT_NAMES and name not in slots:
            slots[name] = prim.GetPath()
    return slots


def _find_balance_digit_slots(stage: Any, grabable_items_root_path: str) -> tuple[Any, dict[str, Any]]:
    """Search the grabable_items subtree for the prim carrying all 5 digit
    slots (g/gg/ggg/gggg/ggggg). Returns (digit_slots_parent_path, slot_paths)
    or (None, {}) if no matching prim was found.

    digit_slots_parent_path is the common PARENT of the 5 digit slots (e.g.
    E_body_1), NOT the balance instance root (e.g. Electronic_balance_1, the
    direct child of grabable_items) -- the _WEIGHING_LOCAL_AABB_MIN/MAX
    constants above are defined relative to that parent's local frame. Any
    one slot's path works to derive the parent since all 5 slots share it."""
    root = stage.GetPrimAtPath(grabable_items_root_path)
    if root is None or not root.IsValid():
        return None, {}
    for child in root.GetChildren():
        slots = _find_digit_slots(child)
        if len(slots) == len(_DIGIT_SLOT_NAMES):
            digit_slots_parent_path = next(iter(slots.values())).GetParentPath()
            return digit_slots_parent_path, slots
    return None, {}


def _cache_digit_prim_paths(stage: Any, digit_slot_paths: dict[str, Any]) -> dict[str, dict[int, list[Any]]]:
    from pxr import Usd

    digit_prim_paths: dict[str, dict[int, list[Any]]] = {}
    for slot_name, slot_path in digit_slot_paths.items():
        slot = stage.GetPrimAtPath(slot_path)
        digits: dict[int, list[Any]] = {number: [] for number in range(10)}
        if slot is not None and slot.IsValid():
            for prim in Usd.PrimRange(slot):
                name = prim.GetName()
                if not name.startswith(_DIGIT_PRIM_PREFIX):
                    continue
                suffix = name[len(_DIGIT_PRIM_PREFIX):]
                if suffix.isdigit() and 0 <= int(suffix) <= 9:
                    digits[int(suffix)].append(prim.GetPath())
        digit_prim_paths[slot_name] = digits
    return digit_prim_paths


def _set_fabric_visible(state: dict[str, Any], prim_path: Any, visible: bool) -> None:
    """Mirror a visibility change to Fabric, matching tare_display.py's/
    weighing_display.py's identically named/behaved helpers almost verbatim.
    This repo's simulation config defaults to use_fabric=True, meaning RTX
    renders from Fabric -- a USD-only MakeVisible()/MakeInvisible() call may
    never reach the renderer without this. Caches the attached Fabric stage
    in `state` across calls. Silently no-ops on any failure (missing usdrt,
    no active stage, ...) -- USD remains the fallback visibility mechanism
    for configurations without a Fabric scene delegate."""
    try:
        import omni.usd
        import usdrt

        fabric_stage = state.get("fabric_stage")
        if fabric_stage is None:
            stage_id = omni.usd.get_context().get_stage_id()
            if not stage_id:
                return
            fabric_stage = usdrt.Usd.Stage.Attach(stage_id)
            state["fabric_stage"] = fabric_stage
        rt_prim = fabric_stage.GetPrimAtPath(usdrt.Sdf.Path(str(prim_path)))
        if not rt_prim:
            return
        attribute = rt_prim.GetAttribute("visibility")
        if not attribute:
            attribute = rt_prim.CreateAttribute("visibility", usdrt.Sdf.ValueTypeNames.Token, custom=False)
        attribute.Set("inherited" if visible else "invisible")
    except Exception as exc:
        import os

        if os.environ.get("BALANCE_DISPLAY_DEBUG"):
            print(f"[BalanceDisplay][DEBUG] fabric visibility mirror failed: {type(exc).__name__}: {exc}", flush=True)


def _set_visible(stage: Any, state: dict[str, Any], prim_path: Any, visible: bool) -> None:
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if prim is None or not prim.IsValid():
        return
    imageable = UsdGeom.Imageable(prim)
    if visible:
        imageable.MakeVisible()
    else:
        imageable.MakeInvisible()
    _set_fabric_visible(state, prim_path, visible)


def _set_all_digits_visible(
    stage: Any, state: dict[str, Any], digit_prim_paths: dict[str, dict[int, list[Any]]]
) -> None:
    """Keep every digit mesh visible while Fabric/RTX populates the scene,
    matching tare_display.py's/weighing_display.py's warm-up step. Call this
    once at the end of lazy init, before the first real digit computation --
    otherwise the very first update immediately hides 45 of the 50 digit
    meshes with no warm-up."""
    for digits in digit_prim_paths.values():
        for prim_paths in digits.values():
            for prim_path in prim_paths:
                _set_visible(stage, state, prim_path, True)


def _set_display_digits(stage: Any, state: dict[str, Any], digits: list[int]) -> None:
    if digits == state.get("last_digits"):
        return
    for slot_name, digit in zip(state["digit_slot_names"], digits):
        for number, prim_paths in state["digit_prim_paths"].get(slot_name, {}).items():
            for prim_path in prim_paths:
                _set_visible(stage, state, prim_path, number == digit)
    state["last_digits"] = digits


def _log_once(state: dict[str, Any], key: str, message: str) -> None:
    """Print a [BalanceDisplay] diagnostic message only the first time this
    particular `key` occurs during this run. Mirrors update_balance_display's
    own "log the failure once, then keep going quietly" style used for the
    permanent-disable warning, but for conditions that must NOT permanently
    disable the display (e.g. a transient particle-view error that may
    recover on the next call)."""
    logged_keys = state.setdefault("_logged_once_keys", set())
    if key in logged_keys:
        return
    logged_keys.add(key)
    print(f"[BalanceDisplay] {message}", flush=True)


def _read_particle_world_positions(state: dict[str, Any], particle_root_path: str) -> list[tuple[float, float, float]]:
    """Read the current world position of every particle under
    particle_root_path via the PhysX tensor-view path (matches how
    chemistry_lab_items/electronic_balance_Weighing/resource/weighing_display.py's
    compute_particle_mass_kg/_ensure_physics_views read particle state).

    Unlike a naive port of that reference, this has NO direct-USD-transform
    fallback. This repo's simulation config defaults to use_fabric=True,
    which (per IsaacLab's own SimulationCfg docstring) explicitly disables
    physics-to-USD synchronization -- so UsdGeom.Xformable(prim).
    ComputeLocalToWorldTransform() on a dynamically-spawned particle prim
    would return its frozen spawn-time pose forever, not a live physics
    position, silently looking plausible while never being correct. Note
    this differs from what weighing_display.py itself does: its fallback
    only ever changes how it reads the BALANCE's transform (there is always
    a live articulation view for that), never the particle positions -- when
    weighing_display.py's particle tensor view is unavailable it returns 0.0,
    not frozen USD data. This function does the same: if the tensor-view
    path is unavailable this call, return [] (zero particles read this
    call -- try again next call; state["last_particle_read_status"] records
    why, for the throttled diagnostic print in _update_balance_display_inner).

    Caches the created PhysX rigid-body view in state["particle_view"] and
    reuses it on subsequent calls; only recreates it after a prior call
    raised, mirroring weighing_display.py's cache-and-invalidate-on-error
    pattern instead of creating a fresh view on every single call."""
    import warp as wp

    particle_view = state.get("particle_view")
    if particle_view is None:
        import omni.usd
        from isaaclab_physx.physics import PhysxManager

        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath(particle_root_path)
        if root is None or not root.IsValid() or not root.GetChildren():
            # Particles not spawned into this env (yet) -- expected early on;
            # try again next call, don't cache a view against an empty path.
            state["last_particle_read_status"] = "no_particles_in_stage"
            return []

        simulation_view = PhysxManager.get_physics_sim_view()
        if simulation_view is None:
            # Physics isn't ready yet this call. This is an explicit,
            # expected transient condition, not an error -- do not raise
            # (which would get swallowed by the caller's broad except and
            # look identical to any other failure) and do not fall back to
            # anything: just try again next call.
            state["last_particle_read_status"] = "physics_sim_view_not_ready"
            return []
        try:
            particle_view = simulation_view.create_rigid_body_view(f"{particle_root_path}/*")
        except Exception as exc:
            _log_once(
                state,
                "particle_view_create_error",
                f"failed to create particle rigid-body view for {particle_root_path}/*: "
                f"{type(exc).__name__}: {exc}",
            )
            state["last_particle_read_status"] = "view_create_error"
            return []
        state["particle_view"] = particle_view

    try:
        transforms = wp.to_torch(particle_view.get_transforms())
    except Exception as exc:
        # Invalidate the cached view so the next call recreates it from
        # scratch, matching weighing_display.py's compute_particle_mass_kg
        # (it sets self._particle_view = None on any read failure).
        state["particle_view"] = None
        _log_once(
            state,
            "particle_view_read_error",
            f"failed to read particle transforms: {type(exc).__name__}: {exc}",
        )
        state["last_particle_read_status"] = "read_error"
        return []

    state["last_particle_read_status"] = "tensor_view_ok"
    return [
        (float(transforms[i, 0]), float(transforms[i, 1]), float(transforms[i, 2]))
        for i in range(transforms.shape[0])
    ]


def _compute_world_to_balance_transform(stage: Any, balance_prim_path: Any) -> Any:
    """Compute the balance's world-to-local transform once per update call --
    callers must reuse the returned matrix for every particle instead of
    recomputing/inverting it per particle."""
    from pxr import Usd, UsdGeom

    balance_prim = stage.GetPrimAtPath(balance_prim_path)
    balance_to_world = UsdGeom.Xformable(balance_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return balance_to_world.GetInverse()


def _transform_point_to_balance_local(
    world_to_balance: Any, point: tuple[float, float, float]
) -> tuple[float, float, float]:
    from pxr import Gf

    local = world_to_balance.Transform(Gf.Vec3d(*point))
    return (float(local[0]), float(local[1]), float(local[2]))


def ensure_balance_display(env_prim_path: str, state: dict[str, Any]) -> Any:
    """Resolve the balance's five digit slots and cache them in ``state``. Idempotent --
    the first call does the stage traversal, later ones return the cached stage straight
    away. Returns the USD stage so callers can reuse it.

    Split out of ``_update_balance_display_inner`` so the particle path (102/103/104) and
    the tare path (101, benchmark/collection/runtime_behaviors/balance_tare.py) drive the
    same digits through one piece of code instead of two that can disagree."""
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    if state.get("display_initialized"):
        return stage

    grabable_items_root = f"{env_prim_path.rstrip('/')}/generated_scene/grabable_items"
    balance_path, digit_slot_paths = _find_balance_digit_slots(stage, grabable_items_root)
    if balance_path is None:
        raise RuntimeError(
            f"No balance prim with all 5 digit slots found under {grabable_items_root}"
        )
    state["balance_prim_path"] = balance_path
    state["digit_slot_names"] = _DIGIT_SLOT_NAMES
    state["digit_prim_paths"] = _cache_digit_prim_paths(stage, digit_slot_paths)
    state["last_digits"] = None
    # Keep every digit renderable while Fabric/RTX populates the scene,
    # before the first real digit-hiding computation (Finding 3).
    _set_all_digits_visible(stage, state, state["digit_prim_paths"])
    state["display_initialized"] = True
    return stage


def set_balance_display_grams(env_prim_path: str, grams: float, state: dict[str, Any]) -> None:
    """Draw a gram reading onto the balance's five digit meshes.

    Same never-raises contract as ``update_balance_display``: any internal failure disables
    further display writes for the rest of the run rather than taking collection down with
    it. Writing the same value twice in a row is free -- ``_set_display_digits`` short-
    circuits on unchanged digits."""
    if state.get("disabled"):
        return
    try:
        stage = ensure_balance_display(env_prim_path, state)
        digits = _grams_to_digits(grams)
        import os

        if os.environ.get("BALANCE_DISPLAY_DEBUG"):
            print(f"[BalanceDisplay][DEBUG] grams={grams!r} digits={digits!r}", flush=True)
        _set_display_digits(stage, state, digits)
    except Exception as exc:  # noqa: BLE001 -- display updates must never break real collection
        print(
            f"[BalanceDisplay] disabling dynamic display after error: {type(exc).__name__}: {exc}",
            flush=True,
        )
        state["disabled"] = True


def update_balance_display(
    env_prim_path: str,
    particles_payload: str | None,
    state: dict[str, Any],
) -> None:
    """Recompute and redraw the balance's 5-digit display from the current
    total mass of particles inside the weighing region. Call this
    periodically (e.g. every ~60 sim steps) from the collection main loop,
    after env.step(). Safe to call every frame -- internally throttled by
    the caller, not by this function. Never raises: any internal error
    disables further updates for the rest of this run and is logged once."""
    if particles_payload is None:
        return
    if state.get("disabled"):
        return

    try:
        _update_balance_display_inner(env_prim_path, particles_payload, state)
    except Exception as exc:  # noqa: BLE001 -- display updates must never break real collection
        print(
            f"[BalanceDisplay] disabling dynamic display after error: {type(exc).__name__}: {exc}",
            flush=True,
        )
        state["disabled"] = True


def count_particles_in_weighing_region(
    env_prim_path: str,
    particles_payload: str,
    state: dict[str, Any],
) -> int:
    """Honest particle count inside the balance's weighing region right now --
    the exact same read+transform+AABB-membership routine that drives the
    digital display's grams, minus the digit-mesh drawing. Exists so
    eval-time success judging (check_methods.py's ``particles_in_weighing_region``)
    and the teleop-time readout are provably the same signal instead of two
    independent implementations that could quietly disagree.

    Unlike ``update_balance_display``, this ALWAYS recomputes -- it never
    consults/honors ``state["static_display"]``/``state["disabled"]``. Those
    flags exist to let a frozen *visual* readout stop paying for tensor-view
    reads once a task's [particles] table promises the count can never
    change again; a step's pass/fail must reflect the true current count on
    every call regardless, so this function does not skip anything and does
    not touch ``state["disabled"]``. Raises on internal failure (missing
    physics view, bad payload, ...) -- callers that need judging code to
    never crash the episode should catch around this call themselves,
    unlike ``update_balance_display``'s own catch-and-disable contract.
    """
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    ensure_balance_display(env_prim_path, state)

    if "particle_root_path" not in state:
        config = particle_config_from_json(particles_payload)
        state["particle_root_path"] = _particle_root_path(env_prim_path, config.root_path)

    world_positions = _read_particle_world_positions(state, state["particle_root_path"])
    world_to_balance = _compute_world_to_balance_transform(stage, state["balance_prim_path"])
    inside_count = 0
    for point in world_positions:
        local_point = _transform_point_to_balance_local(world_to_balance, point)
        if _point_in_weighing_aabb(local_point):
            inside_count += 1
    return inside_count


def _update_balance_display_inner(
    env_prim_path: str,
    particles_payload: str,
    state: dict[str, Any],
) -> None:
    import omni.usd

    stage = omni.usd.get_context().get_stage()

    ensure_balance_display(env_prim_path, state)

    if not state.get("initialized"):
        config = particle_config_from_json(particles_payload)
        state["display_mass_kg"] = config.display_mass_kg
        state["static_display"] = config.static_display
        state["particle_root_path"] = _particle_root_path(env_prim_path, config.root_path)
        # Set only at the very end, after everything above that can raise
        # has already succeeded -- this guard's correctness must not depend
        # on state["disabled"] happening to be checked first by the caller.
        state["initialized"] = True

    if _should_skip_recompute(state):
        return

    world_positions = _read_particle_world_positions(state, state["particle_root_path"])
    world_to_balance = _compute_world_to_balance_transform(stage, state["balance_prim_path"])
    inside_count = 0
    for point in world_positions:
        local_point = _transform_point_to_balance_local(world_to_balance, point)
        if _point_in_weighing_aabb(local_point):
            inside_count += 1

    grams = _compute_grams(inside_count, state["display_mass_kg"])
    digits = _grams_to_digits(grams)
    _set_display_digits(stage, state, digits)

    if state.get("static_display"):
        state["static_frozen"] = True

    diag_calls = state.get("diag_call_count", 0) + 1
    state["diag_call_count"] = diag_calls
    if diag_calls % _DIAGNOSTIC_INTERVAL_CALLS == 0:
        print(
            "[BalanceDisplay:state] "
            f"particles_read={len(world_positions)} inside_aabb={inside_count} "
            f"read_path={state.get('last_particle_read_status')} "
            f"grams={grams:.4f} digits={digits}",
            flush=True,
        )


class BalanceDisplayRuntimeBehavior:
    """把数显包成跟 stirrer / balance_tare 一样的运行时行为,让采集主循环一视同仁地驱动。

    不进 ``runtime_behaviors`` 注册表:注册表按任务名取行为,而数显该不该开的条件是
    "这个任务有没有 ``[particles]``" —— TOML 里已经写了。按任务名再注册一遍等于把同一个
    事实抄两份,以后新增带颗粒的任务就多一个会忘记同步的地方。所以由主循环按
    ``particles_payload is not None`` 直接构造。

    101 不走这里:它没有 ``[particles]``,数显由 ``balance_tare`` 自己驱动(去皮后要把读数
    按住在 0,不能被这里按颗粒重量刷回去)。
    """

    #: 每多少个仿真步刷一次数显。60 步约合 1 秒,再密没有意义:读数本身就是给操作员看的,
    #: 而每次刷新都要遍历颗粒的 PhysX tensor view。
    UPDATE_INTERVAL_STEPS = 60

    def __init__(self, env_prim_path: str, particles_payload: str) -> None:
        self._env_prim_path = env_prim_path
        self._particles_payload = particles_payload
        self._state: dict[str, Any] = {}
        self._step = 0

    def reset(self) -> None:
        """故意什么都不做 —— 这一层的状态本来就该跨子任务活着。

        协议要求有这个方法,但清掉状态会改变原有行为,而且三处都是往坏了改:

        * ``disabled`` 标志:``update_balance_display`` 的契约是"任何内部错误都让数显
          停在那儿、这一轮跑完之前不再更新,而且只记一次日志"。子任务重置就清掉它,
          等于每段重新踩一次同一个错、日志刷一遍。
        * 缓存的 digit prim 路径:``env.reset()`` 不重建 stage,路径仍然有效,清了只是
          白白重新解析一遍。
        * 节流相位:重置前后都是 60 步一刷,归不归零没有区别。
        """

    def update(self) -> None:
        self._step += 1
        if self._step % self.UPDATE_INTERVAL_STEPS:
            return
        update_balance_display(self._env_prim_path, self._particles_payload, self._state)
