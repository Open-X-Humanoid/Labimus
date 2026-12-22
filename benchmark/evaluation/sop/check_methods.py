# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Predicates behind each SOP step's ``check_method``.

Compiles a ``ProtocolSpec`` into ``{step_name: predicate(env) -> bool tensor}`` for
``SopStepTracker``. State is read from the physics tensors (warp-backed), never
from USD -- under the fabric pipeline USD xforms stay frozen at the reset pose.

Deliberately **not** a port of the original dispatcher's fall-through behaviour.
The original logs a warning and returns ``False`` for an unrecognised method,
which silently turns that step into one that can never pass; compiling raises
instead, so a spec/dispatcher mismatch surfaces before an evaluation runs rather
than as a quietly depressed SP. (This is how the ``grasp`` vs ``grasped`` naming
mismatch in the shipped solid-weighing spec went unnoticed.)

Implemented today: ``joint_state``, ``pipette_operation``, ``inside``, ``point_in_container``,
``robot_at_location``, ``particles_in_weighing_region``, ``particles_in_container``,
``grasped``, ``grasped_lifted``, ``placed`` -- checks
against real, directly-measured physics state (joint DOF position, rigid-body
AABB, articulation body position, PhysX particle tensor view, and now
fingertip/joint/velocity tensors for ``grasped``). ``grasp`` (singular, a spec
typo -- see ``_UNSUPPORTED``) and ``weighed`` still raise: in the original
they are, respectively, an unreachable dispatcher branch and an unconditional
``return True`` that never reads target_mass/tolerance, and porting either
would carry a fake signal into Arena.

``grasped`` (2026-09-04, task-owner directive: "Tier 1" -- distance + joint
closure + velocity coupling, no new ``ContactSensor`` infrastructure) is a
proxy, not a force-closure guarantee -- see ``_grasped_predicate``'s own
docstring for the full rationale and the mainstream-benchmark survey it is
based on (Isaac Lab's own ``stack`` task uses the same building blocks:
EE-to-object distance + gripper-joint displacement from the open pose; this
adds a velocity-coupling term Isaac Lab's version does not have, and swaps
"gripper joint" for "two of this 5-finger hand's flexion joints" since
Tianyi2 is not a parallel-jaw gripper).
"""
from __future__ import annotations

from typing import Any, Callable, Dict

import torch

# Simulator-backed imports are deferred into the predicate factories: the module
# also carries `_UNSUPPORTED`, which callers (and tests) need to consult without a
# running simulator. A module-level import of terminations/isaaclab makes merely
# reading that registry depend on Isaac being importable.


def _joint_state_predicate(
    step: Any, asset_name: str, joint_name: str, joint_offsets: Dict[str, float] | None = None
) -> Callable[[Any], torch.Tensor]:
    """Joint position against ``step.threshold``.

    Sign convention inherited from the original: a non-negative threshold means
    "opened past it" (``pos > thr``), a negative one means "closed/pressed past it"
    (``pos < thr``).

    That convention cannot express "closed" for a joint whose closed position *is*
    zero and whose range is non-negative -- any ``pos < negative`` is unreachable.
    The tare balance's door is exactly that ([0, 0.15]). ``comparison`` overrides
    the inferred direction so such a step can be written as ``below 0.02`` instead
    of a sign trick; the sign rule still applies when it is absent, so existing
    specs are unaffected.

    ``joint_name`` is an ``isaaclab`` name-matching regex (``find_joints``/
    ``resolve_matching_names`` use ``re.fullmatch`` against each real joint name,
    so an exact literal joint name -- the common case -- can only ever match that
    one joint, never accidentally spill onto a same-prefixed sibling like
    ``"...up"`` vs. ``"...up2"``). When the pattern matches more than one joint
    (e.g. ``"PrismaticJoint_Electronic_balance_(left|up|right)"`` for a
    multi-panel sliding door), the step passes only once *every* matched joint
    individually satisfies the comparison -- "the door is closed" must mean
    every physical panel is closed, not merely whichever one ``find_joints``
    happened to resolve first.

    Optional binding offsets translate asset-specific joint zero points into
    the protocol's physical coordinate (e.g. the authored-open balance's right
    door has q in [-0.15, 0], so q + 0.15 is its opening in metres).
    """
    threshold = float(step.threshold)
    comparison = (getattr(step, "comparison", None) or "").strip().lower()
    if comparison not in ("", "above", "below", "between"):
        raise ValueError(
            f"step {step.name!r}: comparison must be 'above', 'below', or 'between', got {comparison!r}"
        )
    below = comparison == "below" if comparison else threshold < 0
    if comparison == "between" and getattr(step, "threshold_high", None) is None:
        raise ValueError(f"step {step.name!r}: comparison 'between' requires threshold_high")
    high = float(step.threshold_high) if comparison == "between" else None

    def predicate(env: Any) -> torch.Tensor:
        import warp as wp

        asset = env.scene[asset_name]
        joint_ids, joint_names = asset.find_joints(joint_name)
        if not joint_ids:
            raise RuntimeError(f"joint {joint_name!r} not found on asset {asset_name!r}")
        pos = wp.to_torch(asset.data.joint_pos)[:, joint_ids]  # (num_envs, len(joint_ids))
        if joint_offsets:
            unknown = set(joint_offsets) - set(joint_names)
            if unknown:
                raise ValueError(f"joint offsets refer to unmatched joints: {sorted(unknown)}")
            offsets = torch.tensor(
                [joint_offsets.get(name, 0.0) for name in joint_names], dtype=pos.dtype, device=pos.device
            )
            pos = pos + offsets
        if high is not None:
            satisfied = (pos >= threshold) & (pos <= high)
        else:
            satisfied = pos < threshold if below else pos > threshold
        return satisfied.all(dim=-1)

    return predicate


class _PipetteOperation:
    """Bottle aspiration on rebound; funnel dispensing on a fresh press.

    Aspiration may enter the zone already depressed. It must still show a
    rebound while in the bottle. Dispensing must observe release and a new
    press inside the funnel; a carried-over held button is not an event.
    These are operation proxies, not measured liquid volume.
    """
    def __init__(self, step, binding):
        import math

        self.step, self.binding = step, binding
        self.operation = step.action_type
        if self.operation not in ("aspirate", "dispense"):
            raise ValueError("pipette_operation requires aspirate or dispense action_type")
        self.rebound = float(step.rebound_distance)
        if not math.isfinite(self.rebound) or self.rebound <= 0:
            raise ValueError("pipette_operation requires positive rebound_distance")
        if step.threshold_high is None:
            raise ValueError("pipette_operation requires threshold_high for release")
        self.release = float(step.threshold_high)
        if not (math.isfinite(step.threshold) and math.isfinite(self.release)
                and step.threshold < self.release <= 0):
            raise ValueError("pipette_operation requires threshold < threshold_high <= 0")
        self.zone = _point_in_container_predicate(
            step, binding["asset_name"], binding["body_name"],
            binding["container_prim_path"], binding.get("point_offset"),
        )
        self.state = None
        self.minimum = None

    def reset(self, env_ids):
        if self.state is not None:
            self.state[env_ids] = 0
            self.minimum[env_ids] = float("inf")

    def __call__(self, env):
        in_zone = self.zone(env)
        return self._update(env, in_zone, torch.ones_like(in_zone))

    def evaluate_active(self, env, active):
        if not bool(active.any()):
            self.reset(torch.arange(active.numel(), device=active.device))
            return torch.zeros_like(active)
        return self._update(env, self.zone(env), active)

    def _update(self, env, in_zone, active):
        import warp as wp

        asset = env.scene[self.binding["asset_name"]]
        ids, _ = asset.find_joints(self.binding["joint_name"])
        if len(ids) != 1:
            raise RuntimeError("pipette_operation requires exactly one button joint")
        q = wp.to_torch(asset.data.joint_pos)[:, ids[0]]
        if self.state is None:
            self.state = torch.zeros_like(q, dtype=torch.long)
            self.minimum = torch.full_like(q, float("inf"))
        valid = in_zone & active & torch.isfinite(q)
        self.state[~valid] = 0
        self.minimum[~valid] = float("inf")
        depressed = valid & (q <= self.step.threshold)
        if self.operation == "aspirate":
            self.minimum[depressed] = torch.minimum(self.minimum[depressed], q[depressed])
            completed = valid & torch.isfinite(self.minimum) & (q - self.minimum >= self.rebound)
            self.minimum[completed] = float("inf")
        else:
            completed = depressed & (self.state == 1)
            self.state[valid & (q >= self.release)] = 1
            self.state[completed] = 0
        return completed


def _inside_predicate(
    step: Any, object_asset_name: str, object_prim_path: str, container_prim_path: str
) -> Callable[[Any], torch.Tensor]:
    """World-frame AABB containment with the step's 6-vector tolerance.

    Reuses the containment rule already checked against the original numpy
    implementation over 20k randomized cases.
    """
    tolerance = tuple(step.inside_tolerance) if step.inside_tolerance else (0.01,) * 6

    def predicate(env: Any) -> torch.Tensor:
        from benchmark.evaluation.terminations import _aabb_inside, _container_aabb, _object_aabb
        from isaaclab.managers import SceneEntityCfg

        object_cfg = SceneEntityCfg(object_asset_name)
        tol = torch.as_tensor(tolerance, dtype=torch.float32, device=env.device)
        c_min, c_max = _container_aabb(env, container_prim_path)
        o_min, o_max = _object_aabb(env, object_cfg, object_prim_path)
        return _aabb_inside(o_min, o_max, c_min, c_max, tol)

    return predicate


def _point_in_container_predicate(
    step: Any, asset_name: str, body_name: str, container_prim_path: str,
    point_offset: tuple[float, float, float] | None = None,
) -> Callable[[Any], torch.Tensor]:
    """A named body's origin or rotated local point inside a container's AABB.

    Exists for "the business end of a grasped tool reached the target zone"
    steps where the WHOLE tool's ``inside``/``_object_aabb`` AABB is a poor
    fit -- e.g. task 106's 33.7 cm pipette gun dipped into a 13.2 cm bottle or
    an 8.2 cm funnel mouth: requiring the tool's *entire* bounding box inside
    the container's makes the tolerance swallow most of the gun's own length
    before it can ever pass, at which point the check stops constraining
    anything (see the ``pipette_at_bottle``/``pipette_at_funnel`` steps in
    ``cfg_pipette_liquid_transfer_task.toml`` for the fuller writeup this
    replaces).

    Reads ``asset.data.body_pos_w`` for the resolved body directly -- true
    forward-kinematics world position from the physics tensors, already
    accounting for whatever orientation the grasped tool is currently held at.
    A separate spout link can be queried directly. For the current blue pipette,
    whose tip is rigid geometry under E_body_3, ``point_offset`` identifies the
    nozzle in that body's local coordinates and is rotated by the live pose.

    ``body_name`` must resolve to exactly one body via ``asset.find_bodies``:
    an ambiguous pattern raises rather than silently picking the first match
    (same discipline as ``robot_at_location``'s ``body_name`` lookup).

    Reuses ``inside_tolerance`` (the same 6-vector field ``inside`` reads) and
    ``_aabb_inside``/``_container_aabb`` from ``terminations`` -- a point is
    just the degenerate case of an object AABB with zero extent, so the same
    containment rule applies unmodified.
    """
    tolerance = tuple(step.inside_tolerance) if step.inside_tolerance else (0.01,) * 6
    if len(tolerance) != 6:
        raise ValueError(f"step {step.name!r}: inside_tolerance must have 6 entries, got {len(tolerance)}")

    def predicate(env: Any) -> torch.Tensor:
        import warp as wp

        from benchmark.evaluation.terminations import _aabb_inside, _container_aabb

        asset = env.scene[asset_name]
        body_ids, body_names = asset.find_bodies(body_name)
        if not body_ids:
            raise RuntimeError(f"point_in_container: body {body_name!r} not found on asset {asset_name!r}")
        if len(body_ids) > 1:
            raise RuntimeError(
                f"point_in_container: body pattern {body_name!r} on asset {asset_name!r} matched "
                f"more than one body ({body_names}); this check needs exactly one"
            )
        point = wp.to_torch(asset.data.body_pos_w)[:, body_ids[0], :]  # (N, 3)
        if point_offset is not None:
            # Simulator tensors use xyzw. Rotate the authored body-local tip,
            # rather than treating the tool body's origin as the nozzle.
            q = wp.to_torch(asset.data.body_quat_w)[:, body_ids[0], :]
            offset = torch.as_tensor(point_offset, dtype=point.dtype, device=point.device).expand_as(point)
            cross = 2 * torch.cross(q[:, :3], offset, dim=-1)
            point = point + offset + q[:, 3:] * cross + torch.cross(q[:, :3], cross, dim=-1)
        c_min, c_max = _container_aabb(env, container_prim_path)
        tol = torch.as_tensor(tolerance, dtype=torch.float32, device=env.device)
        return _aabb_inside(point, point, c_min, c_max, tol)

    return predicate


def _robot_at_location_predicate(
    step: Any, target_xy: tuple[float, float], body_name: str | None
) -> Callable[[Any], torch.Tensor]:
    """Robot body within ``step.tolerance`` metres (world-frame XY) of ``target_xy``.

    For "has the robot navigated to this workstation" steps (paper's mobile
    manipulation tasks), not fine placement -- there is no orientation check and
    no z check: navigation targets are floor waypoints, and a mobile base's z is
    fixed by its own suspension/leg controller, not by anything this step judges.

    ``body_name=None`` reads the articulation root (``root_pos_w``); most tasks
    should instead pass the embodiment's own command-frame body (e.g. tienkung3's
    ``"pelvis"``, ``get_command_body_name()``) explicitly, since "articulation
    root" is a USD authoring detail, not necessarily the same link the task's
    spawn/navigation coordinates were authored against.

    ``step.tolerance`` is a plain radius, not a 6-vector like ``inside``'s -- a
    navigation arrival check has no "container" to slacken against, just "close
    enough to this point on the floor".
    """
    radius = float(step.tolerance)
    if radius <= 0.0:
        raise ValueError(
            f"step {step.name!r}: robot_at_location requires tolerance > 0 (metres), got {radius}"
        )
    if len(target_xy) != 2:
        raise ValueError(f"step {step.name!r}: robot_at_location target_xy must have 2 entries")
    target = tuple(float(v) for v in target_xy)

    def predicate(env: Any) -> torch.Tensor:
        import warp as wp

        robot = env.scene["robot"]
        if body_name is None:
            pos_w = wp.to_torch(robot.data.root_pos_w)[:, :2]
        else:
            body_ids, _ = robot.find_bodies(body_name)
            if not body_ids:
                raise RuntimeError(f"robot_at_location: robot body {body_name!r} not found")
            pos_w = wp.to_torch(robot.data.body_pos_w)[:, body_ids[0], :2]
        target_t = torch.as_tensor(target, dtype=pos_w.dtype, device=pos_w.device)
        distance = torch.linalg.norm(pos_w - target_t, dim=-1)
        return distance <= radius

    return predicate


def _particles_in_weighing_region_predicate(
    step: Any, particles_task_id: str
) -> Callable[[Any], torch.Tensor]:
    """Particle count inside a balance's weighing region vs. ``step.threshold``.

    Delegates the actual read+transform+AABB-membership work to
    ``balance_display.count_particles_in_weighing_region`` -- the exact routine
    that also drives that balance's own digital-display grams during
    collection -- so a step's pass/fail and the number an operator/policy would
    see on the display are provably the same physics signal, not two
    independent reads that could disagree.

    Only meaningful for a task whose scene has a real balance with particles
    anchored on/around its weighing pan (e.g. 102, 104): the local AABB baked
    into ``count_particles_in_weighing_region`` is that balance's pan region,
    not a generic container. ``particles_task_id`` is the *collection* task
    id/TOML path (e.g. ``"102"``) whose ``[particles]`` table describes the
    spawned particles -- mirrors ``EvalTaskSpec.particles_task_id``, which is
    what actually spawns them into the eval scene (see eval_tianyi2.py); this
    binding re-parses the same TOML rather than threading the CLI's already-
    serialized payload through ``env``, keeping this predicate's only input
    the ``env`` object like every other check_method here.

    ``step.threshold`` is a target particle *count* (not grams) -- easier to
    reason about here since grams is a deterministic, lossy function of count
    (``count * display_mass_kg * 1000``); ``step.comparison`` ("above"/"below")
    is required (no sign-inference default, unlike ``joint_state``) because a
    bare count has no natural "negative means closed" convention to fall back
    on.
    """
    threshold = float(step.threshold)
    comparison = (getattr(step, "comparison", None) or "").strip().lower()
    if comparison not in ("above", "below"):
        raise ValueError(
            f"step {step.name!r}: particles_in_weighing_region requires an explicit "
            f"comparison of 'above' or 'below', got {comparison!r}"
        )
    below = comparison == "below"
    state: Dict[str, Any] = {}

    def predicate(env: Any) -> torch.Tensor:
        from benchmark.collection.config_loader import load_task_config
        from benchmark.collection.runtime_behaviors.balance_display import (
            count_particles_in_weighing_region,
        )
        from benchmark.collection.scene_features.particles import particle_config_to_json

        if "particles_payload" not in state:
            particles_config = load_task_config(particles_task_id).particles
            if particles_config is None:
                raise RuntimeError(
                    f"particles_in_weighing_region: collection task {particles_task_id!r} "
                    "has no [particles] table"
                )
            state["particles_payload"] = particle_config_to_json(particles_config)

        env_prim_path = env.scene.env_prim_paths[0]
        count = count_particles_in_weighing_region(env_prim_path, state["particles_payload"], state)
        result = count < threshold if below else count > threshold
        return torch.full((env.num_envs,), bool(result), dtype=torch.bool, device=env.device)

    return predicate


def _particles_in_container_predicate(
    step: Any, particles_task_id: str, container_prim_path: str
) -> Callable[[Any], torch.Tensor]:
    """Particle count inside an arbitrary static container's world AABB vs.
    ``step.threshold`` -- generalizes ``_particles_in_weighing_region_predicate``
    (which is hardwired to one balance's fixed LOCAL-frame pan region) to any
    container prim, e.g. 104's round-bottom flask body.

    Task-owner directive (2026-09-06): 104's ``pour_into_flask`` used to only
    check "particles left the weighing boat's region" (a real but weaker
    partial signal -- see this protocol's own header comment/git history for
    why) because confirming arrival needed exactly this generic "particle
    count inside an arbitrary container" primitive, which did not exist yet.
    This closes that gap by reusing ``terminations._container_aabb`` -- the
    SAME live-measured (``UsdGeom.BBoxCache``), per-env-cached world AABB every
    ``inside``/``point_in_container`` step already relies on for its target
    container -- instead of adding a second, flask-specific hardcoded AABB
    constant. No local-frame transform is needed here (unlike the weighing-
    region version): both ``_container_aabb`` and the particle positions read
    below are already in world space.

    Particle positions come from the same PhysX rigid-body tensor view
    ``_particles_in_weighing_region_predicate`` uses
    (``balance_display._read_particle_world_positions``) -- so a flask-arrival
    read and a weighing-pan read are provably the same underlying physics
    signal, just pointed at different AABBs.

    ``particles_task_id`` is the *collection* task id/TOML path whose
    ``[particles]`` table describes the spawned particles (mirrors
    ``EvalTaskSpec.particles_task_id``). ``container_prim_path`` is the
    ``{ENV_REGEX_NS}``-templated prim path of the container to count inside
    (e.g. the flask body's own sub-prim, not its holder/stand).
    """
    threshold = float(step.threshold)
    comparison = (getattr(step, "comparison", None) or "").strip().lower()
    if comparison not in ("above", "below"):
        raise ValueError(
            f"step {step.name!r}: particles_in_container requires an explicit "
            f"comparison of 'above' or 'below', got {comparison!r}"
        )
    below = comparison == "below"
    state: Dict[str, Any] = {}

    def predicate(env: Any) -> torch.Tensor:
        from benchmark.collection.config_loader import load_task_config
        from benchmark.collection.runtime_behaviors.balance_display import (
            _particle_root_path,
            _read_particle_world_positions,
        )
        from benchmark.evaluation.terminations import _container_aabb

        if "particle_root_path" not in state:
            particles_config = load_task_config(particles_task_id).particles
            if particles_config is None:
                raise RuntimeError(
                    f"particles_in_container: collection task {particles_task_id!r} "
                    "has no [particles] table"
                )
            env_prim_path = env.scene.env_prim_paths[0]
            state["particle_root_path"] = _particle_root_path(env_prim_path, particles_config.root_path)

        world_positions = _read_particle_world_positions(state, state["particle_root_path"])
        c_min, c_max = _container_aabb(env, container_prim_path)
        c_min_list = [float(v) for v in c_min.tolist()]
        c_max_list = [float(v) for v in c_max.tolist()]
        count = sum(
            1
            for point in world_positions
            if all(c_min_list[axis] <= point[axis] <= c_max_list[axis] for axis in range(3))
        )
        result = count < threshold if below else count > threshold
        return torch.full((env.num_envs,), bool(result), dtype=torch.bool, device=env.device)

    return predicate


def _grasped_predicate(
    step: Any,
    robot_asset_name: str,
    hand_side: str,
    object_asset_name: str,
    object_body_name: str | None = None,
    object_grasp_bounds: Any = None,
    *,
    require_thumb_closure: bool = True,
) -> Callable[[Any], torch.Tensor]:
    """"Is ``hand_side``'s hand currently holding ``object_asset_name``" --
    Tier-1 proxy (task-owner directive, 2026-09-04): fingertip proximity +
    finger-joint closure + object/hand velocity coupling. No new
    ``ContactSensor``/PhysX-contact-report infrastructure; every tensor read
    here is one the physics step already produces for its own bookkeeping
    (``body_pos_w``, ``joint_pos``, ``body_lin_vel_w``, ``root_lin_vel_w`` --
    the same lazily-cached-per-step ``@property`` pattern ``_point_in_container_predicate``
    and ``_robot_at_location_predicate`` already read from), so this adds no
    measurable per-step cost.

    Surveyed against six mainstream manipulation benchmarks before choosing
    this design (ManiSkill, robosuite, RLBench, Isaac Lab's own manager-based
    tasks, OmniGibson/BEHAVIOR-1K, CALVIN): every one of them combines a
    SUBSET of {bilateral finger contact, contact-force magnitude, contact-
    normal/pinch-angle, EE-to-object distance, gripper-joint closure, lift-
    off-support, velocity settle}; none combines all of them, and the two
    that need no new sensors at all -- Isaac Lab's own ``stack`` task
    (``isaaclab_tasks/manager_based/manipulation/stack/mdp/observations.py::object_grasped``:
    object-to-EE-frame distance < 6 cm AND gripper joint displaced from its
    open value past a threshold) and CALVIN's contact-set-cardinality test --
    are the closest fit to what Tianyi2's tensor-only physics view can cheaply
    answer today. This predicate is Isaac Lab's ``stack`` design, adapted for
    a 5-finger dexterous hand (no single "gripper joint", so "closure" checks
    two independent finger groups instead of one) plus an added velocity-
    coupling term (object velocity tracks the hand's, catching a "fingers
    curled near the object but it never actually moved with the hand" false
    positive that pure distance+closure cannot).

    ``require_thumb_closure=False`` is reserved for ``_LiftedGrasp``, which
    replaces thumb flexion with additional continuous-grip co-lift evidence.
    Direct ``grasped`` checks retain the thumb-flexion requirement.

    Three conditions, all required (bool AND):

    1. **Fingertip proximity**: the object is within ``step.tolerance`` metres
       (default 0.08 m if unset/0.0) of BOTH the thumb's tip/touch links AND
       at least one of the other four fingers' tip/touch links. This checks
       two finger groups; it does not measure contact normals or guarantee
       geometric opposition. Uses whichever of the (up to 3) thumb bodies and (up to 8)
       other-finger bodies is closest each step -- no assumption about which
       specific finger ends up doing the pinching.
    2. **Finger closure**: ``hand_side``'s thumb *and* at least one other
       finger's driven proximal joint (the flexion DOF; distal joints are
       mechanically mimic-coupled to it, not independently driven, so
       checking the proximal is sufficient) has moved more than
       ``step.threshold`` radians (default 0.35 rad, ~20 degrees -- clearly
       curled, but well short of the ~1.0-1.4 rad hard stops, i.e. this does
       not require a full/tight closure) away from this hand's authored open
       pose, which is 0.0 rad for every one of Tianyi2's 12 hand joints (see
       ``benchmark/embodiments/tianyi2.py``'s ``init_state.joint_pos``).
    3. **Velocity coupling**: the object's linear velocity is within 0.15 m/s
       of ``hand_side``'s wrist body (``{hand_side}_base_link`` -- the same
       body ``benchmark/adapters/tianyi2.py`` already treats as this hand's
       canonical EE reference) -- catches a finger-curled-near-a-stationary-
       object false positive while the hand itself is moving; harmless when
       the hand is stationary too (both velocities are then near zero
       regardless of whether anything is actually held).

    Deliberately NOT claimed: this is not a force-closure guarantee (no
    contact force is read, so a precariously balanced, about-to-slip object
    can still read as "grasped" for a step), and body/joint names are
    Tianyi2/BrainCo2-hand-specific (LIVE-VERIFIED via geometry_probe.py,
    2026-09-04: ``left_thumb_tip_link``/``left_thumb_touch_link``,
    ``left_{index,middle,ring,pinky}_tip_link``/``_touch_link``,
    ``left_thumb_proximal_joint``, ``left_{index,middle,ring,pinky}_proximal_joint``,
    ``left_base_link``, and the mirrored ``right_*`` set -- all resolve on a
    running Tianyi2 articulation with no dedup-suffix collisions) -- this
    predicate raises rather than silently no-op-ing if ported to a robot
    without that naming convention.

    ``object_body_name=None`` (the common case: bottles, spoons, funnels,
    flasks, the pipette gun as a whole) reads the object's own root state
    (``root_pos_w``/``root_lin_vel_w``); pass an explicit body pattern only if
    the grasp-relevant point is a specific sub-body, not the object's root
    (mirrors ``point_in_container``'s ``body_name`` parameter).
    """
    if hand_side not in ("left", "right"):
        raise ValueError(f"step {step.name!r}: grasped hand_side must be 'left' or 'right', got {hand_side!r}")

    distance_threshold = float(step.tolerance) if step.tolerance else 0.08
    joint_closure_threshold = float(step.threshold) if step.threshold else 0.35

    thumb_tip_pattern = f"{hand_side}_thumb_(tip|touch)_[lL]ink"
    other_tip_pattern = f"{hand_side}_(index|middle|ring|pinky|little)_(tip|touch)_[lL]ink"
    # H3 has separate thumb flexion joints: a valid wrap can bend PIP while
    # MCP stays below the closure threshold (observed in 106 b106045).
    thumb_joint_pattern = f"{hand_side}_thumb_(proximal|MCP|PIP)_joint"
    other_joint_pattern = f"{hand_side}_(index|middle|ring|pinky|little)_(proximal|MCP)_joint"
    hand_base_pattern = f"{hand_side}_base_link"
    if object_grasp_bounds is not None:
        bounds = torch.as_tensor(object_grasp_bounds, dtype=torch.float32)
        if object_body_name is None or bounds.shape != (2, 3) or not torch.isfinite(bounds).all() or not (bounds[0] < bounds[1]).all():
            raise ValueError("grasp bounds require a named body and finite ordered (2,3) local bounds")

    def predicate(env: Any) -> torch.Tensor:
        import warp as wp

        robot = env.scene[robot_asset_name]
        obj = env.scene[object_asset_name]

        if object_body_name is not None:
            obj_body_ids, obj_body_names = obj.find_bodies(object_body_name)
            if not obj_body_ids:
                raise RuntimeError(f"grasped: body {object_body_name!r} not found on asset {object_asset_name!r}")
            if len(obj_body_ids) > 1:
                raise RuntimeError(
                    f"grasped: body pattern {object_body_name!r} on asset {object_asset_name!r} matched "
                    f"more than one body ({obj_body_names}); this check needs exactly one"
                )
            obj_pos = wp.to_torch(obj.data.body_pos_w)[:, obj_body_ids[0], :]  # (N, 3)
            obj_vel = wp.to_torch(obj.data.body_lin_vel_w)[:, obj_body_ids[0], :]  # (N, 3)
        else:
            obj_pos = wp.to_torch(obj.data.root_pos_w)  # (N, 3)
            obj_vel = wp.to_torch(obj.data.root_lin_vel_w)  # (N, 3)

        thumb_ids, _ = robot.find_bodies(thumb_tip_pattern)
        if not thumb_ids:
            raise RuntimeError(f"grasped: no bodies matched {thumb_tip_pattern!r} on {robot_asset_name!r}")
        other_ids, _ = robot.find_bodies(other_tip_pattern)
        if not other_ids:
            raise RuntimeError(f"grasped: no bodies matched {other_tip_pattern!r} on {robot_asset_name!r}")

        body_pos = wp.to_torch(robot.data.body_pos_w)  # (N, num_bodies, 3)
        def distances(ids):
            delta = body_pos[:, ids, :] - obj_pos.unsqueeze(1)
            if object_grasp_bounds is None:
                return torch.linalg.norm(delta, dim=-1).amin(dim=-1)
            # Transform fingertips to the tool body's live local frame (xyzw).
            q = wp.to_torch(obj.data.body_quat_w)[:, obj_body_ids[0], :]
            xyz = -q[:, None, :3].expand_as(delta)
            cross = 2 * torch.cross(xyz, delta, dim=-1)
            local = delta + q[:, None, 3:] * cross + torch.cross(xyz, cross, dim=-1)
            box = bounds.to(device=local.device, dtype=local.dtype)
            gap = torch.maximum(box[0] - local, local - box[1]).clamp_min(0)
            return torch.linalg.norm(gap, dim=-1).amin(dim=-1)
        thumb_dist = distances(thumb_ids)
        other_dist = distances(other_ids)
        proximity_ok = (thumb_dist < distance_threshold) & (other_dist < distance_threshold)
        if not getattr(step, 'require_fingertip_proximity', True):
            proximity_ok = torch.ones_like(proximity_ok)

        thumb_joint_ids, _ = robot.find_joints(thumb_joint_pattern)
        if not thumb_joint_ids:
            raise RuntimeError(f"grasped: joint {thumb_joint_pattern!r} not found on {robot_asset_name!r}")
        other_joint_ids, _ = robot.find_joints(other_joint_pattern)
        if not other_joint_ids:
            raise RuntimeError(f"grasped: no joints matched {other_joint_pattern!r} on {robot_asset_name!r}")

        joint_pos = wp.to_torch(robot.data.joint_pos)  # (N, num_joints)
        thumb_closed = (joint_pos[:, thumb_joint_ids] > joint_closure_threshold).any(dim=-1)
        other_closed = (joint_pos[:, other_joint_ids] > joint_closure_threshold).any(dim=-1)
        # Lifted-grasp can replace thumb flexion with co-displacement evidence.
        closure_ok = (thumb_closed & other_closed) if require_thumb_closure else other_closed

        hand_base_ids, _ = robot.find_bodies(hand_base_pattern)
        if not hand_base_ids:
            raise RuntimeError(f"grasped: body {hand_base_pattern!r} not found on {robot_asset_name!r}")
        hand_vel = wp.to_torch(robot.data.body_lin_vel_w)[:, hand_base_ids[0], :]  # (N, 3)
        velocity_ok = torch.linalg.norm(obj_vel - hand_vel, dim=-1) < 0.15

        return proximity_ok & closure_ok & velocity_ok

    return predicate


class _LiftedGrasp:
    """Lift from the episode baseline, with grasp and sustained hold evidence.

    ``observe`` runs even during the scoring settle interval. A static opposing
    thumb is allowed only with additional hand/object co-displacement evidence.
    This remains a kinematic proxy, not a contact-force guarantee.
    """

    def __init__(self, step, binding):
        self.asset_name = binding["object_asset_name"]
        self.robot_name = binding["robot_asset_name"]
        self.hand_side = binding["hand_side"]
        self.height = float(step.lift_height)
        self.require_thumb_or_colift = getattr(step, "require_thumb_or_colift", True)
        self.base_z = None
        self.base_object = None
        self.base_hand = None
        args = (step, self.robot_name, self.hand_side, self.asset_name,
                binding.get("object_body_name"), binding.get("object_grasp_bounds"))
        self.grasp = _grasped_predicate(*args)
        self.static_thumb_grasp = _grasped_predicate(*args, require_thumb_closure=False)

    def _positions(self, env):
        import warp as wp

        robot = env.scene[self.robot_name]
        ids, _ = robot.find_bodies(f"{self.hand_side}_base_link")
        if len(ids) != 1:
            raise RuntimeError("lifted_grasp requires exactly one hand base body")
        return (wp.to_torch(env.scene[self.asset_name].data.root_pos_w),
                wp.to_torch(robot.data.body_pos_w)[:, ids[0], :])

    def observe(self, env):
        """Capture episode height and a continuous grip pair; never score."""
        obj, hand = self._positions(env)
        if self.base_z is None:
            self.base_object = torch.full_like(obj, float("nan"))
            self.base_hand = torch.full_like(hand, float("nan"))
            self.base_z = obj[:, 2].clone()
        fresh = torch.isnan(self.base_z)
        self.base_z[fresh] = obj[fresh, 2]
        # Reach motion precedes grasp and must not count as failed coupling.
        # Pair only once the grip proxy holds; losing it invalidates the pair,
        # so re-grasping an already raised object cannot reuse an earlier lift.
        gripping = self.static_thumb_grasp(env)
        self.base_object[~gripping] = float("nan")
        self.base_hand[~gripping] = float("nan")
        new_pair = gripping & torch.isnan(self.base_object[:, 0])
        self.base_object[new_pair] = obj[new_pair]
        self.base_hand[new_pair] = hand[new_pair]

    def __call__(self, env):
        self.observe(env)
        obj, hand = self._positions(env)
        object_delta = obj - self.base_object
        hand_delta = hand - self.base_hand
        lifted = obj[:, 2] - self.base_z >= self.height
        if not self.require_thumb_or_colift:
            return lifted & self.static_thumb_grasp(env)
        # A resting thumb can oppose flexed fingers without proximal rotation.
        # Require a co-lift instead of lowering the joint threshold globally.
        # 3 cm allows modest wrist rotation about the grip.
        co_lift = (object_delta[:, 2] >= self.height) & (hand_delta[:, 2] >= self.height) & (
            torch.linalg.vector_norm(object_delta - hand_delta, dim=-1) <= 0.03
        )
        return lifted & (self.grasp(env) | (co_lift & self.static_thumb_grasp(env)))

    def reset(self, env_ids):
        if self.base_z is not None:
            self.base_z[env_ids] = float("nan")
            self.base_object[env_ids] = float("nan")
            self.base_hand[env_ids] = float("nan")


def _placement_geometry(env, step, binding):
    from benchmark.evaluation.terminations import _aabb_inside, _container_aabb, _object_aabb
    from isaaclab.managers import SceneEntityCfg

    c_min, c_max = _container_aabb(env, binding["container_prim_path"])
    o_min, o_max = _object_aabb(
        env, SceneEntityCfg(binding["object_asset_name"]), binding["object_prim_path"]
    )
    tolerance = torch.as_tensor(
        step.inside_tolerance or [0.01] * 6, dtype=o_min.dtype, device=o_min.device
    )
    return _aabb_inside(o_min, o_max, c_min, c_max, tolerance), o_min, o_max


def _placed_predicate(step, binding):
    """Inside target with both hands withdrawn; no velocity threshold.

    A continuous hold window rejects a transient pass through the target. Hand
    clearance is relative to the object's box, not its centre or the whole
    container. Under normal gravity this supplies evidence of settled placement;
    it is not a direct contact/support-force measurement.
    """
    def predicate(env):
        import warp as wp

        inside, o_min, o_max = _placement_geometry(env, step, binding)
        robot = env.scene[binding.get("robot_asset_name", "robot")]
        body_pos = wp.to_torch(robot.data.body_pos_w)
        released = torch.ones_like(inside)
        for side in ("left", "right"):
            ids, _ = robot.find_bodies(f"{side}_(.*_(tip|touch)_[Ll]ink|base_link)")
            if not ids:
                raise RuntimeError(f"placed: no {side} hand bodies found")
            points = body_pos[:, ids, :]
            delta = torch.maximum(o_min[:, None, :] - points, points - o_max[:, None, :]).clamp_min(0)
            released &= (torch.linalg.vector_norm(delta, dim=-1) > step.release_clearance).all(dim=-1)
        return inside & released

    return predicate


class UnsupportedCheckMethod(NotImplementedError):
    """Raised when a spec asks for a check method Arena has no honest implementation of."""


# TODO(handoff): owned by the team, not this migration -- see the plan's handoff
# list (H-1 weighed, H-2 grasp/grasped). Left raising on purpose: these are gaps
# in the *original* implementation, not omissions of the port, and failing loudly
# is what keeps a step from scoring on a signal nobody computed.
_UNSUPPORTED = {
    "grasp": (
        "the shipped spec writes 'grasp' but the original dispatcher only handles 'grasped', "
        "so this step could never pass there either -- fix the spec (use 'grasped', now "
        "implemented, see _grasped_predicate) rather than porting this typo [handoff H-2]"
    ),
    "weighed": (
        "the original is a stub that returns True unconditionally and never reads target_mass/"
        "tolerance -- porting it would make the highest-weight step pass for free [handoff H-1]"
    ),
}


def build_predicates(
    spec: Any, bindings: Dict[str, Dict[str, Any]]
) -> Dict[str, Callable[[Any], torch.Tensor]]:
    """Compile every step in ``spec`` into a predicate.

    Args:
        spec: parsed ``ProtocolSpec``.
        bindings: per-step scene wiring, keyed by step name. ``joint_state`` needs
            ``{"asset_name", "joint_name"}``; ``inside`` needs
            ``{"object_asset_name", "object_prim_path", "container_prim_path"}``;
            ``pipette_operation`` combines joint and point-in-container bindings,
            with action_type aspirate/dispense, threshold_high for release and rebound_distance;
            state is isolated to each active step/environment.
            ``point_in_container`` needs ``{"asset_name", "body_name", "container_prim_path"}``;
            ``robot_at_location`` needs ``{"target_xy"}`` and optionally
            ``{"body_name"}`` (default: the articulation root);
            ``particles_in_weighing_region`` needs ``{"particles_task_id"}``;
            ``particles_in_container`` needs ``{"particles_task_id", "container_prim_path"}``;
            ``grasped`` needs ``{"robot_asset_name", "hand_side", "object_asset_name"}``
            and optionally ``{"object_body_name"}`` (default: the object's root).
            ``grasped_lifted`` uses the same root-object binding and requires a
            positive hold_seconds; ``placed`` uses the inside binding plus an
            optional robot_asset_name (default "robot") and a positive hold_seconds.
            Prim paths are the ``{ENV_REGEX_NS}``-templated ones.

    Raises:
        UnsupportedCheckMethod: for methods with no honest implementation.
        KeyError: when a step's binding is missing.
    """
    predicates: Dict[str, Callable[[Any], torch.Tensor]] = {}
    for step in spec.steps:
        method = step.check_method
        if method in ("grasped_lifted", "placed"):
            import math

            fields = ["hold_seconds"]
            fields += ["lift_height"] if method == "grasped_lifted" else [
                "release_clearance"
            ]
            for field in fields:
                value = float(getattr(step, field))
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"step {step.name!r}: {field} must be finite and positive")
        if method in _UNSUPPORTED:
            raise UnsupportedCheckMethod(
                f"step {step.name!r} uses check_method {method!r}: {_UNSUPPORTED[method]}"
            )
        if step.name not in bindings:
            raise KeyError(f"step {step.name!r} ({method}) has no scene binding")
        b = bindings[step.name]

        if method == "joint_state":
            predicates[step.name] = _joint_state_predicate(
                step, b["asset_name"], b["joint_name"], b.get("joint_offsets")
            )
        elif method == "pipette_operation":
            predicates[step.name] = _PipetteOperation(step, b)
        elif method == "inside":
            predicates[step.name] = _inside_predicate(
                step, b["object_asset_name"], b["object_prim_path"], b["container_prim_path"]
            )
        elif method == "point_in_container":
            predicates[step.name] = _point_in_container_predicate(
                step, b["asset_name"], b["body_name"], b["container_prim_path"], b.get("point_offset")
            )
        elif method == "robot_at_location":
            predicates[step.name] = _robot_at_location_predicate(
                step, tuple(b["target_xy"]), b.get("body_name")
            )
        elif method == "particles_in_weighing_region":
            predicates[step.name] = _particles_in_weighing_region_predicate(
                step, b["particles_task_id"]
            )
        elif method == "particles_in_container":
            predicates[step.name] = _particles_in_container_predicate(
                step, b["particles_task_id"], b["container_prim_path"]
            )
        elif method == "grasped":
            predicates[step.name] = _grasped_predicate(
                step, b["robot_asset_name"], b["hand_side"], b["object_asset_name"],
                b.get("object_body_name"), b.get("object_grasp_bounds")
            )
        elif method == "grasped_lifted":
            predicates[step.name] = _LiftedGrasp(step, b)
        elif method == "placed":
            predicates[step.name] = _placed_predicate(step, b)
        else:
            raise UnsupportedCheckMethod(
                f"step {step.name!r}: check_method {method!r} is not implemented for Arena yet"
            )
    return predicates
