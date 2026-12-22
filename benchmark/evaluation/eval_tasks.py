# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Per-task evaluation specs -- the config table that makes ``eval_tianyi2.py``
task-agnostic.

The collection env (``data_collection_env.py``) stays pure: it only knows how to
build the scene. Everything eval-specific -- how success is detected, which prims
the perturbation conditions act on -- lives here, keyed by task name. Adding a
task is one ``EvalTaskSpec`` entry plus its protocol DSL, with no driver changes.

Success is expressed as an SOP protocol: the task succeeds when the protocol's
final step passes, and every step is scored, so SP and the per-stage breakdown
SP^(k) (paper Sec. 4) derive from the same source as the success signal rather
than from a parallel mechanism that could disagree with it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class RandomizationSpec:
    """Prims the perturbation conditions act on (paper Sec. 4.3).

    Condition C randomizes lighting, D swaps surface materials. Leaving
    ``light_prims`` empty makes the randomizer discover every light on the stage,
    which is what keeps C working when the scenes are replaced -- confirmed by
    moving from the baked task02 scene to the layout-assembled tare scene with no
    config change. Materials cannot be discovered that way -- nothing marks a mesh
    as "the table" -- so D's prims stay explicit and must be refreshed alongside
    new scenes.
    """

    light_prims: tuple[str, ...] = ()
    table_prims: tuple[str, ...] = ()
    wall_prims: tuple[str, ...] = ()

    def to_config(self, env_index: int = 0) -> dict:
        """Shape expected by ``EnvRandomizer`` (the TOML ``[randomization]`` block).

        Prim paths are stored templated but the randomizer looks prims up
        literally, so resolve ``{ENV_REGEX_NS}`` here. A missed substitution
        silently finds no prim and perturbs nothing.
        """
        resolve = lambda p: p.replace("{ENV_REGEX_NS}", f"/World/envs/env_{env_index}")  # noqa: E731
        return {
            "lighting": {"light_prims": [resolve(p) for p in self.light_prims]},
            "texture": {
                "table_prims": [resolve(p) for p in self.table_prims],
                "wall_prims": [resolve(p) for p in self.wall_prims],
            },
        }


@dataclass(frozen=True)
class SopSuccessSpec:
    """Success defined by an SOP protocol.

    ``protocol_name`` names a DSL file under ``configs/protocol/``; the task
    succeeds when its final step passes (or ``success_step`` if given).

    ``bindings`` maps each step name to the scene wiring its check method needs --
    which asset, which joint, which container. The protocol says *what* the
    procedure is; bindings say *where in this scene* to look, so the same protocol
    can be re-pointed at a new scene without editing the DSL.
    """

    protocol_name: str
    bindings: dict = field(default_factory=dict)
    success_step: str | None = None


@dataclass(frozen=True)
class EvalTaskSpec:
    """One task's eval recipe: how it succeeds, and what the conditions perturb."""

    scene_spec_name: str
    language_instruction: str
    episode_length_s: float = 25.0
    sop_success: SopSuccessSpec | None = None
    randomization: RandomizationSpec = field(default_factory=RandomizationSpec)
    # Collection-task id (or TOML path) whose ``[particles]`` table this task's
    # scene needs, e.g. "102". ``None`` for tasks with no particles.
    #
    # Collection reaches this table through ``launcher.py`` ->
    # ``particle_config_to_json(profile.task.particles)`` -> the collection
    # script's own ``--particles_config_json`` flag. ``eval_tianyi2.py`` never
    # goes through ``launcher.py`` and never parsed the task's collection TOML at
    # all, so a particle task run through it built every prop *except* the
    # particles -- the scene loaded without error and the step that needed them
    # could just never pass. This field is what closes that gap: eval loads the
    # exact same TOML via ``config_loader.load_task_config`` (the same function
    # collection's own config resolution goes through) and re-serializes with the
    # same ``particle_config_to_json``, so both entry points feed the simulator
    # byte-identical config derived from one file instead of two independently
    # maintained copies of the same numbers.
    particles_task_id: str | None = None
    # Collection runtime-behavior registry name. Task 109 uses this to update the
    # stirrer speed display the same way data collection does.
    runtime_behavior_task: str | None = None
    # Joint positions every episode must start from, as {asset: {joint: position}}.
    # Only needed where the asset's authored default would let a protocol step pass
    # before the policy acts -- see ``evaluation.reset_events``.
    reset_joint_positions: dict = field(default_factory=dict)
    # Seconds of settling after a reset during which no protocol step may score.
    # A reset teleports the robot home, and that contact moves scene geometry until
    # the solver settles; anything scored in that window is scored for free.
    settle_seconds: float = 1.0


_ITEMS = "{ENV_REGEX_NS}/generated_scene/grabable_items"
# The balance's weighing disk -- the surface the pan actually lands on.
_DISK = f"{_ITEMS}/Electronic_balance_weighing_2/E_body_1/E_part7_8"
# The fume hood's own tabletop sub-prim (task 105's place_in_fume_hood target) --
# LIVE-VERIFIED (geometry_probe.py, 2026-09-04, cross-checked against both
# b105000 and b108000, which share the identical fume_hood_001_T1 asset at this
# same "table_2" container slot): world AABB min=(-0.7946,-3.9036,0.7802)
# max=(0.7550,-2.9136,0.8223), byte-identical between both scenes.
_FUME_HOOD_TABLETOP = "{ENV_REGEX_NS}/generated_scene/table_2/E_body_1/E_tabletop_9"
# Standard command-frame body for a Tianyi2-embodied episode (tianyi2.py's own
# get_command_body_name()) -- what 105's navigate_to_fume_hood's robot_at_location
# check reads position from, instead of the articulation root.
_TIANYI2_COMMAND_BODY = "body_yaw_link"

EVAL_TASKS: dict[str, EvalTaskSpec] = {
    "101-electronic_balance_tare_task": EvalTaskSpec(
        runtime_behavior_task="open-door-of-balance-with-right-arm",
        # Layout mode: the scene is assembled per asset from the collection task
        # JSON, so the balance loads as an articulation and the pan as a rigid body
        # already -- no runtime promotion needed.
        scene_spec_name="101-electronic_balance_tare_task",
        language_instruction=(
            "Open the balance door, place the weighing pan inside, close the door, "
            "press tare, then reopen the door."
        ),
        episode_length_s=60.0,  # user-frozen full 101 limit, 2026-10-21
        sop_success=SopSuccessSpec(
            protocol_name="electronic_balance_tare",
            bindings={
                # Door joint: 0.15 m travel. The balance also has a *button* named
                # "_right_0" (0.00142 m); N1 measured travel to tell them apart,
                # since the names differ only by Isaac Lab's de-duplication suffix.
                "open_balance_door": {
                    "asset_name": "Electronic_balance_weighing_2",
                    "joint_name": "PrismaticJoint_Electronic_balance_right",
                },
                # Both the containment check and e_i resolve against the weighing
                # disk (E_part7_8, a 77.7 x 77.7 x 10.6 mm plate -- LIVE-VERIFIED,
                # geometry_probe.py against b101000, 2026-09-04, after the balance
                # instance itself was renamed "Electronic_balance_2" ->
                # "Electronic_balance_weighing_2" by the same-day upstream asset-
                # library update; re-probing this sub-path after that rename
                # confirmed it still resolves and the door/button joint layout
                # below is byte-identical to before, so this is the same
                # electronic_balance_Weighing asset under a new instance name, not
                # a different part -- only the string binding needed updating,
                # not the geometry this task's tolerances are sized from).
                # Historically an 83 x 83 mm reading was recorded here from the
                # asset that occupied this instance slot before that same-day
                # update -- gate N8c exists to catch prims like it: the disk sits
                # away from the balance's own bounding-box centre, so containment
                # against the whole balance accepted placements that precision
                # rejected, and rejected the placement precision liked best.
                "place_weigh_boat": {
                    "object_asset_name": "Weighingpan_1",
                    "object_prim_path": f"{_ITEMS}/Weighingpan_1",
                    "container_prim_path": f"{_DISK}",
                    "precision_ref_prim_path": f"{_DISK}",
                },
                "close_balance_door": {
                    "asset_name": "Electronic_balance_weighing_2",
                    # LIVE-VERIFIED (geometry_probe.py, GPU run against b101000,
                    # 2026-09-04): this balance is NOT a single-door asset --
                    # find_joints(".*Electronic_balance.*") enumerates
                    # left/up/right doors (each [0, 0.15] m) plus five ~0.00071 m
                    # buttons, the same three-panel layout since confirmed on
                    # 102's electronic_balance_Weighing and 104's
                    # electronic_balance_001_T1. The task only ever authors the
                    # robot to manipulate the right panel (open_balance_door/
                    # open_balance_door_2 correctly stay right-only -- forcing
                    # all three open would make them unsatisfiable, since
                    # left/up are never touched), but closing should require
                    # every panel actually shut, not just the one panel the
                    # task happens to move: left/up sit at ~0 all episode under
                    # intended behaviour, so this is a no-op there and only
                    # bites if a panel other than "right" ends up disturbed
                    # (e.g. incidental contact), matching the same "the door
                    # is closed must mean every physical panel is closed"
                    # rationale check_methods._joint_state_predicate's
                    # multi-joint mode already documents.
                    "joint_name": "PrismaticJoint_Electronic_balance_(left|up|right)",
                },
                # Tare button -- the joint tare_display.py latches on.
                "press_tare": {
                    "asset_name": "Electronic_balance_weighing_2",
                    "joint_name": "PrismaticJoint_Electronic_balance_middle",
                },
                "open_balance_door_2": {
                    "asset_name": "Electronic_balance_weighing_2",
                    "joint_name": "PrismaticJoint_Electronic_balance_right",
                },
            },
        ),
        # The robot's home pose contacts the balance door on reset and shoves it to
        # its 0.15 m stop -- past the 0.11 m threshold -- for ~16 control steps
        # (measured by gate N8b) before damping brings it back. Pinning the joints
        # sets the intended starting state; `settle_seconds` covers the transient
        # that the contact produces afterwards. Both are needed: the pin alone is
        # overwritten by the contact, and settling alone would start from a door
        # that the asset authors open.
        reset_joint_positions={
            "Electronic_balance_weighing_2": {
                "PrismaticJoint_Electronic_balance_right": 0.0,
                "PrismaticJoint_Electronic_balance_middle": 0.0,
            }
        },
        # 1.0 s = 30 control steps at 30 Hz, ~2x the measured 16-step transient.
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            # light_prims empty -> discovered at runtime, survives scene swaps.
            # Bench surfaces: the lab bench the task happens on, plus the fume hood
            # behind it -- both are work surfaces in view, which is what the paper's
            # "bench surface material" covers.
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            # The real walls, from the room USD. Binding these to a table (as an
            # earlier revision did, for want of a wall prim) retextured a second
            # bench and left the background untouched, so condition D perturbed
            # half of what the paper claims. Floor and ceiling stay out: the paper
            # says background wall.
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "101-A-open_balance_door": EvalTaskSpec(
        runtime_behavior_task="open-door-of-balance-with-right-arm",
        scene_spec_name="101-electronic_balance_tare_task",
        language_instruction="Open the balance door.",
        episode_length_s=25.0,
        sop_success=SopSuccessSpec(
            protocol_name="balance_open_door",
            bindings={
                "open_balance_door": {
                    "asset_name": "Electronic_balance_weighing_2",
                    "joint_name": "PrismaticJoint_Electronic_balance_right",
                },
            },
        ),
        reset_joint_positions={
            "Electronic_balance_weighing_2": {
                "PrismaticJoint_Electronic_balance_right": 0.0,
                "PrismaticJoint_Electronic_balance_middle": 0.0,
            }
        },
        settle_seconds=1.0,
    ),
    "101-B-place_weigh_boat": EvalTaskSpec(
        runtime_behavior_task="open-door-of-balance-with-right-arm",
        scene_spec_name="101-electronic_balance_tare_task",
        language_instruction="Place the weighing boat on the balance disk.",
        episode_length_s=10.0,
        sop_success=SopSuccessSpec(
            protocol_name="balance_place_boat",
            bindings={
                "place_weigh_boat": {
                    "object_asset_name": "Weighingpan_1",
                    "object_prim_path": f"{_ITEMS}/Weighingpan_1",
                    "container_prim_path": f"{_DISK}",
                    "precision_ref_prim_path": f"{_DISK}",
                },
            },
        ),
        reset_joint_positions={
            "Electronic_balance_weighing_2": {
                "PrismaticJoint_Electronic_balance_right": 0.15,
                "PrismaticJoint_Electronic_balance_middle": 0.0,
            }
        },
        settle_seconds=1.0,
    ),
    "101-C-close_balance_door": EvalTaskSpec(
        scene_spec_name="101-electronic_balance_tare_task",
        language_instruction="Close the balance door.",
        episode_length_s=25.0,
        sop_success=SopSuccessSpec(
            protocol_name="balance_close_door",
            bindings={
                "close_balance_door": {
                    "asset_name": "Electronic_balance_weighing_2",
                    "joint_name": "PrismaticJoint_Electronic_balance_(left|up|right)",
                },
            },
        ),
        reset_joint_positions={
            "Electronic_balance_weighing_2": {
                "PrismaticJoint_Electronic_balance_right": 0.15,
                "PrismaticJoint_Electronic_balance_middle": 0.0,
            }
        },
        settle_seconds=1.0,
    ),
    "101-D-press_tare": EvalTaskSpec(
        scene_spec_name="101-electronic_balance_tare_task",
        language_instruction="Press the balance tare button.",
        episode_length_s=25.0,
        sop_success=SopSuccessSpec(
            protocol_name="balance_press_tare",
            bindings={
                "press_tare": {
                    "asset_name": "Electronic_balance_weighing_2",
                    "joint_name": "PrismaticJoint_Electronic_balance_middle",
                },
            },
        ),
        reset_joint_positions={
            "Electronic_balance_weighing_2": {
                "PrismaticJoint_Electronic_balance_right": 0.0,
                "PrismaticJoint_Electronic_balance_middle": 0.0,
            }
        },
        settle_seconds=1.0,
    ),
    "101-E-reopen_balance_door": EvalTaskSpec(
        scene_spec_name="101-electronic_balance_tare_task",
        language_instruction="Reopen the balance door.",
        episode_length_s=25.0,
        sop_success=SopSuccessSpec(
            protocol_name="balance_reopen_door",
            bindings={
                "open_balance_door_2": {
                    "asset_name": "Electronic_balance_weighing_2",
                    "joint_name": "PrismaticJoint_Electronic_balance_right",
                },
            },
        ),
        reset_joint_positions={
            "Electronic_balance_weighing_2": {
                "PrismaticJoint_Electronic_balance_right": 0.0,
                "PrismaticJoint_Electronic_balance_middle": 0.0,
            }
        },
        settle_seconds=1.0,
    ),
    "102-scooping_and_weighing_task": EvalTaskSpec(
        # Layout mode, same as 101/109: assembled from the collection task JSON
        # (102-scooping_and_weighing_task.json), current post-refresh instance
        # names LIVE-VERIFIED via geometry_probe.py against b102000, 2026-09-04
        # (see cfg_scooping_and_weighing_task.toml's own header for the full
        # per-instance derivation this table only summarizes bindings from).
        scene_spec_name="102-scooping_and_weighing_task",
        language_instruction=(
            "Grasp the reagent bottle, pick up the spoon, scoop solid particles into the "
            "weighing boat, put both back, and close the balance door."
        ),
        episode_length_s=150.0,  # six sequential steps (two grasps + scoop + two
        # place-backs + close-door) -- more steps than 101's five, scaled up
        # from 101's 24 s/step baseline.
        particles_task_id="102",
        sop_success=SopSuccessSpec(
            protocol_name="scooping_and_weighing_task",
            bindings={
                # hand_side per the task's own action-chain description --
                # "抓取（左，抓取固体试剂瓶Bottle1）" / "工具拾取（右，拾取药匙）".
                "grasp_bottle": {
                    "robot_asset_name": "robot",
                    "hand_side": "left",
                    "object_asset_name": "Particle_bottle_body_4",
                },
                "pickup_spoon": {
                    "robot_asset_name": "robot",
                    "hand_side": "right",
                    "object_asset_name": "Spoon_blue_standing_8",
                },
                "scoop_particles_into_boat": {"particles_task_id": "102"},
                # Self-referential container (see cfg_scooping_and_weighing_task.toml's
                # place_bottle_back/place_spoon_back comments): the object's own
                # instance is both the thing being checked and the "container" its
                # AABB is measured against, since the USD stage's authored resting
                # pose (frozen under Fabric) IS the scene-authored "shelf slot" here
                # -- there is no separate marked landing-zone prim to bind instead.
                "place_bottle_back": {
                    "object_asset_name": "Particle_bottle_body_4",
                    "object_prim_path": f"{_ITEMS}/Particle_bottle_body_4",
                    "container_prim_path": f"{_ITEMS}/Particle_bottle_body_4",
                },
                "place_spoon_back": {
                    "object_asset_name": "Spoon_blue_standing_8",
                    "object_prim_path": f"{_ITEMS}/Spoon_blue_standing_8",
                    "container_prim_path": f"{_ITEMS}/Spoon_blue_standing_8",
                },
                "close_balance_door": {
                    "asset_name": "Electronic_balance_open_weighing_1",
                    "joint_name": "PrismaticJoint_Electronic_balance_(left|up|right)",
                },
            },
        ),
        # No reset_joint_positions pin: LIVE-VERIFIED (geometry_probe.py,
        # 2026-09-04) that unlike 101's tienkung3 (whose home pose bumps its
        # balance door to its 0.15 m stop on reset), Tianyi2's own home arm pose
        # does not contact this balance's doors -- measured position after 60
        # zero-action settle steps stayed at ~1e-4 m from the authored 0 rest,
        # nowhere near the 0.02 m close_balance_door threshold.
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "103-install_funnel": EvalTaskSpec(
        scene_spec_name="103-install_funnel",
        language_instruction="Grasp the triangular funnel, then place it into the round-bottom flask's neck.",
        episode_length_s=10.0,  # collection episodes are 1.6–8.2 s; 10 s is the miss timeout.
        sop_success=SopSuccessSpec(
            protocol_name="install_funnel",
            bindings={
                # Success is only whether the funnel is in the flask neck.
                # container is the flask's own body sub-prim, not the whole
                # holder+flask combo asset -- see
                # cfg_install_funnel.toml's header comment for why E_body_1
                # (a wide, short base ring) was ruled out in favour of this.
                "place_funnel_in_flask": {
                    "object_asset_name": "Triangular_funnel_7",
                    "object_prim_path": f"{_ITEMS}/Triangular_funnel_7",
                    "container_prim_path": (
                        f"{_ITEMS}/Flask_holder_and_Round_flask100ml_and_magnetic_bar_2/"
                        "round_bottom_flask100ml_and_magnetic_bar"
                    ),
                },
            },
        ),
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "104-put_particles_into_flask": EvalTaskSpec(
        scene_spec_name="104-put_particles_into_flask",
        language_instruction=(
            "Open the balance door, grasp the weighing boat, pour its contents through the "
            "funnel into the flask, place the boat back, and close the door."
        ),
        episode_length_s=120.0,  # five sequential steps, same shape as 101.
        particles_task_id="104",
        sop_success=SopSuccessSpec(
            protocol_name="put_particles_into_flask",
            bindings={
                # Right-door-only (task-owner directive 2026-09-06:
                # "open/close_balance_door都是右门" -- like 101/102, this
                # task's robot only ever touches the right panel).
                "open_balance_door": {
                    "asset_name": "Electronic_balance_weighing_1",
                    "joint_name": "PrismaticJoint_Electronic_balance_right",
                },
                # "抓取（右，抓取称量舟）" -- right hand.
                "grasp_weighing_boat": {
                    "robot_asset_name": "robot",
                    "hand_side": "right",
                    "object_asset_name": "Weighingpan_6",
                },
                # Checks the particles landed IN THE FLASK BODY itself
                # (task-owner directive 2026-09-06: "pour_into_flask应该检测
                # 圆底烧瓶中是否有30个粒子"), not merely "left the weighing
                # pan" -- see cfg_put_particles_into_flask.toml's header
                # comment for how E_body_32 was identified as the flask body.
                "pour_into_flask": {
                    "particles_task_id": "104",
                    "container_prim_path": f"{_ITEMS}/Flask_holder_and_flask100ml_and_magnetic_funnel_2/E_body_32",
                },
                # Container is the bench's own tabletop slab, not the balance's
                # disk (task-owner directive 2026-09-06: "place_boat_back称量
                # 舟放到桌面上就行" -- the boat just needs to end up back on
                # the countertop, not precisely back onto the balance).
                "place_boat_back": {
                    "object_asset_name": "Weighingpan_6",
                    "object_prim_path": f"{_ITEMS}/Weighingpan_6",
                    "container_prim_path": "{ENV_REGEX_NS}/generated_scene/table_1/E_workbench_1/E_tabletop_44",
                },
                "close_balance_door": {
                    "asset_name": "Electronic_balance_weighing_1",
                    "joint_name": "PrismaticJoint_Electronic_balance_right",
                },
            },
        ),
        # No reset_joint_positions pin -- same empirical check as 102 above
        # (LIVE-VERIFIED, geometry_probe.py, 2026-09-04): this balance's doors
        # stayed at ~1e-6 m after 60 zero-action settle steps from this task's
        # own tianyi2 spawn pose, nowhere near contact.
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "105-robot_movement_task": EvalTaskSpec(
        scene_spec_name="105-robot_movement_task",
        language_instruction="Grasp the container from the workbench, carry it to the fume hood, and place it inside.",
        episode_length_s=90.0,  # three steps, one of which is mobile navigation
        # (a process step, not instantaneous like a joint press) -- more time
        # than 109's pure-manipulation 60 s, less than 102/104's five/six-step
        # manipulation chains.
        sop_success=SopSuccessSpec(
            protocol_name="robot_movement_task",
            bindings={
                # Task-owner confirmed target (2026-09-04): the round-bottom
                # flask (+funnel+stir bar, one welded rigid unit) resting on
                # the red tray -- see cfg_robot_movement_task.toml's header.
                # "抓取（右，从操作台抓取容器）" -- right hand.
                "grasp_container": {
                    "robot_asset_name": "robot",
                    "hand_side": "right",
                    "object_asset_name": "Flask100ml_magnetic_powder_and_funnel_7",
                },
                # Real waypoint, not a guess: collection_tasks/105-robot_movement_task.toml's
                # own [robots.tienkung3.navigation.keyboard_targets] b.
                "navigate_to_fume_hood": {
                    "target_xy": (-0.02, -2.5),
                    "body_name": _TIANYI2_COMMAND_BODY,
                },
                "place_in_fume_hood": {
                    "object_asset_name": "Flask100ml_magnetic_powder_and_funnel_7",
                    "object_prim_path": f"{_ITEMS}/Flask100ml_magnetic_powder_and_funnel_7",
                    "container_prim_path": _FUME_HOOD_TABLETOP,
                },
            },
        ),
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "106-pipette_liquid_transfer_task": EvalTaskSpec(
        runtime_behavior_task="pipette_liquid_transfer_task",
        scene_spec_name="106-pipette_liquid_transfer_task",
        language_instruction=(
            "Grasp the pipette gun, aspirate a metered dose from the reagent bottle, dispense "
            "it into the flask through the funnel, then place the pipette back on its stand."
        ),
        episode_length_s=150.0,  # six sequential steps -- same shape as 102.
        sop_success=SopSuccessSpec(
            protocol_name="pipette_liquid_transfer_task",
            bindings={
                # "抓取（右，抓取移液枪）" -- right hand.
                "grasp_pipette": {
                    "robot_asset_name": "robot",
                    "hand_side": "right",
                    "object_asset_name": "Pipette_gun_blue_13",
                    "object_body_name": "E_body_3",
                    # Body-local bounds of blue_pipette's handle geometry,
                    # excluding the 150 mm tip; verified against the USD.
                    "object_grasp_bounds": (
                        (-0.03683649, -0.01650027, -0.00000007),
                        (0.02399523, 0.01650005, 0.18296510),
                    ),
                },
                # point_in_container (not `inside`): tracks only the spout/tip
                # point transformed from the current blue gun body, not its whole AABB -- see
                # check_methods._point_in_container_predicate's own docstring.
                "pipette_at_bottle": {
                    "asset_name": "Pipette_gun_blue_13",
                    "body_name": "E_body_3",
                    # USD tip bottom (z=.0110802) relative to body origin (z=.1514712).
                    "point_offset": (0.0, 0.0, -0.14039099216461182),
                    "container_prim_path": f"{_ITEMS}/Bottle_brown_body_7",
                },
                "press_button_aspirate": {
                    "asset_name": "Pipette_gun_blue_13",
                    "body_name": "E_body_3",
                    "point_offset": (0.0, 0.0, -0.14039099216461182),
                    "container_prim_path": f"{_ITEMS}/Bottle_brown_body_7",
                    "joint_name": "PrismaticJoint_manual_single_channel_adjustable_pipette_down02",
                },
                "pipette_at_funnel": {
                    "asset_name": "Pipette_gun_blue_13",
                    "body_name": "E_body_3",
                    # USD tip bottom (z=.0110802) relative to body origin (z=.1514712).
                    "point_offset": (0.0, 0.0, -0.14039099216461182),
                    "container_prim_path": (
                        f"{_ITEMS}/Flask_holder_flask100ml_and_magnetic_powder_funnel_10/"
                        "model_triangular_funnel_0"
                    ),
                },
                "press_button_dispense": {
                    "asset_name": "Pipette_gun_blue_13",
                    "body_name": "E_body_3",
                    "point_offset": (0.0, 0.0, -0.14039099216461182),
                    "container_prim_path": f"{_ITEMS}/Flask_holder_flask100ml_and_magnetic_powder_funnel_10/model_triangular_funnel_0",
                    "joint_name": "PrismaticJoint_manual_single_channel_adjustable_pipette_down02",
                },
                "place_pipette_back": {
                    "object_asset_name": "Pipette_gun_blue_13",
                    "object_prim_path": f"{_ITEMS}/Pipette_gun_blue_13",
                    "container_prim_path": f"{_ITEMS}/Pipette_base_9",
                },
            },
        ),
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "107-funnel-removal-and-placement": EvalTaskSpec(
        scene_spec_name="107-funnel-removal-and-placement",
        language_instruction=(
            "Fix the round-bottom flask with one hand, remove the funnel from its neck with "
            "the other, then place it onto the funnel rack."
        ),
        episode_length_s=90.0,  # three steps (a hold + two grasp/place points).
        sop_success=SopSuccessSpec(
            protocol_name="funnel_removal_and_placement",
            bindings={
                # "固定圆底烧瓶（左，左手按住圆底烧瓶）" -- left hand. See
                # cfg_funnel_removal_and_placement.toml's header for the
                # "single-tick, not persistence" caveat this step's `grasped`
                # reuse carries for a "hold steady" action.
                "fix_flask": {
                    "robot_asset_name": "robot",
                    "hand_side": "left",
                    "object_asset_name": "Flask_holder_and_Round_flask100ml_magnetic_powder_liquid_8",
                },
                # "漏斗抓取&漏斗安放（右，...)" -- right hand.
                "remove_funnel": {
                    "robot_asset_name": "robot",
                    "hand_side": "right",
                    "object_asset_name": "Triangular_funnel_13",
                },
                "place_funnel_on_rack": {
                    "object_asset_name": "Triangular_funnel_13",
                    "object_prim_path": f"{_ITEMS}/Triangular_funnel_13",
                    "container_prim_path": f"{_ITEMS}/Iron_stand_9/E_rod_5",
                },
            },
        ),
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "108-pass_flask_with_both_hands": EvalTaskSpec(
        scene_spec_name="108-pass_flask_with_both_hands",
        language_instruction=(
            "Grasp the round-bottom flask with the left hand, hand it off to the right hand "
            "in mid-air, then place it down."
        ),
        episode_length_s=60.0,  # Task 108 total simulation-time budget.
        sop_success=SopSuccessSpec(
            protocol_name="pass_flask_with_both_hands",
            bindings={
                # "抓取（左，左手抓取圆底烧瓶）" -- left hand.
                "grasp_flask_left": {
                    "robot_asset_name": "robot",
                    "hand_side": "left",
                    "object_asset_name": "Round_flask100ml_magnetic_powder_liquid_12",
                },
                # Task-owner confirmed target (2026-09-04): the heating/stirring
                # device, not the flask's own starting stand -- see
                # cfg_pass_flask_with_both_hands.toml's header for the full
                # offset derivation.
                "place_flask": {
                    "object_asset_name": "Round_flask100ml_magnetic_powder_liquid_12",
                    "object_prim_path": f"{_ITEMS}/Round_flask100ml_magnetic_powder_liquid_12",
                    "container_prim_path": f"{_ITEMS}/Heating_device_10/E_HeatingModule_282",
                },
            },
        ),
        settle_seconds=1.0,
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
    "108-A-grasp_flask_left": EvalTaskSpec(
        scene_spec_name="108-pass_flask_with_both_hands",
        language_instruction="Grasp the round-bottom flask with the left hand.",
        episode_length_s=25.0,
        sop_success=SopSuccessSpec(
            protocol_name="grasp_flask_left",
            bindings={
                "grasp_flask_left": {
                    "robot_asset_name": "robot",
                    "hand_side": "left",
                    "object_asset_name": "Round_flask100ml_magnetic_powder_liquid_12",
                },
            },
        ),
        settle_seconds=1.0,
    ),
    "108-B-place_flask": EvalTaskSpec(
        scene_spec_name="108-pass_flask_with_both_hands",
        language_instruction="Hand off the flask and place it on the heating stirrer.",
        episode_length_s=25.0,
        sop_success=SopSuccessSpec(
            protocol_name="place_flask_on_heater",
            bindings={
                "place_flask": {
                    "object_asset_name": "Round_flask100ml_magnetic_powder_liquid_12",
                    "object_prim_path": f"{_ITEMS}/Round_flask100ml_magnetic_powder_liquid_12",
                    "container_prim_path": f"{_ITEMS}/Heating_device_10/E_HeatingModule_282",
                },
            },
        ),
        settle_seconds=1.0,
    ),
    "109-stirrer-activation": EvalTaskSpec(
        # Layout mode, same as 101: the scene JSON
        # (109-start_the_mixer/109_0/109_0.json) assembles the merged
        # "flask + heating device" asset as the articulation instance key
        # "Heating_device_screen_and_flask_10" (name field
        # "flask_heatingdevice_screen") -- confirmed by reading that scene JSON
        # directly, the same way "Electronic_balance_weighing_2" was confirmed
        # for 101. Instance renamed 2026-09-04 (upstream asset-library update:
        # was "Heating_device_10" before that day) -- same underlying asset
        # (flask_heatingdevice_screen), re-confirmed live post-rename (see
        # below), only the string binding needed updating.
        scene_spec_name="109-stirrer-activation",
        language_instruction=(
            "Turn the heating stirrer's knob to 300 rpm, then press the start button."
        ),
        episode_length_s=10.0,  # User-selected cap; 120 demos span at most 5.8 s of sim time.
        sop_success=SopSuccessSpec(
            protocol_name="stirrer_activation",
            success_step="press_start_button",
            bindings={
                # LIVE-VERIFIED (geometry_probe.py, GPU run against b109000,
                # 2026-09-04, re-run after the instance rename above): exactly
                # two joints match ".*mot.*" on this asset, both clean short
                # names with no "_0"/"_1" dedup suffix -- "RevoluteJoint_mot"
                # (knob, range [-6.807, 0]) and "PrismaticJoint_mot" (button,
                # range [-0.004, 0]) -- byte-identical to the pre-rename probe,
                # confirming this is the same asset, just a new instance name.
                "set_knob_to_300rpm": {
                    "asset_name": "Heating_device_screen_and_flask_10",
                    "joint_name": "RevoluteJoint_mot",
                },
                "press_start_button": {
                    "asset_name": "Heating_device_screen_and_flask_10",
                    "joint_name": "PrismaticJoint_mot",
                },
            },
        ),
        # Neither joint has an authored default that would pre-pass a step (both
        # start at rest / OFF), so no reset_joint_positions pin is needed here --
        # unlike 101's door, which the robot's home pose bumps open on reset.
        settle_seconds=1.0,
        runtime_behavior_task="stirrer-activation",
        randomization=RandomizationSpec(
            table_prims=(
                "{ENV_REGEX_NS}/generated_scene/table_1",
                "{ENV_REGEX_NS}/generated_scene/table_2",
            ),
            wall_prims=(
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall001_3",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_2",
                "{ENV_REGEX_NS}/generated_scene/chemistry_lab_room/E_body_1/E_wall_11",
            ),
        ),
    ),
}


# The 2026-10-12 collection catalogs number instances independently. Register
# catalog-specific bindings; do not mutate legacy specs used by saved rollouts.
_T1_COLLECTION_VARIANTS = {
    "101_A-open_door_of_balance_with_right_arm": (
        "101-A-open_balance_door", "Electronic_balance_weighing_2", "Weighingpan_1"
    ),
    "101_B-put_weighingpan_into_balance_with_right_arm": (
        "101-B-place_weigh_boat", "Electronic_balance_open_weighing_2", "Weighingpan_1"
    ),
    "101_C-close_door_of_balance_with_right_arm": (
        "101-C-close_balance_door", "Electronic_balance_open_weighing_1", "Weighingpan_6"
    ),
    "101_D-press_button_on_balance_with_right_arm": (
        "101-D-press_tare", "Electronic_balance_weighing_1", "Weighingpan_6"
    ),
}


def _t1_collection_variant(legacy_name: str, balance: str, boat: str) -> EvalTaskSpec:
    original = EVAL_TASKS[legacy_name]
    assert original.sop_success is not None

    def rebind(value):
        if isinstance(value, str):
            return value.replace("Electronic_balance_weighing_2", balance).replace("Weighingpan_1", boat)
        return value

    bindings = {
        step: {key: rebind(value) for key, value in binding.items()}
        for step, binding in original.sop_success.bindings.items()
    }
    resets = {rebind(asset): dict(joints) for asset, joints in original.reset_joint_positions.items()}
    if balance.startswith("Electronic_balance_open_"):
        # This USD is authored with the right panel already displaced 15 cm.
        # q=0 is open; q=-0.15 is closed (unlike the legacy balance).
        resets[balance]["PrismaticJoint_Electronic_balance_right"] = 0.0
        if "close_balance_door" in bindings:
            bindings["close_balance_door"]["joint_offsets"] = {
                "PrismaticJoint_Electronic_balance_right": 0.15
            }
    return replace(
        original, sop_success=replace(original.sop_success, bindings=bindings), reset_joint_positions=resets
    )


EVAL_TASKS.update({name: _t1_collection_variant(*variant) for name, variant in _T1_COLLECTION_VARIANTS.items()})

# Upstream 7162f3e adds a held-out catalog under the collection task's original
# name. Its 100 layouts retain the same stirrer asset and scoring bindings.
EVAL_TASKS["109-start_the_mixer"] = replace(
    EVAL_TASKS["109-stirrer-activation"], scene_spec_name="109-start_the_mixer"
)


# Explicit upright long-horizon catalog; retain the legacy slanted catalog.
EVAL_TASKS["101-electronic_balance_tare_task-0d"] = replace(
    EVAL_TASKS["101-electronic_balance_tare_task"], scene_spec_name="101-electronic_balance_tare_task-0d"
)


# Independent atomic scoring. B requires a separately validated held-funnel
# initial state; this registration alone does not initialize a grasp.
EVAL_TASKS["103-A-grasp_funnel"] = replace(
    EVAL_TASKS["103-install_funnel"],
    language_instruction="Grasp and lift the triangular funnel with the right hand.",
    episode_length_s=10.0,
    sop_success=SopSuccessSpec(
        protocol_name="grasp_funnel",
        bindings={"grasp_funnel": {
            "robot_asset_name": "robot", "hand_side": "right",
            "object_asset_name": "Triangular_funnel_7",
        }},
    ),
)
EVAL_TASKS["103-B-place_funnel"] = replace(
    EVAL_TASKS["103-install_funnel"],
    language_instruction="Place the held triangular funnel into the round-bottom flask's neck and release it.",
)


# Published atomic entries have distinct scene JSONs and task identities even
# though their scoring protocol is the corresponding step of task 106.
EVAL_TASKS["106_B-pipette_liquid_transfer_task"] = replace(
    EVAL_TASKS["106-pipette_liquid_transfer_task"],
    scene_spec_name="106_B-pipette_liquid_transfer_task",
    episode_length_s=30.0,
)
EVAL_TASKS["106_D-pipette_liquid_transfer_task"] = replace(
    EVAL_TASKS["106-pipette_liquid_transfer_task"],
    scene_spec_name="106_D-pipette_liquid_transfer_task",
    episode_length_s=30.0,
)


def get_eval_task_spec(task_name: str) -> EvalTaskSpec:
    """Look up the eval spec for ``task_name`` or raise with the known names."""
    if task_name not in EVAL_TASKS:
        known = ", ".join(sorted(EVAL_TASKS)) or "(none)"
        raise KeyError(f"No eval spec for task {task_name!r}. Known eval tasks: {known}")
    return EVAL_TASKS[task_name]
