from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from benchmark.embodiments.base import EmbodimentBase
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


class Tianyi2DataCollectionEnvironment:
    name: str = "tianyi2_data_collection"

    @staticmethod
    def _to_vec3(value: tuple[float, float, float] | tuple[float, ...]) -> tuple[float, float, float]:
        return (float(value[0]), float(value[1]), float(value[2]))

    def get_env(self, args_cli: argparse.Namespace) -> IsaacLabArenaEnvironment:
        from isaaclab.sim import RenderCfg, SimulationCfg
        from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
        from scipy.spatial.transform import Rotation as R

        from benchmark.configs.tianyi2_collection import TIANYI2_COLLECTION_BASE_SCENE_USD, TIANYI2_COLLECTION_CONFIG
        from benchmark.scenes.task_catalog import (
            is_collection_task_json,
            load_collection_scene_spec,
            resolve_collection_scene_path,
            resolve_collection_task_json_scene,
        )
        from benchmark.scenes.layout import (
            LayoutSceneObject,
            build_scene_objects_from_layout,
            layout_container_to_spawn_spec,
            layout_items_to_spawn_specs,
            load_scene_layout_json,
            parse_scene_layout,
            spawn_tianyi2_layout_from_json,
        )
        from benchmark.core.scene import Scene
        from benchmark.collection.scene_features.particles import (
            particle_config_from_json,
            spawn_particles_prestartup,
        )
        from benchmark.envs.tianyi2.data_collection_task import Tianyi2DataCollectionTask
        from benchmark.utils.paths import resolve_benchmark_path
        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_base import ObjectType
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.utils.pose import Pose

        task_json_path = args_cli.task if is_collection_task_json(args_cli.task) else None
        task_name = args_cli.tianyi2_task_name or args_cli.benchmark_task_name
        scene_spec = None if task_json_path is not None else load_collection_scene_spec(task_name)
        if scene_spec is None and task_json_path is None:
            raise ValueError("Tianyi2 data collection environment requires --tianyi2_task_name or --task <json>.")
        posture_joint_targets = None
        scene_id = args_cli.tianyi2_scene_id or args_cli.scene_id
        layout_json_path: str | None = None
        layout_spawn_specs: list[dict[str, Any]] = []
        layout_items: list[Any] = []
        container_spawn_spec: dict[str, Any] | list[dict[str, Any]] | None = None
        room_usd_path: str | None = None
        layout_instance_names: list[str] = []
        scene_assets: list[Any] = []
        if task_json_path is not None:
            if scene_id is None:
                raise ValueError("Collection task JSON mode requires --scene_id.")
            _, _, layout_json_path = resolve_collection_task_json_scene(task_json_path, scene_id)
            layout_data = load_scene_layout_json(layout_json_path)
            parsed_layout = parse_scene_layout(layout_data)
            container_spawn_specs = [
                layout_container_to_spawn_spec(None, layout_container, json_path=json_path)
                for layout_container, json_path in zip(
                    parsed_layout.containers,
                    parsed_layout.container_json_paths,
                    strict=True,
                )
            ]
            container_spawn_spec = (
                container_spawn_specs[0] if len(container_spawn_specs) == 1 else container_spawn_specs
            )
            from benchmark.collection.scene_features.pipette_liquid import select_pipette_liquid_assets

            layout_items = select_pipette_liquid_assets(list(parsed_layout.items), args_cli)
            layout_spawn_specs = layout_items_to_spawn_specs(None, layout_items)
            layout_instance_names = [item.instance_name for item in layout_items]
            room_usd_path = str(resolve_benchmark_path(TIANYI2_COLLECTION_BASE_SCENE_USD))
            scene_assets = [
                LayoutSceneObject.from_room_usd(usd_path=room_usd_path),
                *[
                    LayoutSceneObject.from_layout_container(None, layout_container, json_path=json_path)
                    for layout_container, json_path in zip(
                        parsed_layout.containers,
                        parsed_layout.container_json_paths,
                        strict=True,
                    )
                ],
                *build_scene_objects_from_layout(None, layout_items),
            ]
        else:
            assert scene_spec is not None
            usd_path = resolve_collection_scene_path(scene_spec, scene_id)
            background = Object(name="tianyi2_scene", usd_path=usd_path, object_type=ObjectType.BASE)
            scene_assets = [background]

        robot_init_position = self._to_vec3(tuple(float(v) for v in args_cli.robot_init_position))
        robot_init_orientation = self._to_vec3(tuple(float(v) for v in args_cli.robot_init_orientation))
        embodiment_cls = _embodiment_class_for_environment(self.name, args_cli.embodiment)
        embodiment = cast(
            "EmbodimentBase",
            embodiment_cls(
                enable_cameras=args_cli.enable_cameras,
                posture_joint_targets=posture_joint_targets,
                apply_home_pose=False,
            ),
        )
        robot_quat = R.from_euler("xyz", robot_init_orientation, degrees=True).as_quat(canonical=False)
        embodiment.set_initial_pose(
            Pose(
                position_xyz=robot_init_position,
                rotation_xyzw=(float(robot_quat[0]), float(robot_quat[1]), float(robot_quat[2]), float(robot_quat[3])),
            )
        )

        task = Tianyi2DataCollectionTask(
            left_eye=tuple(TIANYI2_COLLECTION_CONFIG["view"]["left_eye"]),
            left_target=tuple(TIANYI2_COLLECTION_CONFIG["view"]["left_target"]),
            robot_init_position=robot_init_position,
            robot_init_orientation_deg=robot_init_orientation,
            tianyi2_task_name=args_cli.collection_task_name or (scene_spec.name if scene_spec is not None else None),
            tianyi2_task_description=args_cli.collection_task_description
            or (scene_spec.task_description if scene_spec is not None else None),
            tianyi2_task_params={
                **({"layout_json_path": layout_json_path} if layout_json_path is not None else {}),
                **({"layout_instance_names": layout_instance_names} if layout_instance_names else {}),
            },
            episode_length_s=1.0e9,
        )

        def _env_cfg_callback(env_cfg):
            env_cfg.sim = SimulationCfg(
                dt=1 / 120,
                render_interval=1,
                # DLSS 默认是 Performance 档（isaaclab.python.rendering.kit 里写死
                # rtx.post.dlss.execMode = 0），内部只按输出的一半边长渲染再 AI 放大。
                # 天平数显笔画在内部只剩 0.86 像素，光追打不中、时域重建又当噪声抑制，
                # 数字整块消失。DLAA 是原生分辨率 + AI 抗锯齿，不缩。
                # 实测：只关 DLSS 不够（只出轮廓），只超采样不关 DLSS 也不够（只出横带），
                # 两者必须同时。
                render=RenderCfg(
                    antialiasing_mode="DLAA",
                    enable_translucency=True,
                    # RTX Real-Time 2.0 的独立透射上限默认只有 3；穿过瓶壁后
                    # 内部液流会消失。旧版 translucency/maxRefractionBounces
                    # 对 RT2 无效，必须提高镜面/透射路径的上限。
                    carb_settings={"/rtx/rtpt/maxSpecularAndTransmissionBounces": 16},
                ),
                physics=PhysxCfg(
                    solver_type=1,
                    max_position_iteration_count=32,
                    max_velocity_iteration_count=1,
                ),
            )
            env_cfg.decimation = 1
            particles_payload = getattr(args_cli, "particles_config_json", None)
            particle_anchor_instance_name = None
            if particles_payload:
                particle_config = particle_config_from_json(particles_payload)
                if particle_config.anchor_asset is not None:
                    anchor_matches = [
                        item.instance_name
                        for item in layout_items
                        if item.registry_name == particle_config.anchor_asset
                    ]
                    if len(anchor_matches) > 1:
                        raise ValueError(
                            f"Particle anchor asset {particle_config.anchor_asset!r} matches "
                            f"multiple layout instances: {anchor_matches}"
                        )
                    if anchor_matches:
                        particle_anchor_instance_name = anchor_matches[0]
                    elif particle_config.anchor_required:
                        raise ValueError(
                            f"Particle anchor asset {particle_config.anchor_asset!r} was not found "
                            f"in layout {layout_json_path}"
                        )
            if room_usd_path is not None or particles_payload:
                from isaaclab.managers import EventTermCfg as EventTermCfg

                if env_cfg.events is None:
                    from isaaclab_arena.utils.configclass import make_configclass

                    EventsCfg = make_configclass("Tianyi2LayoutEventsCfg", [])
                    env_cfg.events = EventsCfg()
            if room_usd_path is not None:
                env_cfg.events.spawn_tianyi2_generated_scene = EventTermCfg(
                    func=spawn_tianyi2_layout_from_json,
                    mode="prestartup",
                    params={
                        "layout_spawn_specs": layout_spawn_specs,
                        "room_usd_path": room_usd_path,
                        "container_spawn_spec": container_spawn_spec,
                    },
                )
            if particles_payload:
                env_cfg.events.spawn_particles = EventTermCfg(
                    func=spawn_particles_prestartup,
                    mode="prestartup",
                    params={
                        "payload": particles_payload,
                        "anchor_instance_name": particle_anchor_instance_name,
                    },
                )
            return env_cfg

        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=scene_assets),
            task=task,
            teleop_device=None,
            env_cfg_callback=cast(Any, _env_cfg_callback),
        )

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--tianyi2_task_name",
            type=str,
            default=None,
            help="Built-in TianYi2 collection task name, e.g. TianYi2_Brainco2_task_01.",
        )
        parser.add_argument(
            "--tianyi2_scene_id",
            type=str,
            default=None,
            help="Optional Arena scene id, e.g. 101_0. Defaults to the configured task scene.",
        )
        parser.add_argument("--task", type=str, default=None, help=argparse.SUPPRESS)
        parser.add_argument("--scene_id", type=str, default=None, help=argparse.SUPPRESS)
        parser.add_argument("--benchmark_task_name", type=str, default=None, help=argparse.SUPPRESS)
        parser.add_argument("--collection_task_name", type=str, default=None, help=argparse.SUPPRESS)
        parser.add_argument("--collection_task_description", type=str, default=None, help=argparse.SUPPRESS)
        parser.add_argument("--embodiment", type=str, default="tianyi2_brainco2_joint", help="Embodiment to use.")
        parser.add_argument(
            "--robot_init_position",
            nargs=3,
            type=float,
            required=True,
            help="Initial robot position in world coordinates from the resolved task config.",
        )
        parser.add_argument(
            "--robot_init_orientation",
            nargs=3,
            type=float,
            required=True,
            help="Initial robot orientation in XYZ Euler degrees from the resolved task config.",
        )


class Tianyi2Revo3DataCollectionEnvironment(Tianyi2DataCollectionEnvironment):
    name: str = "tianyi2_revo3_data_collection"

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser) -> None:
        Tianyi2DataCollectionEnvironment.add_cli_args(parser)
        parser.set_defaults(embodiment="tianyi2_revo3_joint")


def _embodiment_class_for_environment(environment_name: str, requested_embodiment: str):
    from benchmark.embodiments.tianyi2 import Tianyi2Brainco2JointEmbodiment, Tianyi2Revo3JointEmbodiment

    if environment_name == Tianyi2Revo3DataCollectionEnvironment.name:
        return Tianyi2Revo3JointEmbodiment
    if requested_embodiment != Tianyi2Brainco2JointEmbodiment.name:
        raise KeyError(f"Benchmark embodiment {requested_embodiment!r} is not supported.")
    return Tianyi2Brainco2JointEmbodiment
