"""Isaac Sim / Kit multi-viewport docking helpers for benchmark collection."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

# Scene-camera viewports are small and unlocked; default Kit navigation is too fast.
_DEFAULT_SCENE_CAMERA_COI_DISTANCE = 1.2
# Manipulator model speeds are normalized (look ~ [1, 0.5], tumble ~ [1]), not degrees.
_DEFAULT_SCENE_CAMERA_PAN_SCALE = 0.36
_DEFAULT_SCENE_CAMERA_ROTATE_SCALE = 0.05
# Zoom-only tuning (dolly + mouse-wheel).
_DEFAULT_SCENE_CAMERA_ZOOM_SCALE = 1.0
_DEFAULT_SCENE_CAMERA_SCROLL_SPEED = 0.05
_KIT_DEFAULT_ZOOM_SPEED = 1.41421356
_SCENE_CAMERA_PREWARM_FRAMES = 4

_scene_camera_viewport_guards: dict[str, "_SceneCameraViewportGuard"] = {}


@dataclass
class SceneCameraViewportControlCfg:
    pan_scale: float = _DEFAULT_SCENE_CAMERA_PAN_SCALE
    rotate_scale: float = _DEFAULT_SCENE_CAMERA_ROTATE_SCALE
    zoom_scale: float = _DEFAULT_SCENE_CAMERA_ZOOM_SCALE
    scroll_speed: float = _DEFAULT_SCENE_CAMERA_SCROLL_SPEED
    coi_distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE


class _SceneCameraViewportGuard:
    def __init__(
        self,
        viewport_name: str,
        camera_prim_path: str,
        cfg: SceneCameraViewportControlCfg,
    ) -> None:
        self.viewport_name = viewport_name
        self.camera_prim_path = camera_prim_path
        self.cfg = cfg
        self._update_subscription = None
        self._interaction_active = False

    def install(self) -> bool:
        try:
            model = _viewport_camera_manipulator_model(self.viewport_name)
            if model is None:
                return False

            self._apply_fine_control(model)
            _sync_manipulator_from_camera_prim(
                self.viewport_name,
                model,
                self.camera_prim_path,
                coi_distance=self.cfg.coi_distance,
            )
            self._ensure_post_update_subscription()
            return True
        except Exception:
            return False

    def _ensure_post_update_subscription(self) -> None:
        if self._update_subscription is not None:
            return
        try:
            import omni.kit.app
        except ImportError:
            return

        app_iface = omni.kit.app.get_app_interface()
        stream = app_iface.get_post_update_event_stream()
        self._update_subscription = stream.create_subscription_to_pop(
            self._on_post_update,
            name=f"scene_camera_viewport_guard:{self.viewport_name}",
        )

    def _on_post_update(self, _event) -> None:
        model = _viewport_camera_manipulator_model(self.viewport_name)
        if model is None:
            return

        active = _model_interaction_active(model)
        if active and not self._interaction_active:
            self._apply_fine_control(model)
            _sync_manipulator_from_camera_prim(
                self.viewport_name,
                model,
                self.camera_prim_path,
                coi_distance=self.cfg.coi_distance,
            )
        elif self._interaction_active and not active:
            self._apply_fine_control(model)
        self._interaction_active = active

    def _apply_fine_control(self, model) -> None:
        cfg = self.cfg
        pan = max(float(cfg.pan_scale), 0.005)
        rotate = max(float(cfg.rotate_scale), 0.005)
        zoom = max(float(cfg.zoom_scale), 0.01)
        scroll = max(float(cfg.scroll_speed), 0.001)
        # Override Kit's per-gesture rotation_speed (otherwise one drag ~= 90 deg).
        model.set_floats("rotation_speed", [rotate, rotate, 1.0])
        model.set_floats("move_speed", [pan, pan, zoom])
        model.set_floats("scroll_speed", [scroll, scroll, scroll])
        model.set_floats("zoom_speed", [_KIT_DEFAULT_ZOOM_SPEED * zoom])
        model.set_floats("look_speed", [rotate, 0.5 * rotate])
        model.set_floats("tumble_speed", [rotate])


def create_camera_viewport(
    viewport_name: str,
    camera_prim_path: str,
    *,
    fine_control: bool = False,
    coi_distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE,
    eye_world: tuple[float, float, float] | None = None,
    look_target_world: tuple[float, float, float] | None = None,
    sensitivity_scale: float = _DEFAULT_SCENE_CAMERA_ROTATE_SCALE,
    pan_scale: float = _DEFAULT_SCENE_CAMERA_PAN_SCALE,
    zoom_scale: float = _DEFAULT_SCENE_CAMERA_ZOOM_SCALE,
    scroll_speed: float = _DEFAULT_SCENE_CAMERA_SCROLL_SPEED,
):
    """Create a camera viewport across supported Isaac Sim versions."""
    try:
        from isaacsim.core.rendering_manager import ViewportManager
    except ImportError:
        from isaacsim.core.utils.viewports import create_viewport_for_camera

        viewport_window = create_viewport_for_camera(viewport_name=viewport_name, camera_prim_path=camera_prim_path)
    else:
        viewport_window = ViewportManager.create_viewport_window(title=viewport_name, camera=camera_prim_path)

    if fine_control:
        schedule_scene_camera_viewport_controls(
            viewport_name,
            camera_prim_path,
            coi_distance=coi_distance,
            eye_world=eye_world,
            look_target_world=look_target_world,
            pan_scale=pan_scale,
            rotate_scale=sensitivity_scale,
            zoom_scale=zoom_scale,
            scroll_speed=scroll_speed,
        )
    return viewport_window


def apply_viewport_camera_view(
    viewport_name: str,
    camera_prim_path: str,
    eye_world: tuple[float, float, float],
    target_world: tuple[float, float, float],
) -> bool:
    """Apply eye/target through Kit ViewportCameraState so manipulator and render agree."""
    try:
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import Gf, Sdf
    except ImportError:
        return False

    viewport_api = _viewport_api_for_name(viewport_name)
    if viewport_api is None:
        return False

    stage = viewport_api.stage
    if stage is None:
        return False
    prim = stage.GetPrimAtPath(camera_prim_path)
    if prim is None or not prim.IsValid():
        return False

    coi_attr = prim.GetAttribute("omni:kit:centerOfInterest")
    if not coi_attr or not coi_attr.IsValid():
        prim.CreateAttribute(
            "omni:kit:centerOfInterest",
            Sdf.ValueTypeNames.Vector3d,
            True,
            Sdf.VariabilityUniform,
        ).Set(Gf.Vec3d(0.0, 0.0, -1.0))

    try:
        camera_state = ViewportCameraState(camera_prim_path, viewport_api)
        eye = Gf.Vec3d(float(eye_world[0]), float(eye_world[1]), float(eye_world[2]))
        target = Gf.Vec3d(float(target_world[0]), float(target_world[1]), float(target_world[2]))
        camera_state.set_position_world(eye, True)
        camera_state.set_target_world(target, True)
        return True
    except Exception:
        return False


def sync_external_right_viewport(
    env,
    right_eye,
    right_target,
    *,
    viewport_name: str = "extr_cam_right",
    camera_name: str = "camera_external_right",
) -> None:
    """Apply Isaac Lab camera pose and sync the Kit viewport manipulator."""
    import torch

    camera = env.scene[camera_name]
    eyes = torch.tensor([list(right_eye)], dtype=torch.float32, device=env.device)
    targets = torch.tensor([list(right_target)], dtype=torch.float32, device=env.device)
    camera.set_world_poses_from_view(eyes, targets)
    try:
        camera._update_poses()
    except Exception:
        pass
    camera_prim_path = f"{env.scene.env_prim_paths[0]}/{camera_name}"
    apply_viewport_camera_view(
        viewport_name,
        camera_prim_path,
        (float(right_eye[0]), float(right_eye[1]), float(right_eye[2])),
        (float(right_target[0]), float(right_target[1]), float(right_target[2])),
    )


def _flatten_matrix(matrix) -> list[float]:
    return [float(matrix[i][j]) for i in range(4) for j in range(4)]


def _disable_scene_camera_object_centric() -> None:
    """Keep pan/zoom pivot on the camera COI instead of ground/object picks."""
    try:
        import carb

        settings = carb.settings.get_settings()
        settings.set("/persistent/exts/omni.kit.manipulator.camera/objectCentric/useGroundPlane", False)
        settings.set("/persistent/exts/omni.kit.manipulator.camera/objectCentric/type", 0)
    except Exception:
        return


def _read_camera_local_transform_for_manipulator(viewport_name: str, camera_prim_path: str) -> list[float] | None:
    try:
        import omni.usd
        from pxr import Usd, UsdGeom
    except ImportError:
        return None

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return None
    prim = stage.GetPrimAtPath(camera_prim_path)
    if prim is None or not prim.IsValid():
        return None
    imageable = UsdGeom.Imageable(prim)
    if not imageable:
        return None
    time = Usd.TimeCode.Default()
    parent_xform = imageable.ComputeParentToWorldTransform(time)
    world_xform = imageable.ComputeLocalToWorldTransform(time)
    local_xform = world_xform * parent_xform.GetInverse()
    return _flatten_matrix(local_xform)


def _sync_viewport_projection_to_model(viewport_name: str, model) -> bool:
    viewport_api = _viewport_api_for_name(viewport_name)
    if viewport_api is None or model is None:
        return False
    projection = getattr(viewport_api, "projection", None)
    if projection is None:
        return False
    model.set_floats("projection", _flatten_matrix(projection))
    return True


def _sync_manipulator_from_camera_prim(
    viewport_name: str,
    model,
    camera_prim_path: str,
    *,
    coi_distance: float,
) -> None:
    """Mirror the viewport camera pose into the manipulator model."""
    if model is None:
        return

    _disable_scene_camera_object_centric()
    for item_name in ("ground_centric_movement", "object_centric_movement"):
        item = model.get_item(item_name)
        if item is not None:
            model.set_ints(item, [0])

    local_xform = _read_camera_local_transform_for_manipulator(viewport_name, camera_prim_path)
    if local_xform is not None:
        model.set_floats("initial_transform", local_xform)
        model.set_floats("transform", local_xform)

    _sync_viewport_projection_to_model(viewport_name, model)

    try:
        import omni.usd
    except ImportError:
        return

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return
    prim = stage.GetPrimAtPath(camera_prim_path)
    if prim is None or not prim.IsValid():
        return
    attr = prim.GetAttribute("omni:kit:centerOfInterest")
    if not attr or not attr.IsValid():
        set_scene_camera_center_of_interest(camera_prim_path, distance=coi_distance)
        attr = prim.GetAttribute("omni:kit:centerOfInterest")
        if not attr or not attr.IsValid():
            return
    coi = attr.Get()
    if coi is None:
        return

    item = model.get_item("center_of_interest")
    if item is None:
        return
    coi_values = [float(coi[0]), float(coi[1]), float(coi[2])]
    model.set_floats(item, coi_values)
    start_item = model.get_item("center_of_interest_start")
    if start_item is not None:
        model.set_floats(start_item, coi_values)


def set_scene_camera_center_of_interest(
    camera_prim_path: str,
    *,
    distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE,
) -> bool:
    """Author ``omni:kit:centerOfInterest`` for pan/zoom pivoting."""
    try:
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom
    except ImportError:
        return False

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return False
    prim = stage.GetPrimAtPath(camera_prim_path)
    if prim is None or not prim.IsValid():
        return False

    coi_distance = max(float(distance), 0.05)
    coi_local = Gf.Vec3d(0.0, 0.0, -coi_distance)

    camera = UsdGeom.Camera(prim)
    if camera:
        focus_attr = camera.GetFocusDistanceAttr()
        if focus_attr:
            focus_attr.Set(coi_distance)

    attr = prim.GetAttribute("omni:kit:centerOfInterest")
    if not attr or not attr.IsValid():
        attr = prim.CreateAttribute(
            "omni:kit:centerOfInterest",
            Sdf.ValueTypeNames.Vector3d,
            True,
            Sdf.VariabilityUniform,
        )
    attr.Set(coi_local)
    return True


def _model_interaction_active(model) -> bool:
    try:
        item = model.get_item("interaction_active")
        if item is None:
            return False
        values = model.get_as_ints(item)
        return bool(values and values[0])
    except Exception:
        return False


def _viewport_api_for_name(viewport_name: str):
    try:
        from omni.kit.viewport.window import get_viewport_window_instances
    except ImportError:
        return None

    for window in get_viewport_window_instances(None):
        title = getattr(window, "title", None) or ""
        if title != viewport_name:
            continue
        return getattr(window, "viewport_api", None)
    return None


def _viewport_camera_manipulator_model(viewport_name: str):
    try:
        from omni.kit.viewport.window import get_viewport_window_instances
    except ImportError:
        return None

    for window in get_viewport_window_instances(None):
        title = getattr(window, "title", None) or ""
        if title != viewport_name:
            continue
        find_layer = getattr(window, "_find_viewport_layer", None)
        if find_layer is None:
            return None
        cam_manip_item = find_layer("Camera", "manipulator")
        if cam_manip_item is None:
            return None
        cam_manip_layer = getattr(cam_manip_item, "layer", None)
        if cam_manip_layer is None:
            return None
        cam_manipulator = getattr(cam_manip_layer, "manipulator", None)
        if cam_manipulator is None:
            return None
        return getattr(cam_manipulator, "model", None)
    return None


def install_scene_camera_viewport_guard(
    viewport_name: str,
    camera_prim_path: str,
    *,
    pan_scale: float = _DEFAULT_SCENE_CAMERA_PAN_SCALE,
    rotate_scale: float = _DEFAULT_SCENE_CAMERA_ROTATE_SCALE,
    zoom_scale: float = _DEFAULT_SCENE_CAMERA_ZOOM_SCALE,
    scroll_speed: float = _DEFAULT_SCENE_CAMERA_SCROLL_SPEED,
    coi_distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE,
) -> bool:
    """Install fine navigation control for a scene-camera viewport."""
    cfg = SceneCameraViewportControlCfg(
        pan_scale=pan_scale,
        rotate_scale=rotate_scale,
        zoom_scale=zoom_scale,
        scroll_speed=scroll_speed,
        coi_distance=coi_distance,
    )
    guard = _scene_camera_viewport_guards.get(viewport_name)
    if guard is None:
        guard = _SceneCameraViewportGuard(viewport_name, camera_prim_path, cfg)
        _scene_camera_viewport_guards[viewport_name] = guard
    else:
        guard.camera_prim_path = camera_prim_path
        guard.cfg = cfg
    return guard.install()


def _sync_scene_camera_viewport(
    viewport_name: str,
    camera_prim_path: str,
    *,
    coi_distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE,
    eye_world: tuple[float, float, float] | None = None,
    look_target_world: tuple[float, float, float] | None = None,
    install_guard: bool = True,
    pan_scale: float = _DEFAULT_SCENE_CAMERA_PAN_SCALE,
    rotate_scale: float = _DEFAULT_SCENE_CAMERA_ROTATE_SCALE,
    zoom_scale: float = _DEFAULT_SCENE_CAMERA_ZOOM_SCALE,
    scroll_speed: float = _DEFAULT_SCENE_CAMERA_SCROLL_SPEED,
) -> None:
    if eye_world is not None and look_target_world is not None:
        apply_viewport_camera_view(viewport_name, camera_prim_path, eye_world, look_target_world)

    _sync_manipulator_from_camera_prim(
        viewport_name,
        _viewport_camera_manipulator_model(viewport_name),
        camera_prim_path,
        coi_distance=coi_distance,
    )
    if install_guard:
        install_scene_camera_viewport_guard(
            viewport_name,
            camera_prim_path,
            pan_scale=pan_scale,
            rotate_scale=rotate_scale,
            zoom_scale=zoom_scale,
            scroll_speed=scroll_speed,
            coi_distance=coi_distance,
        )


def _schedule_manipulator_prewarm(
    viewport_name: str,
    camera_prim_path: str,
    *,
    coi_distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE,
    frames: int = _SCENE_CAMERA_PREWARM_FRAMES,
) -> None:
    try:
        import omni.kit.app
    except ImportError:
        return

    async def _prewarm():
        app = omni.kit.app.get_app()
        for _ in range(frames):
            await app.next_update_async()
            _sync_manipulator_from_camera_prim(
                viewport_name,
                _viewport_camera_manipulator_model(viewport_name),
                camera_prim_path,
                coi_distance=coi_distance,
            )

    try:
        asyncio.ensure_future(_prewarm())
    except RuntimeError:
        return


def refresh_scene_camera_viewport(
    viewport_name: str,
    camera_prim_path: str,
    *,
    coi_distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE,
    eye_world: tuple[float, float, float] | None = None,
    look_target_world: tuple[float, float, float] | None = None,
) -> None:
    """Re-apply viewport camera view and fine-control after the external camera pose is reset."""
    try:
        _sync_scene_camera_viewport(
            viewport_name,
            camera_prim_path,
            coi_distance=coi_distance,
            eye_world=eye_world,
            look_target_world=look_target_world,
        )
        _schedule_manipulator_prewarm(
            viewport_name,
            camera_prim_path,
            coi_distance=coi_distance,
        )
    except Exception:
        # Viewport tuning is best-effort and must not interrupt data collection.
        return


def schedule_scene_camera_viewport_controls(
    viewport_name: str,
    camera_prim_path: str,
    *,
    coi_distance: float = _DEFAULT_SCENE_CAMERA_COI_DISTANCE,
    eye_world: tuple[float, float, float] | None = None,
    look_target_world: tuple[float, float, float] | None = None,
    pan_scale: float = _DEFAULT_SCENE_CAMERA_PAN_SCALE,
    rotate_scale: float = _DEFAULT_SCENE_CAMERA_ROTATE_SCALE,
    zoom_scale: float = _DEFAULT_SCENE_CAMERA_ZOOM_SCALE,
    scroll_speed: float = _DEFAULT_SCENE_CAMERA_SCROLL_SPEED,
):
    """Apply scene-camera guard once the viewport manipulator is ready."""
    try:
        import omni.kit.app
    except ImportError:
        return

    async def _configure():
        app = omni.kit.app.get_app()
        for _ in range(120):
            await app.next_update_async()
            model = _viewport_camera_manipulator_model(viewport_name)
            if model is None:
                continue
            try:
                _sync_scene_camera_viewport(
                    viewport_name,
                    camera_prim_path,
                    coi_distance=coi_distance,
                    eye_world=eye_world,
                    look_target_world=look_target_world,
                    pan_scale=pan_scale,
                    rotate_scale=rotate_scale,
                    zoom_scale=zoom_scale,
                    scroll_speed=scroll_speed,
                )
            except Exception:
                continue
            _schedule_manipulator_prewarm(
                viewport_name,
                camera_prim_path,
                coi_distance=coi_distance,
            )
            return

    try:
        asyncio.ensure_future(_configure())
    except RuntimeError:
        return


def _workspace_window_for_viewport(ui, wanted_title: str):
    w = ui.Workspace.get_window(wanted_title)
    if w is not None:
        return w
    try:
        from omni.kit.viewport.window import get_viewport_window_instances
    except ImportError:
        return None
    try:
        for inst in get_viewport_window_instances(None):
            title = getattr(inst, "title", None) or ""
            if title == wanted_title or title.endswith(wanted_title) or wanted_title in title:
                return ui.Workspace.get_window(title) or inst
    except Exception:
        pass
    return None


_VIEWPORT_TITLES_PROTECTED = frozenset({"Viewport", "cam_head", "extr_cam_right"})
_FALLBACK_HORIZONTAL_TITLES = frozenset(
    {
        "Stage",
        "Content",
        "Property",
        "Properties",
        "Layer",
        "Layers",
        "Asset Browser",
        "Assets",
        "Statistics",
        "Movie Capture",
        "Spreadsheet",
        "Material",
        "Shader",
        "Navigation",
        "Isaac Sim Assets",
    }
)
_FALLBACK_VERTICAL_TITLES = frozenset({"Console", "Output", "Script Editor", "Terminal"})


def _viewport_title_blocklist():
    names = set(_VIEWPORT_TITLES_PROTECTED)
    try:
        from isaacsim.core.utils.viewports import get_viewport_names

        names.update(get_viewport_names())
    except Exception:
        pass
    return frozenset(names)


def _side_min_for_panel_title(title: str, narrow_side: float, other_side: float) -> float:
    t = title.strip()
    if t in ("Stage", "Property", "Properties") or "Render Settings" in t:
        return float(narrow_side)
    return float(other_side)


def _dock_axis_for_position(ui, dock_pos):
    if dock_pos is None:
        return None
    try:
        lp = int(ui.DockPosition.LEFT)
        rp = int(ui.DockPosition.RIGHT)
        tp = int(ui.DockPosition.TOP)
        bp = int(ui.DockPosition.BOTTOM)
        v = int(dock_pos)
    except Exception:
        try:
            if dock_pos in (ui.DockPosition.LEFT, ui.DockPosition.RIGHT):
                return "horizontal"
            if dock_pos in (ui.DockPosition.TOP, ui.DockPosition.BOTTOM):
                return "vertical"
        except Exception:
            return None
        return None
    if v in (lp, rp):
        return "horizontal"
    if v in (tp, bp):
        return "vertical"
    return None


def _shrink_window_dock_node(ui, window_handle, *, side_min: float, bottom_min: float, axis=None) -> bool:
    dock_id = getattr(window_handle, "dock_id", None)
    if dock_id is None:
        return False
    resolved = axis
    if resolved is None:
        try:
            pos = ui.Workspace.get_dock_position(dock_id)
        except Exception:
            pos = None
        resolved = _dock_axis_for_position(ui, pos)
    if resolved is None:
        return False
    ok = False
    try:
        if resolved == "horizontal":
            ui.Workspace.set_dock_id_width(dock_id, float(side_min))
            ok = True
        else:
            ui.Workspace.set_dock_id_height(dock_id, float(bottom_min))
            ok = True
    except Exception:
        pass
    try:
        if resolved == "horizontal":
            window_handle.width = float(side_min)
        else:
            window_handle.height = float(bottom_min)
        ok = True
    except Exception:
        pass
    return ok


def shrink_auxiliary_kit_windows(
    ui,
    *,
    narrow_side_width: float = 48.0,
    other_side_width: float = 64.0,
    bottom_min_height: float = 48.0,
):
    skip_titles = _viewport_title_blocklist()
    shrunk_docks: set[int] = set()
    try:
        windows = list(ui.Workspace.get_windows())
    except Exception:
        windows = []

    for wh in windows:
        title = (getattr(wh, "title", None) or "").strip()
        if not title or title in skip_titles:
            continue
        dock_id = getattr(wh, "dock_id", None)
        if dock_id is None or dock_id in shrunk_docks:
            continue
        try:
            pos = ui.Workspace.get_dock_position(dock_id)
        except Exception:
            pos = None
        axis = _dock_axis_for_position(ui, pos)
        if axis is None:
            if "Render Settings" in title:
                axis = "horizontal"
            elif title in _FALLBACK_HORIZONTAL_TITLES:
                axis = "horizontal"
            elif title in _FALLBACK_VERTICAL_TITLES:
                axis = "vertical"
            else:
                continue
        side = _side_min_for_panel_title(title, narrow_side_width, other_side_width)
        if axis == "horizontal":
            ok = _shrink_window_dock_node(ui, wh, side_min=side, bottom_min=bottom_min_height, axis=axis)
        else:
            ok = _shrink_window_dock_node(
                ui,
                wh,
                side_min=other_side_width,
                bottom_min=bottom_min_height,
                axis=axis,
            )
        if ok:
            shrunk_docks.add(dock_id)


def schedule_viewport_layout_tl_tr_bottom(
    main_title: str = "Viewport",
    top_left_name: str = "cam_head",
    top_right_name: str = "extr_cam_right",
    top_row_ratio: float = 0.5,
    aux_narrow_side_width: float = 48.0,
    aux_other_side_width: float = 64.0,
    aux_bottom_min_height: float = 48.0,
):
    try:
        import omni.kit.app
        import omni.ui as ui
    except ImportError:
        return

    async def _dock():
        app = omni.kit.app.get_app()
        main_win = tl_win = tr_win = None
        for _ in range(80):
            await app.next_update_async()
            main_win = ui.Workspace.get_window(main_title) or _workspace_window_for_viewport(ui, main_title)
            tl_win = _workspace_window_for_viewport(ui, top_left_name)
            tr_win = _workspace_window_for_viewport(ui, top_right_name)
            if main_win is not None and tl_win is not None and tr_win is not None:
                break

        if main_win is None or tl_win is None or tr_win is None:
            return

        def _dock_extr_to_right_of_main():
            if hasattr(tr_win, "dock_in_window"):
                ok = tr_win.dock_in_window(main_title, ui.DockPosition.RIGHT)
                if ok:
                    return
            tr_win.dock_in(main_win, ui.DockPosition.RIGHT)

        try:
            tl_win.dock_in(main_win, ui.DockPosition.BOTTOM, float(top_row_ratio))
            await app.next_update_async()
            await app.next_update_async()
            main_win = ui.Workspace.get_window(main_title) or _workspace_window_for_viewport(ui, main_title)
            _dock_extr_to_right_of_main()
        except Exception:
            return
        try:
            for _ in range(8):
                await app.next_update_async()
                shrink_auxiliary_kit_windows(
                    ui,
                    narrow_side_width=float(aux_narrow_side_width),
                    other_side_width=float(aux_other_side_width),
                    bottom_min_height=float(aux_bottom_min_height),
                )
        except Exception:
            pass

    try:
        asyncio.ensure_future(_dock())
    except RuntimeError:
        return
