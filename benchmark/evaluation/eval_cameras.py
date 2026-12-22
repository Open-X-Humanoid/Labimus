"""Policy evaluation renders only the head RGB frame at the stored dataset size."""
from __future__ import annotations


def configure_eval_cameras(env_cfg) -> None:
    """Drop collection supersampling, depth, and the unused external camera.

    Training images are 1280x720 head RGB, later resized to the checkpoint
    input. The 2560x1440 supersample exists so balance digits survive collection.
    Nested Isaac configs are copied on access, so the edited camera is stored back.
    """
    head = env_cfg.scene.camera_head
    head.width = 1280
    head.height = 720
    head.data_types = ["rgb"]
    env_cfg.scene.camera_head = head
    env_cfg.scene.camera_external_right = None
    camera_obs = env_cfg.observations.camera_obs
    for name in list(vars(camera_obs)):
        if name.startswith("_"):
            continue
        if name.startswith("camera_external") or name.endswith("distance_to_image_plane"):
            delattr(camera_obs, name)
    env_cfg.observations.camera_obs = camera_obs
    print("[eval_tianyi2] head camera 1280x720 rgb; depth and external camera off", flush=True)
