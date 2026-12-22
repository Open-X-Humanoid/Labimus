from __future__ import annotations

from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg
from isaaclab_arena.scene.scene import Scene as ArenaScene


class Scene(ArenaScene):
    """Benchmark-local Scene that avoids importing Arena's TianYi2 scene helpers."""

    def modify_env_cfg(self, env_cfg: IsaacLabArenaManagerBasedRLEnvCfg) -> IsaacLabArenaManagerBasedRLEnvCfg:
        return env_cfg
