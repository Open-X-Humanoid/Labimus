"""Scene feature extension registry."""

from benchmark.collection.scene_features.base import SceneFeature, get_scene_feature, register_scene_feature
from benchmark.collection.scene_features.particles import ParticlesSceneFeature
from benchmark.collection.scene_features.rigid import RigidSceneFeature

register_scene_feature(RigidSceneFeature())
register_scene_feature(ParticlesSceneFeature())

# TODO(upstream bug, not ours to fix): `feature/fix_api`'s merge into `main` (commit
# 00a4737) registers a FluidSceneFeature from `benchmark.collection.scene_features.fluid`,
# but that module was never actually committed -- importing it unconditionally makes
# every `x_main_collect.py` invocation crash at import time, for every robot/task, with
# no scene ever getting as far as being resolved. Import it defensively so this branch
# stays usable until whoever owns fix_api's fluid feature adds the missing file
# upstream; once it exists, this block registers it automatically, no further change
# needed here.
try:
    from benchmark.collection.scene_features.fluid import FluidSceneFeature
except ModuleNotFoundError:
    FluidSceneFeature = None
else:
    register_scene_feature(FluidSceneFeature())

__all__ = [
    "RigidSceneFeature",
    "ParticlesSceneFeature",
    "SceneFeature",
    "get_scene_feature",
    "register_scene_feature",
]
if FluidSceneFeature is not None:
    __all__.append("FluidSceneFeature")
