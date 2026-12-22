from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from benchmark.collection.config_models import CollectionConfigError, ParticleConfig, ResolvedCollectionProfile


# Quick A/B tuning for all rigid-particle tasks using this spawner (including 102).
# Set False and restart collection to restore the original authored properties.
PARTICLE_STABILITY_ENABLED = True
# PARTICLE_STABILITY_ENABLED = False
PARTICLE_LINEAR_DAMPING = 0.5  # [1/s]; dissipates motion, not a frequency-selective filter.
PARTICLE_ANGULAR_DAMPING = 0.5  # [1/s]
PARTICLE_MAX_DEPENETRATION_VELOCITY = 0.1  # [m/s]; original value: 1.0.
PARTICLE_MAX_CONTACT_IMPULSE = 0.02  # [N*s] per contact, NOT a total force/energy cap.


class ParticlesSceneFeature:
    """Rigid granular material composed of instanced USD rigid bodies."""

    name = "particles"

    def validate(self, profile: ResolvedCollectionProfile) -> None:
        config = profile.task.particles
        if config is None or not config.enabled:
            raise CollectionConfigError(
                f"Particle task {profile.task.task_id} requires an enabled [particles] table"
            )
        if profile.task.physics_backend != "physx":
            raise CollectionConfigError("Rigid particles currently require the PhysX backend")


def particle_config_to_json(config: ParticleConfig | None) -> str | None:
    if config is None or not config.enabled:
        return None
    payload = asdict(config)
    payload["asset_path"] = str(config.asset_path)
    return json.dumps(payload, separators=(",", ":"))


def particle_config_from_json(payload: str) -> ParticleConfig:
    data = json.loads(payload)
    return ParticleConfig(
        enabled=bool(data["enabled"]),
        asset_path=Path(data["asset_path"]),
        root_path=str(data["root_path"]),
        count=int(data["count"]),
        center=tuple(float(v) for v in data["center"]),
        radius=float(data["radius"]),
        z_range=tuple(float(v) for v in data["z_range"]),
        physx_mass_kg=float(data["physx_mass_kg"]),
        display_mass_kg=float(data["display_mass_kg"]),
        seed=int(data["seed"]),
        anchor_asset=(str(data["anchor_asset"]) if data.get("anchor_asset") else None),
        anchor_mode=str(data.get("anchor_mode", "world_bbox_top")),
        anchor_offset=tuple(float(v) for v in data.get("anchor_offset", (0.0, 0.0, 0.0))),
        anchor_required=bool(data.get("anchor_required", False)),
        static_display=bool(data.get("static_display", False)),
    )


def spawn_rigid_particles(stage: Any, config: ParticleConfig) -> tuple[Any, ...]:
    """Spawn reproducible rigid particles before the first simulation reset."""

    from omni.physx.scripts import physicsUtils
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

    if not config.enabled:
        return ()
    root_path = Sdf.Path(config.root_path)
    if stage.GetPrimAtPath(root_path):
        raise ValueError(f"Particle root already exists: {root_path}")
    root = UsdGeom.Xform.Define(stage, root_path)
    if PARTICLE_STABILITY_ENABLED:
        print(
            "[ParticlesSpawn:stability] "
            f"root={config.root_path} "
            f"linear_damping={PARTICLE_LINEAR_DAMPING}/s "
            f"angular_damping={PARTICLE_ANGULAR_DAMPING}/s "
            f"max_depenetration_velocity={PARTICLE_MAX_DEPENETRATION_VELOCITY}m/s "
            f"max_contact_impulse={PARTICLE_MAX_CONTACT_IMPULSE}N*s",
            flush=True,
        )
    rng = random.Random(config.seed)
    result = []
    cx, cy, cz = config.center
    for index in range(config.count):
        path = root_path.AppendChild(f"particle_{index:05d}")
        prim = stage.DefinePrim(path)
        prim.GetReferences().AddReference(str(config.asset_path))
        prim.SetInstanceable(True)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        radial = config.radius * math.sqrt(rng.random())
        position = Gf.Vec3f(
            cx + radial * math.cos(theta),
            cy + radial * math.sin(theta),
            cz + rng.uniform(config.z_range[0], config.z_range[1]),
        )
        xform = UsdGeom.Xformable(prim)
        physicsUtils.set_or_add_translate_op(xform, translate=position)
        rigid_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rigid_api.CreateSolverPositionIterationCountAttr(50)
        rigid_api.CreateSolverVelocityIterationCountAttr(1)
        rigid_api.CreateMaxAngularVelocityAttr().Set(500.0)
        rigid_api.CreateSleepThresholdAttr(5.0e-3)
        rigid_api.CreateStabilizationThresholdAttr(5.0e-3)
        rigid_api.CreateEnableGyroscopicForcesAttr().Set(True)
        rigid_api.CreateMaxDepenetrationVelocityAttr().Set(1.0)
        if PARTICLE_STABILITY_ENABLED:
            rigid_api.CreateLinearDampingAttr().Set(PARTICLE_LINEAR_DAMPING)
            rigid_api.CreateAngularDampingAttr().Set(PARTICLE_ANGULAR_DAMPING)
            rigid_api.CreateMaxDepenetrationVelocityAttr().Set(PARTICLE_MAX_DEPENETRATION_VELOCITY)
            rigid_api.CreateMaxContactImpulseAttr().Set(PARTICLE_MAX_CONTACT_IMPULSE)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(config.physx_mass_kg)
        result.append(prim)
    return tuple(result)


def spawn_particles_from_json(stage: Any, payload: str | None) -> tuple[Any, ...]:
    return () if not payload else spawn_rigid_particles(stage, particle_config_from_json(payload))


def _environment_relative_root(root_path: str) -> str:
    """Return the part of a particle root that belongs below an Arena env."""

    parts = root_path.strip("/").split("/")
    if len(parts) >= 4 and parts[:2] == ["World", "envs"] and parts[2].startswith("env_"):
        return "/".join(parts[3:])
    return "/".join(parts)


def _anchored_particle_center(stage: Any, anchor_prim_path: str, config: ParticleConfig) -> tuple[float, float, float]:
    """Place the particle cloud above the anchor's world-space geometry."""

    from pxr import Usd, UsdGeom

    anchor = stage.GetPrimAtPath(anchor_prim_path)
    if not anchor or not anchor.IsValid():
        raise ValueError(f"Particle anchor prim not found: {anchor_prim_path}")
    if config.anchor_mode != "world_bbox_top":
        raise ValueError(f"Unsupported particle anchor mode: {config.anchor_mode}")

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    world_range = cache.ComputeWorldBound(anchor).ComputeAlignedBox()
    if world_range.IsEmpty():
        raise ValueError(f"Particle anchor has an empty world bound: {anchor_prim_path}")
    minimum = world_range.GetMin()
    maximum = world_range.GetMax()
    offset = config.anchor_offset
    center = (
        0.5 * (float(minimum[0]) + float(maximum[0])) + offset[0],
        0.5 * (float(minimum[1]) + float(maximum[1])) + offset[1],
        float(maximum[2]) + offset[2],
    )
    print(
        "[ParticlesSpawn:anchor] "
        f"asset={config.anchor_asset} prim={anchor_prim_path} "
        f"bbox_min={tuple(float(value) for value in minimum)} "
        f"bbox_max={tuple(float(value) for value in maximum)} "
        f"offset={config.anchor_offset} center={center} count={config.count}",
        flush=True,
    )
    return center


def spawn_particles_prestartup(
    env: Any,
    env_ids: Any,
    payload: str | None,
    anchor_instance_name: str | None = None,
) -> None:
    """Spawn particles in every Arena environment before physics is initialized."""

    del env_ids
    if not payload:
        return
    config = particle_config_from_json(payload)
    root_suffix = _environment_relative_root(config.root_path)
    if not root_suffix:
        raise ValueError("Particle root_path must contain a path below the environment root")
    for env_prim_path in env.scene.env_prim_paths:
        center = config.center
        if config.anchor_asset is not None:
            if anchor_instance_name is None:
                if config.anchor_required:
                    raise ValueError(
                        f"Particle anchor asset {config.anchor_asset!r} was not resolved in the scene layout"
                    )
            else:
                anchor_path = (
                    f"{env_prim_path.rstrip('/')}/generated_scene/grabable_items/"
                    f"{anchor_instance_name}"
                )
                center = _anchored_particle_center(env.sim.stage, anchor_path, config)
        env_config = replace(
            config,
            root_path=f"{env_prim_path.rstrip('/')}/{root_suffix}",
            center=center,
        )
        spawn_rigid_particles(env.sim.stage, env_config)


__all__ = [
    "ParticlesSceneFeature",
    "particle_config_from_json",
    "particle_config_to_json",
    "spawn_particles_prestartup",
    "spawn_particles_from_json",
    "spawn_rigid_particles",
]
