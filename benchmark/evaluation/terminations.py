# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Termination terms for spatial (place-into-container) success.

Ports the benchmark's ``Task_Check.check_relative_position(relation="inside")``
semantics -- world-frame AABB containment with a 6-vector tolerance -- so the
migrated numbers stay comparable to the original benchmark's. The upstream
``PickAndPlaceTask`` judges success by contact force instead, which would change
what "success" means and needs a contact reporter baked into the USD.

The moving object's USD bound is cached in its rigid-body frame, preserving
root scale and descendant transforms, then rotated and translated using current
physics tensors. USD transforms can remain at reset under the fabric pipeline.
The cached bound is conservative for complex geometry, like USD's own bounds.

One deliberate approximation versus the original:

* The "hand has let go" check tests the fingertip link's *origin point* against
  the container box, where the original tested the whole link AABB. A point is
  contained more easily than a box, so this makes releasing (i.e. success)
  strictly harder to claim, never easier.
"""
from __future__ import annotations

import torch
import warp as wp
from pxr import Gf, Usd, UsdGeom

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

# Include the stage and device so independent environments never share geometry.
_STATIC_AABB_CACHE: dict[tuple[Usd.Stage, str, str], tuple[torch.Tensor, torch.Tensor]] = {}
_OBJECT_EXTENT_CACHE: dict[tuple[Usd.Stage, str, str], torch.Tensor] = {}


def _resolve_env_prim_path(template: str, env_index: int) -> str:
    """Turn a ``{ENV_REGEX_NS}``-templated path into a concrete per-env prim path."""
    return template.replace("{ENV_REGEX_NS}", f"/World/envs/env_{env_index}")


def _world_aabb(stage: Usd.Stage, prim_path: str, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame AABB of ``prim_path`` (including descendants) as (min, max)."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"termination: prim not found on stage: {prim_path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=True)
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo = torch.tensor([rng.GetMin()[i] for i in range(3)], dtype=torch.float32, device=device)
    hi = torch.tensor([rng.GetMax()[i] for i in range(3)], dtype=torch.float32, device=device)
    return lo, hi


def _container_aabb(env: ManagerBasedRLEnv, container_prim_path: str) -> tuple[torch.Tensor, torch.Tensor]:
    """World AABB of the (static, baked-in) container prim, computed once and cached."""
    key = (env.scene.stage, str(env.device), container_prim_path)
    if key not in _STATIC_AABB_CACHE:
        path = _resolve_env_prim_path(container_prim_path, 0)
        _STATIC_AABB_CACHE[key] = _world_aabb(env.scene.stage, path, str(env.device))
    return _STATIC_AABB_CACHE[key]


def _object_aabb(
    env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg, object_prim_path: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Current world AABB of the tracked rigid object, per env: (min, max) of shape (N, 3)."""
    asset = env.scene[object_cfg.name]
    # asset data is warp-backed in this Isaac Lab build; convert as upstream does
    root_pos_w = wp.to_torch(asset.data.root_pos_w)  # (N, 3)

    root_quat_w = wp.to_torch(asset.data.root_quat_w)  # (N, 4), xyzw
    key = (env.scene.stage, str(env.device), object_prim_path)
    if key not in _OBJECT_EXTENT_CACHE:
        path = _resolve_env_prim_path(object_prim_path, 0)
        prim = env.scene.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"termination: prim not found on stage: {path}")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=True)
        # Preserve the oriented bound, not its world-aligned envelope. Undo only
        # the USD rigid pose: the remaining geometry includes root/child scale,
        # child rotations and offsets. Using USD for both sides also works when
        # the first evaluation happens after physics has already moved the body.
        # Isaac Lab root pose is the actor frame of body index 0 (see its
        # get_root_com_pose_from_root_link_pose kernel), not necessarily the
        # asset Xform. Articulations such as the pipette nest that body below it.
        frame_prim = prim
        body_names = getattr(asset, "body_names", None)
        if body_names:
            matches = [
                child for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                if child.GetName() == body_names[0]
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"termination: expected one root body {body_names[0]!r} under {path}, got {len(matches)}"
                )
            frame_prim = matches[0]
        usd_world = UsdGeom.XformCache().GetLocalToWorldTransform(frame_prim)
        usd_transform = Gf.Transform(usd_world)
        origin = usd_transform.GetTranslation()
        inverse_rotation = usd_transform.GetRotation().GetInverse()
        corners = []
        xforms = UsdGeom.XformCache()
        # Aggregate each boundable in body space. A non-model Xform's aggregate
        # USD bound can already be world-aligned, even for UntransformedBound;
        # inverting that envelope would bake reset-orientation inflation in.
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if not child.IsA(UsdGeom.Boundable):
                continue
            imageable = UsdGeom.Imageable(child)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            bound = cache.ComputeUntransformedBound(child)
            bounds_range = bound.GetRange()
            if bounds_range.IsEmpty():
                continue
            bounds_matrix = bound.GetMatrix() * xforms.GetLocalToWorldTransform(child)
            corners.extend(
                inverse_rotation.TransformDir(bounds_matrix.Transform(bounds_range.GetCorner(i)) - origin)
                for i in range(8)
            )
        if not corners:
            raise RuntimeError(f"termination: no bounded geometry under prim: {path}")
        _OBJECT_EXTENT_CACHE[key] = torch.tensor(
            [list(corner) for corner in corners], dtype=root_pos_w.dtype, device=env.device
        )

    corners = _OBJECT_EXTENT_CACHE[key].unsqueeze(0).expand(root_pos_w.shape[0], -1, -1)
    rotation = root_quat_w[:, None, :].expand(-1, corners.shape[1], -1)
    world_corners = quat_apply(rotation, corners) + root_pos_w[:, None, :]
    return world_corners.amin(dim=1), world_corners.amax(dim=1)


def _aabb_inside(
    a_min: torch.Tensor, a_max: torch.Tensor, b_min: torch.Tensor, b_max: torch.Tensor, tolerance: torch.Tensor
) -> torch.Tensor:
    """A inside B, mirroring ``Task_Check.check_relative_position(relation="inside")``.

    ``tolerance`` is the original 6-vector: the first 3 slacken the lower bound
    (allowing penetration), the last 3 slacken the upper bound (allowing the
    object to stick out of the top).
    """
    cond_min = torch.all(a_min >= (b_min - tolerance[:3]), dim=-1)
    cond_max = torch.all(a_max <= (b_max + tolerance[3:]), dim=-1)
    return cond_min & cond_max


def object_inside_container(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    object_prim_path: str,
    container_prim_path: str,
    inside_tolerance: tuple[float, ...],
    release_body_name: str | None = None,
) -> torch.Tensor:
    """Success when the object is inside the container and the hand has let go.

    Args:
        env: the RL env.
        object_cfg: scene entity of the tracked (promoted-to-rigid) object.
        object_prim_path: templated prim path of that object, for measuring extents.
        container_prim_path: templated prim path of the static container.
        inside_tolerance: 6-vector (min_xyz slack, max_xyz slack), metres.
        release_body_name: robot body that must be *outside* the container for the
            placement to count as finished. ``None`` skips the release check.

    Returns:
        Bool tensor of shape (num_envs,).
    """
    device = env.device
    tolerance = torch.as_tensor(inside_tolerance, dtype=torch.float32, device=device)
    if tolerance.numel() != 6:
        raise ValueError(f"inside_tolerance must have 6 entries, got {tolerance.numel()}")

    c_min, c_max = _container_aabb(env, container_prim_path)
    o_min, o_max = _object_aabb(env, object_cfg, object_prim_path)
    placed = _aabb_inside(o_min, o_max, c_min, c_max, tolerance)

    if release_body_name is None:
        return placed

    robot = env.scene["robot"]
    body_ids, _ = robot.find_bodies(release_body_name)
    if not body_ids:
        raise RuntimeError(f"termination: robot body {release_body_name!r} not found")
    hand_pos_w = wp.to_torch(robot.data.body_pos_w)[:, body_ids[0]]  # (N, 3)
    # point-in-box, zero tolerance -- matches the original's zero-tolerance call
    hand_inside = torch.all(hand_pos_w >= c_min, dim=-1) & torch.all(hand_pos_w <= c_max, dim=-1)
    return placed & ~hand_inside
