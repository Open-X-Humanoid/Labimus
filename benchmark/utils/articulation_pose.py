"""Convert layout asset-origin poses to articulated root-body reset poses."""
from __future__ import annotations

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


def root_body_reset_pose(usd_path, root_suffix, position, rotation_xyzw, scale):
    stage = Usd.Stage.Open(str(usd_path))
    asset = stage.GetDefaultPrim()
    root = stage.GetPrimAtPath(str(asset.GetPath()) + (root_suffix or ""))
    # Roots authored on a scope or world joint require a separate body resolver.
    # Preserve their existing behavior rather than selecting an arbitrary body.
    if not root or not root.HasAPI(UsdPhysics.RigidBodyAPI):
        return tuple(position), tuple(rotation_xyzw)
    cache = UsdGeom.XformCache()
    relative = cache.GetLocalToWorldTransform(root) * cache.GetLocalToWorldTransform(asset).GetInverse()
    offset = np.asarray(relative.ExtractTranslation()) * np.asarray(scale)
    local_quat = relative.ExtractRotationQuat()
    local_rotation = Rotation.from_quat([*local_quat.GetImaginary(), local_quat.GetReal()])
    asset_rotation = Rotation.from_quat(rotation_xyzw)
    return (
        tuple(np.asarray(position) + asset_rotation.apply(offset)),
        tuple((asset_rotation * local_rotation).as_quat()),
    )
