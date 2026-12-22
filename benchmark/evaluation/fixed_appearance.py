"""Apply the frozen 101-A visual preset without changing physical state."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def validate_fixed_appearance_preset(path: str | Path, repo_root: str | Path,
                                     *, scene_id: str, seed: int) -> dict:
    """Load and verify a portable, content-pinned appearance preset."""
    preset_path = Path(path)
    if not preset_path.is_absolute():
        preset_path = Path(repo_root) / preset_path
    preset = json.loads(preset_path.read_text(encoding="utf-8"))
    if preset.get("scene_id") != scene_id or preset.get("seed") != seed:
        raise ValueError("Appearance preset scene/seed does not match the requested evaluation")
    if preset.get("appearance_condition") != "joint":
        raise ValueError("Only the frozen joint appearance preset is supported")
    material = preset.get("material") or {}
    if material.get("workspace") != "operation":
        raise ValueError("Appearance preset workspace must be operation")
    data = Path(__file__).with_name("materials")
    for key, name in (("catalog_sha256", "catalog.json"),
                      ("shader_sha256", "LabMaterial.mdl"),
                      ("hood_faces_sha256", "hood_faces.json")):
        digest = hashlib.sha256((data / name).read_bytes()).hexdigest()
        if material.get(key) != digest:
            raise ValueError(f"Appearance asset hash mismatch: {name}")
    # The historical artifact contained a private absolute reference path. It is
    # audit provenance only and is deliberately not required by the runtime.
    preset.pop("reference_result", None)
    return preset


class FixedAppearance:
    """Apply visual state after every reset and prove robot/object state is unchanged."""

    def __init__(self, row: dict, output: str | Path):
        self.row, self.output = row, Path(output)
        self.material = self.light = None
        self.records = []

    def apply(self, env, result):
        import numpy as np
        import omni.usd
        from pxr import UsdLux, UsdGeom

        from .lab_materials import LabMaterialController
        from .env_randomizer import EnvRandomizer

        e = env.unwrapped

        def array(value):
            if not hasattr(value, "detach"):
                import warp as wp
                value = wp.to_torch(value)
            return value.detach().cpu().numpy().copy()

        def snapshot():
            values = {}
            for group in ("articulations", "rigid_objects"):
                for name, obj in getattr(e.scene, group).items():
                    for field in ("root_state_w", "joint_pos", "joint_vel"):
                        if hasattr(obj.data, field):
                            values[f"{group}/{name}/{field}"] = array(getattr(obj.data, field))
            if not values:
                raise AssertionError("No physical state evidence")
            return values

        before = snapshot()
        if self.material is None:
            self.material = LabMaterialController(
                omni.usd.get_context().get_stage(), {"workspace": "operation"},
                self.row["appearance_seed"])
            self.light = EnvRandomizer(["C"], {}, self.row["appearance_seed"])
        m, l = self.row.get("material"), self.row.get("lighting")
        selected = None
        if m is not None:
            selected = self.material.apply_preset(m["table_index"], m["wall_index"])
            for key in ("table_id", "wall_id", "catalog_sha256", "shader_sha256"):
                if selected[key] != m[key]:
                    raise ValueError(f"Material version mismatch: {key}")
        if l is not None:
            if not self.light._light_defaults:
                raise ValueError("No lights selected")
            # Historical 101-A set colorTemperature and a neutral color. The
            # newer generic randomizer multiplies in a Kelvin-derived RGB tint,
            # so keep this frozen-contract implementation local to the preset.
            from pxr import Gf
            for defaults in self.light._light_defaults.values():
                prim = defaults["prim"]
                api = UsdLux.LightAPI(prim)
                api.GetEnableColorTemperatureAttr().Set(True)
                api.GetColorTemperatureAttr().Set(l["kelvin"])
                api.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
                api.GetIntensityAttr().Set(defaults["intensity"] * l["factor"])
                xformable = UsdGeom.Xformable(prim)
                rotation = Gf.Vec3f(defaults["rot"][0],
                                    defaults["rot"][1] + l["delta_y"],
                                    defaults["rot"][2] + l["delta_z"])
                for op in xformable.GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                        op.Set(rotation)
                        break
                else:
                    xformable.AddRotateXYZOp().Set(rotation)
        lights = {}
        for path, defaults in (self.light._light_defaults.items() if l is not None else ()):
            prim = defaults["prim"]
            api = UsdLux.LightAPI(prim)
            intensity = float(api.GetIntensityAttr().Get())
            kelvin = float(api.GetColorTemperatureAttr().Get())
            color = api.GetColorAttr().Get()
            if not np.isclose(intensity, defaults["intensity"] * l["factor"]):
                raise ValueError("Applied light intensity differs from preset")
            if not np.isclose(kelvin, l["kelvin"]):
                raise ValueError("Applied light temperature differs from preset")
            if not np.allclose(color, [1.0, 1.0, 1.0]):
                raise ValueError("Applied light tint differs from historical neutral color")
            rotation = next(op.Get() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                            if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ)
            expected = [defaults["rot"][0], defaults["rot"][1] + l["delta_y"],
                        defaults["rot"][2] + l["delta_z"]]
            if not np.allclose(rotation, expected):
                raise ValueError("Applied light rotation differs from preset")
            lights[path] = {"intensity": intensity, "kelvin": kelvin,
                            "color": list(color),
                            "rotation": list(rotation)}

        obs, extras = result
        cameras = dict(obs["camera_obs"])
        for _ in range(4):
            e.sim.render()
        for key in cameras:
            sensor_name, dtype = key.rsplit("_", 1)
            sensor = e.scene[sensor_name]
            sensor.update(0.0, force_recompute=True)
            value = sensor.data.output[dtype]
            if dtype == "rgb":
                value = value[..., :3]
            if tuple(value.shape) != tuple(cameras[key].shape):
                raise ValueError(f"Camera shape changed after appearance: {key}")
            cameras[key] = value.clone() if hasattr(value, "clone") else value
        after = snapshot()
        if before.keys() != after.keys() or any(
                not np.array_equal(before[key], after[key]) for key in before):
            raise AssertionError("Rendering changed physical state")
        new_obs = dict(obs)
        new_obs["camera_obs"] = cameras
        self.records.append({"requested": self.row, "material": selected,
                             "lights": lights, "physical_state_unchanged": True,
                             "checked_state_fields": list(before)})
        self.output.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        return new_obs, extras


class FixedAppearanceStepWrapper:
    """Refresh the fixed appearance on Isaac's in-step vector auto-resets.

    Isaac Lab resets completed environments inside ``step`` and does not call
    the public ``reset`` method, so wrapping only ``env.reset`` applies the
    preset for the first episode only. Re-render and replace returned camera
    observations whenever the step reports a terminated or truncated env.
    """

    def __init__(self, env, appearance: FixedAppearance):
        self._env = env
        self._appearance = appearance

    def __getattr__(self, name):
        return getattr(self._env, name)

    @staticmethod
    def _any_true(value) -> bool:
        if hasattr(value, "any"):
            value = value.any()
        if hasattr(value, "item"):
            value = value.item()
        return bool(value)

    def step(self, action):
        result = self._env.step(action)
        if not isinstance(result, tuple) or len(result) != 5:
            raise TypeError("Fixed appearance wrapper expects a Gymnasium five-value step result")
        observations, reward, terminated, truncated, info = result
        if self._any_true(terminated) or self._any_true(truncated):
            observations, info = self._appearance.apply(
                self._env.unwrapped, (observations, info))
        return observations, reward, terminated, truncated, info
