import math
import json
import numpy as np
import logging

logger = logging.getLogger(__name__)


def kelvin_to_rgb(kelvin: float) -> tuple:
    """Convert color temperature (K) to linear RGB in [0.0, 1.0].
    Uses Tanner Helland's algorithm. Valid range: 1000–40000 K.
    """
    t = max(1000.0, min(40000.0, kelvin)) / 100.0
    if t <= 66:
        r = 1.0
        g = (99.4708025861 * math.log(t) - 161.1195681661) / 255.0
        b = 0.0 if t <= 19 else (138.5177312231 * math.log(t - 10) - 305.0447927307) / 255.0
    else:
        r = 329.698727446 * math.pow(t - 60, -0.1332047592) / 255.0
        g = 288.1221695283 * math.pow(t - 60, -0.0755148492) / 255.0
        b = 1.0
    return (max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)))


def load_material_catalog(json_path: str) -> dict:
    """Load material catalog from a JSON file for external (e.g. QwenVL-generated) catalogs.

    JSON format:
    {
        "table": [["name", [r, g, b], roughness, metallic], ...],
        "wall":  [["name", [r, g, b], roughness, metallic], ...]
    }
    Returns {"table": [(...), ...], "wall": [(...), ...]} with tuple RGB values.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    result = {}
    for key in ("table", "wall"):
        result[key] = [
            (entry[0], tuple(entry[1]), float(entry[2]), float(entry[3]))
            for entry in raw.get(key, [])
        ]
    return result


# fmt: (name, diffuse_rgb, roughness, metallic)
TABLE_MATERIALS = [
    ("stainless_steel",   (0.75, 0.75, 0.78), 0.25, 0.90),
    ("black_phenolic",    (0.05, 0.05, 0.06), 0.40, 0.00),
    ("white_epoxy",       (0.92, 0.92, 0.90), 0.35, 0.00),
    ("light_grey_quartz", (0.65, 0.65, 0.63), 0.55, 0.00),
    ("dark_teal_resin",   (0.20, 0.35, 0.32), 0.45, 0.00),
    ("blue_grey_acrylic", (0.45, 0.50, 0.55), 0.30, 0.00),
    ("off_white_ceramic", (0.88, 0.85, 0.80), 0.15, 0.00),
    ("brushed_aluminum",  (0.80, 0.80, 0.82), 0.45, 0.85),
    ("dark_grey_granite", (0.30, 0.30, 0.32), 0.65, 0.00),
    ("beige_epoxy",       (0.75, 0.68, 0.55), 0.40, 0.00),
]

WALL_MATERIALS = [
    ("off_white_paint",  (0.90, 0.88, 0.83), 0.85, 0.00),
    ("light_blue_paint", (0.72, 0.80, 0.87), 0.82, 0.00),
    ("light_grey_paint", (0.75, 0.75, 0.75), 0.80, 0.00),
    ("warm_white_tile",  (0.93, 0.91, 0.87), 0.20, 0.00),
    ("concrete",         (0.60, 0.58, 0.56), 0.90, 0.00),
]


class EnvRandomizer:
    """Stage-level domain randomizer for lighting (C) and surface textures (D).

    Call apply() at task init and again at each in-process reset to re-sample.
    """

    _LOOKS_ROOT = "/World/Looks/EnvRand"

    def __init__(self, conditions: list, config: dict, seed: int = 0):
        """
        Args:
            conditions: 启用的条件列表，如 ["C"]、["D"] 或 ["C","D"]
            config: TOML [randomization] 段（dict），结构：
                config["lighting"]["light_prims"] → list[str]（可为空则自动发现）
                config["texture"]["table_prims"]  → list[str]
                config["texture"]["wall_prims"]   → list[str]
            seed: 组合种子（benchmark seed * 100000 + episode_id），保证跨 baseline 可复现
        """
        import omni.usd
        self._stage = omni.usd.get_context().get_stage()
        self._conditions = [c.upper() for c in conditions]
        self._rng = np.random.default_rng(seed)
        self._light_defaults: dict = {}
        self._mat_paths: dict = {"table": [], "wall": []}
        self._table_prims: list = []
        self._wall_prims: list = []

        if "C" in self._conditions:
            self._init_lighting(config.get("lighting", {}))
        if "D" in self._conditions:
            self._init_textures(config.get("texture", {}))

    def apply(self):
        """Re-sample all enabled conditions and write to stage. Safe to call multiple times."""
        if "C" in self._conditions:
            self._apply_lighting()
        if "D" in self._conditions:
            self._apply_textures()

    # ------------------------------------------------------------------ #
    #  Condition C — Lighting                                             #
    # ------------------------------------------------------------------ #

    def _init_lighting(self, lighting_cfg: dict):
        from pxr import UsdLux, Gf

        explicit_paths = lighting_cfg.get("light_prims", [])
        if explicit_paths:
            prims = [self._stage.GetPrimAtPath(p) for p in explicit_paths]
            prims = [p for p in prims if p and p.IsValid()]
        else:
            prims = [p for p in self._stage.Traverse() if UsdLux.LightAPI(p)]

        for prim in prims:
            light = UsdLux.LightAPI(prim)
            raw = light.GetIntensityAttr().Get()
            intensity = float(raw) if raw is not None else 1000.0
            self._light_defaults[str(prim.GetPath())] = {
                "prim": prim,
                "intensity": intensity,
                "rot": self._get_prim_rotateXYZ(prim),
            }
        logger.info(f"[EnvRandomizer-C] captured {len(self._light_defaults)} light(s)")

    @staticmethod
    def _get_prim_rotateXYZ(prim):
        """Return current rotateXYZ xformOp value, or Vec3f(0,0,0) if none exists."""
        from pxr import UsdGeom, Gf
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                val = op.Get()
                return Gf.Vec3f(val) if val is not None else Gf.Vec3f(0, 0, 0)
        return Gf.Vec3f(0, 0, 0)

    def _apply_lighting(self):
        kelvin = float(self._rng.uniform(3000.0, 7000.0))
        factor = float(self._rng.uniform(0.4, 1.6))
        delta_y = float(self._rng.uniform(-60.0, 60.0))
        delta_z = float(self._rng.uniform(-60.0, 60.0))
        self._set_lighting(kelvin, factor, delta_y, delta_z)

    def apply_lighting_preset(self, kelvin, factor, delta_y=0.0, delta_z=0.0):
        """按指定值施加光照（绕过随机采样），用于可视化/截图时确定性铺满扰动空间。"""
        self._set_lighting(float(kelvin), float(factor), float(delta_y), float(delta_z))

    def _set_lighting(self, kelvin, factor, delta_y, delta_z):
        from pxr import UsdLux, UsdGeom, Gf

        rgb = kelvin_to_rgb(kelvin)

        for info in self._light_defaults.values():
            prim = info["prim"]
            light = UsdLux.LightAPI(prim)
            light.GetEnableColorTemperatureAttr().Set(True)
            light.GetColorTemperatureAttr().Set(kelvin)
            light.GetColorAttr().Set(Gf.Vec3f(*rgb))
            light.GetIntensityAttr().Set(info["intensity"] * factor)

            new_rot = Gf.Vec3f(
                info["rot"][0],
                info["rot"][1] + delta_y,
                info["rot"][2] + delta_z,
            )
            xformable = UsdGeom.Xformable(prim)
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                    op.Set(new_rot)
                    break
            else:
                xformable.AddRotateXYZOp().Set(new_rot)

        logger.info(
            f"[EnvRandomizer-C] kelvin={kelvin:.0f}K  "
            f"x{factor:.2f}  rot_delta=({delta_y:.1f}deg, {delta_z:.1f}deg)"
        )

    # ------------------------------------------------------------------ #
    #  Condition D — Surface Textures  (implemented in next task)         #
    # ------------------------------------------------------------------ #

    def _init_textures(self, texture_cfg: dict):

        self._table_prims = texture_cfg.get("table_prims", [])
        self._wall_prims = texture_cfg.get("wall_prims", [])

        catalog_path = texture_cfg.get("catalog_json")
        if catalog_path:
            from benchmark.evaluation.env_randomizer import load_material_catalog
            catalog = load_material_catalog(catalog_path)
            table_mats = catalog.get("table", TABLE_MATERIALS)
            wall_mats = catalog.get("wall", WALL_MATERIALS)
        else:
            table_mats = TABLE_MATERIALS
            wall_mats = WALL_MATERIALS

        self._mat_paths["table"] = [
            self._create_omnipbr_material(
                f"{self._LOOKS_ROOT}/table_{i}",
                table_mats[i][1],
                table_mats[i][2],
                table_mats[i][3],
            )
            for i in range(len(table_mats))
        ]
        self._mat_paths["wall"] = [
            self._create_omnipbr_material(
                f"{self._LOOKS_ROOT}/wall_{i}",
                wall_mats[i][1],
                wall_mats[i][2],
                wall_mats[i][3],
            )
            for i in range(len(wall_mats))
        ]
        self._active_table_mats = table_mats
        self._active_wall_mats = wall_mats
        logger.info(
            f"[EnvRandomizer-D] pre-created "
            f"{len(self._mat_paths['table'])} table + "
            f"{len(self._mat_paths['wall'])} wall materials"
        )

    def _apply_textures(self):
        ti = int(self._rng.integers(0, len(self._mat_paths["table"])))
        wi = int(self._rng.integers(0, len(self._mat_paths["wall"])))
        self._bind_textures(ti, wi)

    def apply_texture_preset(self, table_idx, wall_idx):
        """绑定指定的台面/背景材质（绕过随机采样），用于可视化/截图。"""
        self._bind_textures(int(table_idx), int(wall_idx))

    def _bind_textures(self, ti, wi):
        from pxr import UsdShade

        table_mat = UsdShade.Material(
            self._stage.GetPrimAtPath(self._mat_paths["table"][ti])
        )
        for path in self._table_prims:
            prim = self._stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(table_mat)

        wall_mat = UsdShade.Material(
            self._stage.GetPrimAtPath(self._mat_paths["wall"][wi])
        )
        for path in self._wall_prims:
            prim = self._stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(wall_mat)

        logger.info(
            f"[EnvRandomizer-D] table={self._active_table_mats[ti][0]}  "
            f"wall={self._active_wall_mats[wi][0]}"
        )

    def _create_omnipbr_material(
        self, mat_path: str, diffuse: tuple, roughness: float, metallic: float
    ) -> str:
        """Create an OmniPBR MDL material prim and set diffuse/roughness/metallic."""
        import omni.kit.commands
        from pxr import UsdShade, Sdf, Gf

        omni.kit.commands.execute(
            "CreateMdlMaterialPrimCommand",
            mtl_url="OmniPBR.mdl",
            mtl_name="OmniPBR",
            mtl_path=mat_path,
        )
        shader_prim = self._stage.GetPrimAtPath(mat_path + "/Shader")
        if not shader_prim.IsValid():
            children = list(self._stage.GetPrimAtPath(mat_path).GetChildren())
            shader_prim = children[0] if children else None

        if shader_prim and shader_prim.IsValid():
            shader = UsdShade.Shader(shader_prim)
            shader.CreateInput(
                "diffuse_color_constant", Sdf.ValueTypeNames.Color3f
            ).Set(Gf.Vec3f(*diffuse))
            shader.CreateInput(
                "reflection_roughness_constant", Sdf.ValueTypeNames.Float
            ).Set(float(roughness))
            shader.CreateInput(
                "metallic_constant", Sdf.ValueTypeNames.Float
            ).Set(float(metallic))
        return mat_path
