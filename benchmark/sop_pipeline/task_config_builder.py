"""Build task_config.toml and protocol_config.toml from LLM-generated specs.

Binds prim paths from prim_library.json into protocol steps via object_id,
and writes ready-to-use TOML files under common/task_config/ and common/protocol_config/.
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PRIM_LIBRARY_PATH = Path(__file__).parent / "prim_library.json"

_TASK_CONFIG_DIR = Path(__file__).parent.parent / "configs" / "task"
_PROTOCOL_CONFIG_DIR = Path(__file__).parent.parent / "configs" / "protocol"

# Fume-hood USD used by all lab_task_01~05 standard conditions
_DEFAULT_USD_PATH = "./benchmark/assets/usds/envs/Collected_lab_101_0"

_ROBOT_DEFAULTS = {
    "init_position": [-0.83, 0.0, 0.0],
    "l_arm_home_pose": [0.258, 1.0, 0.155, -1.724, -0.084, -0.611, -0.071],
    "r_arm_home_pose": [0.258, -1.0, -0.155, -1.724, 0.084, -0.611, 0.071],
    "l_arm_init_pose": [1.813, 0.225, -0.129, -1.824, -0.155, -0.403, -0.237],
    "r_arm_init_pose": [1.813, -0.225, 0.129, -1.824, 0.155, -0.403, 0.237],
}

_RANDOMIZATION_DEFAULTS = {
    "conditions": [],
    "lighting": {
        "light_prims": [
            "/generated_scene/background/light/RectLight",
            "/generated_scene/background/light/RectLight_01",
            "/generated_scene/background/light/RectLight_02",
            "/generated_scene/background/light/RectLight_03",
        ]
    },
    "texture": {
        "table_prims": [
            "/generated_scene/table/fume_hood_001_T1/E_body_1/E_tabletop_9/P_3fba6799cd493320",
        ],
        "wall_prims": [
            "/generated_scene/table/fume_hood_001_T1/E_body_1/E_door004_38/E_Group_39/P_5aff3dbfa7708829",
            "/generated_scene/table/fume_hood_001_T1/E_body_1/E_door003_34/E_Group_35/P_ba0231afef3cec29",
            "/generated_scene/table/fume_hood_001_T1/E_body_1/E_door001_31/E_Group_32/P_269188163480c29",
            "/generated_scene/table/fume_hood_001_T1/E_body_1/E_door002_42/E_Group_43/P_f580eff9cf33ec29",
            "/generated_scene/table/fume_hood_001_T1/E_body_1/E_door005_30/P_25947cd75ba2fc29",
        ],
    },
}


class TaskConfigBuilder:
    """Bind prim paths and write task + protocol config TOML files."""

    def __init__(self, prim_library_path: Optional[Path] = None):
        path = prim_library_path or _PRIM_LIBRARY_PATH
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        # Strip comment key
        self._prim_lib: Dict[str, str] = {k: v for k, v in raw.items() if not k.startswith("_")}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        task_name: str,
        protocol_config: Dict[str, Any],
        usd_path: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Return (task_config_dict, bound_protocol_config_dict).

        protocol_config: the dict returned by LLMProtocolGenerator.generate()
        usd_path: override for the environment USD; defaults to fume-hood scene
        """
        bound_protocol = self._bind_prims(protocol_config)
        task_cfg = self._build_task_config(task_name, bound_protocol, usd_path)
        return task_cfg, bound_protocol

    def save(
        self,
        task_name: str,
        task_config: Dict[str, Any],
        protocol_config: Dict[str, Any],
    ) -> Tuple[Path, Path]:
        """Write TOML files and return (task_config_path, protocol_config_path)."""
        _TASK_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        _PROTOCOL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

        task_path = _TASK_CONFIG_DIR / f"cfg_{task_name}.toml"
        proto_path = _PROTOCOL_CONFIG_DIR / f"cfg_{task_name}.toml"

        task_path.write_text(_dict_to_toml(task_config), encoding="utf-8")
        proto_path.write_text(_dict_to_toml(protocol_config), encoding="utf-8")

        return task_path, proto_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bind_prims(self, protocol_config: Dict[str, Any]) -> Dict[str, Any]:
        """Fill check_prim from object_id and normalize step weights to sum = 1.0."""
        import copy
        cfg = copy.deepcopy(protocol_config)
        steps = cfg.get("protocol", {}).get("steps", [])
        for step in steps:
            obj_id = step.get("object_id", "")
            if obj_id and not step.get("check_prim"):
                step["check_prim"] = self._prim_lib.get(obj_id, "")
        total = sum(s.get("weight", 0.0) for s in steps)
        if steps and abs(total - 1.0) > 1e-6:
            for step in steps:
                step["weight"] = round(step.get("weight", 0.0) / total, 6)
        return cfg

    def _build_task_config(
        self,
        task_name: str,
        protocol_config: Dict[str, Any],
        usd_path: Optional[str],
    ) -> Dict[str, Any]:
        proto = protocol_config.get("protocol", {})
        description = proto.get("description") or proto.get("task_name", task_name)

        cfg: Dict[str, Any] = {
            "environment": {
                "usd_path_standard": usd_path or _DEFAULT_USD_PATH,
                "usd_path_spatial": usd_path or _DEFAULT_USD_PATH,
            },
            "robot": dict(_ROBOT_DEFAULTS),
            "isaac_config": {"headless": False},
            "task": {"description": description},
            "randomization": dict(_RANDOMIZATION_DEFAULTS),
        }

        # Expose per-step prim paths as flat task keys for quick access
        for step in proto.get("steps", []):
            prim = step.get("check_prim", "")
            if prim:
                key = f"{step['name']}_prim"
                cfg["task"][key] = prim

        return cfg


# ---------------------------------------------------------------------------
# Minimal TOML serializer (no external deps; handles str/int/float/bool/list/dict)
# ---------------------------------------------------------------------------

def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        inner = ", ".join(_toml_value(i) for i in v)
        return f"[{inner}]"
    raise TypeError(f"Unsupported TOML type: {type(v)}")


def _emit_toml(data: Dict[str, Any], prefix: str):
    """Yield TOML lines for *data*, which lives under the section *prefix*."""
    scalars, sub_tables, array_tables = [], [], []
    for k, v in data.items():
        if isinstance(v, dict):
            sub_tables.append((k, v))
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            array_tables.append((k, v))
        else:
            scalars.append(f"{k} = {_toml_value(v)}")
    yield from scalars
    for k, sub in sub_tables:
        full = f"{prefix}.{k}" if prefix else k
        yield ""
        yield f"[{full}]"
        yield from _emit_toml(sub, full)
    for k, items in array_tables:
        full = f"{prefix}.{k}" if prefix else k
        for item in items:
            yield ""
            yield f"[[{full}]]"
            yield from _emit_toml(item, full)


def _dict_to_toml(data: Dict[str, Any]) -> str:
    """Serialize a nested dict to a valid TOML string (no external deps)."""
    return "\n".join(_emit_toml(data, prefix="")).strip()
