"""Read local LeRobot configs, including exports missing the type tag."""
import json
from pathlib import Path

import draccus

from labimus.training.checkpoint_manifest import validate_manifest


def load_local_config(model_path, config_class, expected_type):
    model_path = Path(model_path)
    manifest_path = model_path / "labimus_manifest.json"
    if manifest_path.exists():
        manifest = validate_manifest(model_path)
        if manifest["model_family"] != expected_type:
            raise ValueError(
                f"Expected {expected_type} checkpoint manifest, got {manifest['model_family']}"
            )
    path = model_path / "config.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    policy_type = data.pop("type", expected_type)
    if policy_type != expected_type:
        raise ValueError(f"Expected {expected_type} checkpoint, got {policy_type}")
    return draccus.decode(config_class, data)
