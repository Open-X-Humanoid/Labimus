"""Render a formal configuration using path variables from the environment."""

import argparse
import json
import os
from pathlib import Path
import re

import yaml


PLACEHOLDER = re.compile(r"\$\{([A-Z_][A-Z_0-9]*)\}")


def resolve_paths(value):
    if isinstance(value, dict):
        return {key: resolve_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_paths(item) for item in value]
    if not isinstance(value, str):
        return value

    def lookup(match):
        name = match[1]
        if not os.environ.get(name):
            raise ValueError(f"Set {name} before rendering this configuration")
        return os.environ[name]

    return PLACEHOLDER.sub(lookup, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        template = args.template.read_text(encoding="utf-8")
        load = json.loads if args.template.suffix == ".json" else yaml.safe_load
        config = resolve_paths(load(template))
        with args.output.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
