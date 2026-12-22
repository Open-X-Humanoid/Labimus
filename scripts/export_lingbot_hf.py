"""Export a final LingBot DCP using its original saved model configuration."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


PINNED_REVISION = "be969b8fd117fb70550c5d4bf4bc328211b5b1b6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    source, run = args.source.resolve(), args.run.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != PINNED_REVISION:
        parser.error(f"Use LingBot revision {PINNED_REVISION}")
    checkpoint = run / "checkpoints/global_step_10000"
    assets = run / "model_assets"
    output = checkpoint / "hf_ckpt"
    if output.exists() or output.is_symlink():
        parser.error(f"HF output already exists: {output}")
    if not (checkpoint / "model/.metadata").is_file():
        parser.error("Final DCP model metadata is missing")
    if not (assets / "config.json").is_file() or not (run / "lingbotvla_cli.yaml").is_file():
        parser.error("Keep the original model_assets and lingbotvla_cli.yaml with the run")
    sys.path.insert(0, str(source))
    import torch
    import yaml
    from lingbotvla.checkpoint import ckpt_to_state_dict
    from lingbotvla.models import save_model_weights

    train = yaml.safe_load((run / "lingbotvla_cli.yaml").read_text())["train"]
    dtype = torch.float32 if train.get("enable_fp32") else torch.bfloat16
    with TemporaryDirectory(dir=checkpoint) as temporary:
        staged = Path(temporary) / "hf_ckpt"
        shutil.copytree(assets, staged)
        weights = ckpt_to_state_dict(str(checkpoint), str(run), ckpt_manager="dcp", ema=False)
        save_model_weights(staged, weights, save_dtype=dtype)
        index = json.loads((staged / "model.safetensors.index.json").read_text())
        shards = {p.name for p in staged.glob("*.safetensors")}
        if not shards or shards != set(index["weight_map"].values()):
            raise ValueError("HF index and weight shards differ")
        staged.rename(output)
    print(output)


if __name__ == "__main__":
    main()
