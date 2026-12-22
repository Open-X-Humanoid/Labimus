# Training installation

Start from the [README environments](../README.md#1-set-up-the-environments).
Keep the simulator's Arena environment separate from backend training
environments. All commands below run from the Labimus repository root.

## ACT and Diffusion Policy

Install LeRobot 0.4.3 from PyPI as shown in the README environment setup.

## GR00T and π0.5

Set `LABIMUS_ROOT` before invoking the formal launcher. Its backend paths
are shown below. Check out [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/51d4c89f72fda44cbf77285c6a8114b52676b8a1)
and [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)
at their pinned revisions. Keep an existing pinned checkout if available.

```bash
export LABIMUS_ROOT="$PWD"
export GROOT_SOURCE="$PWD/IsaacLab-Arena/submodules/Isaac-GR00T"
export OPENPI_SOURCE="$LABIMUS_ROOT/models/openpi-official"
export GR_PY="$LABIMUS_ROOT/envs/gr00t-n17/bin/python"
export OPENPI="$LABIMUS_ROOT/envs/openpi-pi05/bin/python"

# GR00T environment
if [ ! -e "$GROOT_SOURCE/.git" ]; then
  mkdir -p "$(dirname "$GROOT_SOURCE")"
  git clone https://github.com/NVIDIA/Isaac-GR00T.git "$GROOT_SOURCE"
fi
git -C "$GROOT_SOURCE" checkout 51d4c89f72fda44cbf77285c6a8114b52676b8a1
UV_PROJECT_ENVIRONMENT="$LABIMUS_ROOT/envs/gr00t-n17" uv sync --project "$GROOT_SOURCE" --python 3.12
uv pip install --python "$GR_PY" -e '.[data-prep]'

# OpenPI environment
if [ ! -e "$OPENPI_SOURCE/.git" ]; then
  mkdir -p "$(dirname "$OPENPI_SOURCE")"
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi.git "$OPENPI_SOURCE"
fi
GIT_LFS_SKIP_SMUDGE=1 git -C "$OPENPI_SOURCE" checkout 215abfb217dbac7d5f1273282331b9b1866c0479
GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT="$LABIMUS_ROOT/envs/openpi-pi05" \
  uv sync --project "$OPENPI_SOURCE" --python 3.11
uv pip install --python "$OPENPI" -e '.[data-prep]'
```

| Policy | Model assets and runtime dependencies |
| --- | --- |
| GR00T | Export `GROOT_BASE` to the local GR00T-N1.7-3B model and `LABIMUS_COSMOS_LOCAL_DIR` to Cosmos-Reason2-2B. The formal training command selects the H2 or H3 modality file. The video loader needs TorchCodec with compatible FFmpeg shared libraries. The simulator needs the pinned GR00T client source on `PYTHONPATH` and the ZeroMQ client dependency in its environment. |
| π0.5 | Export `OPENPI_BASE` to the upstream π0.5 `params` directory. Install the PaliGemma tokenizer under `$LABIMUS_ROOT/models/openpi-assets` and export `OPENPI_DATA_HOME` to that location for serving. `OPENPI_ASSETS` points to the prepared Labimus normalization assets, as shown in [data preparation](data-preparation.md#3-gr00t--π05). |

## LingBot VLA2.0

Use a Python 3.12 environment with the
[pinned LingBot source](https://github.com/Robbyant/lingbot-vla-v2/tree/be969b8fd117fb70550c5d4bf4bc328211b5b1b6).
The formal command uses four GPUs.

```bash
export LINGBOT_SOURCE="$REPO/lingbot-vla-v2"
export LINGBOT_PY="$LABIMUS_RUN_ROOT/lingbot-env/bin/python"
if [ ! -e "$LINGBOT_SOURCE/.git" ]; then
  git clone https://github.com/Robbyant/lingbot-vla-v2.git "$LINGBOT_SOURCE"
fi
git -C "$LINGBOT_SOURCE" checkout be969b8fd117fb70550c5d4bf4bc328211b5b1b6
uv venv --python 3.12 "$LABIMUS_RUN_ROOT/lingbot-env"
uv pip install --python "$LINGBOT_PY" -r "$LINGBOT_SOURCE/requirements.txt"
uv pip install --python "$LINGBOT_PY" -e '.[data-prep]' tensorboard
```

Export the paths used by the formal template:

| Variable | Local asset |
| --- | --- |
| `LINGBOT_BASE` | LingBot base weights |
| `LINGBOT_TOKENIZER` | Qwen3-VL-4B tokenizer |
| `LINGBOT_MOGE` | MoGe model weights |
| `LINGBOT_DEPTH` | Depth model weights |
| `LINGBOT_DINO_CHECKPOINT`, `LINGBOT_DINO_CONFIG` | DINO video teacher checkpoint and config |

For H3, also export `LINGBOT_VLA_ROOT="$LINGBOT_SOURCE"` and
`LINGBOT_BASE_MODEL="$LINGBOT_BASE"`. The training adapter uses these
paths for the pinned H3 initialization.

## Fast-WAM

Use Python 3.12 and the [pinned FastWAM checkout](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4).
The formal launcher uses four GPUs.

```bash
export WAM_SOURCE="$REPO/FastWAM"
export WAM="$LABIMUS_RUN_ROOT/fastwam-env/bin/python"
if [ ! -e "$WAM_SOURCE/.git" ]; then
  git clone https://github.com/yuantianyuan01/FastWAM.git "$WAM_SOURCE"
fi
git -C "$WAM_SOURCE" checkout 7faa71108368fbb3b6885649f112af607427a2d4
uv venv --python 3.12 "$LABIMUS_RUN_ROOT/fastwam-env"
uv pip install --python "$WAM" --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
uv pip install --python "$WAM" -e "$WAM_SOURCE" -e '.[fastwam]'
```

Set the local Wan model root and the directory containing the model shards:

```bash
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/model-root
export WAM_VIDEO_WEIGHTS="$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B"
test -s "$WAM_VIDEO_WEIGHTS/diffusion_pytorch_model.safetensors.index.json"
```

Keep the Wan2.2-TI2V-5B model and VAE in that model tree. The
[formal conversion commands](formal-reproduction.md#convert) generate the
ActionDiT initialization and the task's text cache.

Use the [formal workflow](formal-reproduction.md) to connect the converted
data, local training output and inference service.
