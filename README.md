<div align="center">

# Labimus: A Simulation and Benchmark for Humanoid Dexterous Manipulation in Chemical Laboratories

[![arXiv](https://img.shields.io/badge/arXiv-2606.31037v3-b31b1b)](https://arxiv.org/abs/2606.31037v3)
[![Project Website](https://img.shields.io/badge/Project-Website-blue)](https://labimus.github.io/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

<img src="docs/assets/teaser.png" width="100%" alt="Labimus Overview" />

*10 lab workflows, 19 skills, 26/56-DoF dexterous control, and 100+ assets.*

</div>

## Project website

[labimus.github.io](https://labimus.github.io/)

## Overview

Labimus provides 9 atomic tasks, 3 continuous procedures (`01`, `06`, `08`), step detectors, and training and evaluation for ACT, DP, GR00T N1.7, π0.5, LingBot VLA2.0, and Fast-WAM.

## Quickstart

Train ACT on one H2 balance-door trajectory (task 101_A) and evaluate it for one episode. Download
trajectories and assets from [ModelScope](https://www.modelscope.cn/datasets/X-Humanoid/Labimus)
or [Hugging Face](https://huggingface.co/datasets/X-Humanoid/Labimus).

For the recorded training settings and the H3 task 106_D, follow the
[formal workflow](docs/formal-reproduction.md) with the released data.

### 1. Set up the environments

On Linux, install [uv](https://docs.astral.sh/uv/getting-started/installation/)
and run these commands from the repository root. Evaluation requires an
NVIDIA GPU and [Isaac Lab Arena](https://isaac-sim.github.io/IsaacLab-Arena/main/pages/quickstart/installation.html).

```bash
REPO="$PWD"
export LABIMUS_RUN_ROOT="${LABIMUS_RUN_ROOT:-$PWD/runs/101a-quickstart}"
export LABIMUS_DATA_ROOT="$LABIMUS_RUN_ROOT/data"
export LABIMUS_ASSETS_ROOT="$LABIMUS_RUN_ROOT/assets"
export LABIMUS_CKPT_ROOT="$LABIMUS_RUN_ROOT/checkpoints"
mkdir -p "$LABIMUS_RUN_ROOT" "$LABIMUS_CKPT_ROOT"

uv venv --python 3.12 "$LABIMUS_RUN_ROOT/lerobot"
TRAIN_PY="$LABIMUS_RUN_ROOT/lerobot/bin/python"
uv pip install --python "$TRAIN_PY" -e '.[lerobot,data-prep]'

ARENA_ROOT="$REPO/IsaacLab-Arena"
git clone https://github.com/isaac-sim/IsaacLab-Arena.git "$ARENA_ROOT"
git -C "$ARENA_ROOT" checkout 755fb6c736e96c576677c76f5452fb0bc1d7ed97
git -C "$ARENA_ROOT" submodule update --init --recursive
(cd "$ARENA_ROOT" && uv sync)

SIM_PY="$ARENA_ROOT/.venv/bin/python"
uv pip install --python "$SIM_PY" --no-deps --editable "$REPO"
SIM_SITE=$("$SIM_PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
TRAIN_SITE=$("$TRAIN_PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$TRAIN_SITE" > "$SIM_SITE/labimus-lerobot.pth"
```

Arena uses its upstream `uv.lock`. To reuse an environment, set
`TRAIN_PY` or `SIM_PY` before writing the path file. Evaluation uses
Arena's pinned PyTorch.

The quickstart uses LeRobot 0.4.3. ACT needs cached torchvision ResNet-18
weights or network access to fetch them.

### 2. Import and convert the trajectory

```bash
"$TRAIN_PY" scripts/download_assets.py --output "$LABIMUS_RUN_ROOT" \
  --component assets --verify-sha256 --extract
"$TRAIN_PY" scripts/download_assets.py --output "$LABIMUS_RUN_ROOT" \
  --component datasets --task 101_A --verify-sha256 --extract

WORK="$LABIMUS_RUN_ROOT"
NAME=example_101a_atomic_standalone
TASK=101a
HAND=h2
V3="$TRAIN_PY"
mkdir -p "$WORK/通过"
cp "$LABIMUS_DATA_ROOT/atomic_tasks/101_A-balance_door_opening/b101000_A-2026_10_21_10_27_51.hdf5" "$WORK/通过/"

"$TRAIN_PY" -m labimus.dataset.release_manifest freeze \
  --source "$WORK/通过" --output "$WORK/manifest.json" --dataset-id "$NAME" \
  --hand "$HAND" --task-name open-door-of-balance-with-right-arm \
  --scene-component 101_A-open_door_of_3cm_random_balance_with_right_arm \
  --instruction 'Open the balance door with the right hand.' \
  --acquisition-mode atomic_standalone \
  --image-decode legacy_cv2_payload_as_sensor_rgb --train 1 --val 0
"$TRAIN_PY" -m labimus.dataset.release_manifest snapshot \
  --manifest "$WORK/manifest.json" --destination "$WORK/$NAME"
"$TRAIN_PY" -m labimus.dataset.release_convert "$WORK/$NAME"
TRAIN="$WORK/$NAME/lerobot/train"
ID="tianyi2/${NAME}_train"
```

### 3. Train ACT and check inference

```bash
ACT_RUN="$LABIMUS_CKPT_ROOT/act"
LABIMUS_IMAGE_SIZE='[360,640]' "$TRAIN_PY" -m labimus.tools.lerobot_control_train \
  --dataset.repo_id="$ID" --dataset.root="$TRAIN" \
  --policy.type=act --policy.device=cpu --policy.use_amp=false \
  --policy.push_to_hub=false --output_dir="$ACT_RUN" --seed=1 \
  --steps=1 --batch_size=1 --num_workers=0 --save_freq=1 --log_freq=1 \
  --eval_freq=0 --wandb.enable=false
CHECKPOINT="$ACT_RUN/checkpoints/000001/pretrained_model"

"$TRAIN_PY" - "$ID" "$TRAIN" "$CHECKPOINT" <<'PY'
import sys
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from labimus.interfaces.observation import LabimusObservation, TaskContext
from labimus.policies.factory import create_policy

repo_id, root, checkpoint = sys.argv[1:]
frame = LeRobotDataset(repo_id, root=root)[0]
head = (frame["observation.images.head"] * 255).round().to(torch.uint8)
task = TaskContext(task_id="101a", instruction="Open the balance door with the right hand.")
policy = create_policy("act", model_path=checkpoint, device="cpu")
policy.reset(task)
action = policy.get_action(
    LabimusObservation(images={"head": head}, state=frame["observation.state"], task=task, timestamp=None)
).actions
assert action.shape == (26,) and torch.isfinite(action).all()
print("ACT inference returned 26 finite joint targets.")
PY
```

### 4. Evaluate the checkpoint

Accept the Isaac Sim EULA, then evaluate the checkpoint from step 3.
For other models, set `MODEL` and `POLICY_ARGS` using the table below.

```bash
MODEL=act
POLICY_ARGS=(--checkpoint "$CHECKPOINT")
OMNI_KIT_ACCEPT_EULA=YES "$SIM_PY" -m benchmark.scripts.eval_atomic \
  --task-profile 101a --policy "$MODEL" --assets-root "$LABIMUS_ASSETS_ROOT" \
  --output-dir "$WORK/eval/101a/$MODEL" "${POLICY_ARGS[@]}"
```

The results JSON records the episode score. One training update checks
the pipeline.

## Other policies

Install the [backend environment](docs/training-installation.md) for your
model. Use the [released data workflow](docs/formal-reproduction.md#download)
for formal training and the [shared evaluation command](docs/formal-reproduction.md#run-evaluation)
for all models.

| Policy | Prepare and train | Inference and 101_A evaluation arguments |
| --- | --- | --- |
| Diffusion Policy | Reuse `$TRAIN` and run the [DP command](docs/data-preparation.md#2-act--diffusion-policy). | `MODEL=dp`. Use `POLICY_ARGS=(--checkpoint "$WORK/diffusion/checkpoints/000001/pretrained_model")`. |
| GR00T N1.7 | [Export MP4 input and train](docs/data-preparation.md#3-gr00t--π05). | `MODEL=gr00t`. Serve `$WORK/gr00t-run` with [the inference launcher](docs/formal-reproduction.md#evaluate-your-checkpoint). Add the pinned Isaac-GR00T source to the simulator Python path. |
| π0.5 | [Export image input and train](docs/data-preparation.md#3-gr00t--π05). | `MODEL=pi05`. Serve `$WORK/pi05-run` with [the inference launcher](docs/formal-reproduction.md#evaluate-your-checkpoint). |
| LingBot VLA2.0 | [Prepare the robot mapping and normalization](docs/data-preparation.md#4-lingbot-vla20), then [train the formal configuration](docs/formal-reproduction.md#train). | `MODEL=lingbot`. Freeze and serve the local step-10000 checkpoint as described in [evaluation](docs/formal-reproduction.md#evaluate-your-checkpoint). |
| Fast-WAM | Follow the [formal workflow](docs/formal-reproduction.md#download) to prepare data, initialize ActionDiT, and train. | `MODEL=fastwam`. Serve the local step-30000 checkpoint using the [Fast-WAM serve template](docs/formal-reproduction.md#evaluate-your-checkpoint). Use the checkpoint SHA256 as `CHECKPOINT_ID`. |

The formal configurations retain the recorded experiment settings.
Trained weights stay local.

## Citation

```bibtex
@article{labimus2026,
  title={Labimus: A Simulation and Benchmark for Humanoid Dexterous Manipulation in Chemical Laboratories},
  author={Wu, Yuhan and Xia, Yan and Jin, Zhao and Li, Tao and Zhang, Yuheng and Zhao, Zhen and Ren, Pei and Jian, Rui and Cai, Huirong and Nie, Yanyu and Hu, Enwen and Wang, Haowen and Zhang, Wuyang and Li, Xiaobo and Zhang, Yanyong and Tang, Jian and Che, Zhengping},
  journal={arXiv preprint arXiv:2606.31037v3},
  url={https://arxiv.org/abs/2606.31037v3},
  year={2026}
}
```

## Acknowledgements

We thank [Extwin](https://www.extwin.com/) for providing digital twin services for Labimus.

## License

Code is released under the [Apache License 2.0](LICENSE). Dependencies, assets, datasets, and weights retain their upstream licenses.
