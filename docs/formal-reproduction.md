# Training and evaluation on released data

## Download

```bash
TASK=101a  # Set 108long for bimanual handover.
MODEL=act
WORK=$(mktemp -d)
export LABIMUS_DATA_ROOT="${LABIMUS_DATA_ROOT:-$LABIMUS_RUN_ROOT/data}"
TASK_FILTER=$("$TRAIN_PY" -c 'import json,sys; print(json.load(open("training/formal/release_tasks.json"))[sys.argv[1]]["download_task"])' "$TASK")
"$TRAIN_PY" scripts/download_assets.py --output "$LABIMUS_RUN_ROOT" \
  --component assets --verify-sha256 --extract
"$TRAIN_PY" scripts/download_assets.py --output "$LABIMUS_RUN_ROOT" \
  --component datasets --task "$TASK_FILTER" --verify-sha256 --extract
```

## Convert

```bash
case "$TASK" in
  101long|106long|108long) SUBSET=continuous_procedures ;;
  *) SUBSET=atomic_tasks ;;
esac
RAW_SOURCE="$LABIMUS_DATA_ROOT/$SUBSET/$TASK_FILTER"
QC_SOURCE="$WORK/通过"
# One episode checks the pipeline. Set TRAIN_COUNT to select more complete
# episodes from the release before starting formal training.
TRAIN_COUNT=${TRAIN_COUNT:-1}
# Set IMAGE_DECODE to the decoder for this release and task.
IMAGE_DECODE=${IMAGE_DECODE:-legacy_cv2_payload_as_sensor_rgb}
"$TRAIN_PY" - "$TASK" "$RAW_SOURCE" "$QC_SOURCE" "$TRAIN_COUNT" <<'PYTHON'
import shutil
import sys
from pathlib import Path

from labimus.dataset.assemble_release_workflow import STAGES, group_segments

task, source, target, count = sys.argv[1:]
source, target, count = Path(source), Path(target), int(count)
if task in STAGES:
    episodes = list(group_segments(source, task).values())
else:
    episodes = [[path] for path in sorted(source.glob("*.hdf5"))]
if len(episodes) < count:
    raise SystemExit(f"Expected {count} episodes in {source}")
target.mkdir()
for episode in episodes[:count]:
    for path in episode:
        shutil.copyfile(path, target / path.name)
PYTHON
ASSEMBLY_ARGS=()
case "$TASK" in
  101long|106long) ASSEMBLY_ARGS=(--assemble-workflow) ;;
esac
RELEASE=$("$TRAIN_PY" -m scripts.prepare_training_task --task "$TASK" \
  --source "$QC_SOURCE" --work "$WORK" --train "$TRAIN_COUNT" --image-decode "$IMAGE_DECODE" \
  "${ASSEMBLY_ARGS[@]}")
"$TRAIN_PY" -m labimus.dataset.release_convert "$RELEASE"
NAME=$(basename "$RELEASE")
HAND=$("$TRAIN_PY" -c 'import json,sys; print(json.load(open("training/formal/release_tasks.json"))[sys.argv[1]]["hand"])' "$TASK")
TRAIN="$RELEASE/lerobot/train"
export LEROBOT_REPO_ID="tianyi2/${NAME}_train"

case "$MODEL" in
  act|dp)
    export DATASET="$TRAIN" ;;
  gr00t)
    "$TRAIN_PY" -m labimus.dataset.export_h2_policy_formats --root "$WORK" --name "$NAME"
    export DATASET="$RELEASE/gr00t/${NAME}_train" ;;
  pi05)
    "$TRAIN_PY" -m labimus.dataset.export_h2_policy_formats --root "$WORK" --name "$NAME"
    "$OPENPI" -m labimus.dataset.convert_openpi_images --root "$WORK" --name "$NAME"
    export DATASET="$RELEASE/openpi-image/${NAME}_train"
    export OPENPI_ASSETS="$WORK/assets"
    STATS="$OPENPI_ASSETS/pi05_tianyi2_101_a/${NAME}_train"
    mkdir -p "$STATS"
    cp "$RELEASE/openpi/assets/${NAME}_train/norm_stats.json" "$STATS/" ;;
  lingbot)
    "$TRAIN_PY" -m labimus.dataset.prepare_lingbot --source "$TRAIN" \
      --output "$WORK/lingbot" --template "training/formal/$TASK/lingbot.yaml"
    export DATASET="$WORK/lingbot/train"
    export LINGBOT_ROBOT_CONFIGS="$WORK/lingbot/robot_configs"
    export LINGBOT_NORM_STATS="$WORK/lingbot/norm_stats.json" ;;
  fastwam)
    export DATASET="$WORK/fastwam"
    export WAM_TEXT_CACHE="$WORK/fastwam-text-cache"
    "$WAM" training/fastwam/prepare.py --task "$TASK" --allow-subset \
      --source "$RELEASE" --output "$DATASET"
    "$WAM" training/fastwam/precompute_text.py --dataset "$DATASET" \
      --model-dir "$DIFFSYNTH_MODEL_BASE_PATH" --output "$WAM_TEXT_CACHE"
    : "${WAM_VIDEO_WEIGHTS:?Set the Wan directory containing diffusion_pytorch_model.safetensors.index.json}"
    export WAM_ACTION_DIT="$WORK/ActionDiT_linear_interp.pt"
    "$WAM" training/fastwam/preprocess_action_stream.py \
      --backend "$WAM_SOURCE" --wan "$WAM_VIDEO_WEIGHTS" \
      --config training/fastwam/model_preprocess.yaml --output "$WAM_ACTION_DIT" ;;
esac
```

## Train

```bash
export RUN_DIR="$LABIMUS_CKPT_ROOT/$TASK-$MODEL"
mkdir -p "$LABIMUS_CKPT_ROOT"
TEMPLATE="training/formal/$TASK/$MODEL.yaml"
if [ "$MODEL" = gr00t ]; then
  case "$HAND" in
    h2) export GROOT_MODALITY="$REPO/IsaacLab-Arena/isaaclab_arena_gr00t/embodiments/tianyi2/modality_config.py" ;;
    h3) export GROOT_MODALITY="$REPO/labimus/training/gr00t_tianyi2_modality.py" ;;
  esac
fi
if [ "$TASK/$MODEL" = 106d/pi05 ]; then TEMPLATE=training/formal/106d/pi05.json; fi
CONFIG="$RUN_DIR.yaml"
"$TRAIN_PY" scripts/render_formal_config.py "$TEMPLATE" "$CONFIG"

case "$MODEL:$HAND" in
  lingbot:h2)
    (CONFIG=$(realpath "$CONFIG") && cd "$LINGBOT_SOURCE" && "$LINGBOT_PY" \
      -m torch.distributed.run --standalone --nproc-per-node=4 \
      tasks/vla/train_lingbotvla.py "$CONFIG" --train.enable_resume false) ;;
  lingbot:h3)
    LINGBOT_VLA_ROOT="$LINGBOT_SOURCE" LINGBOT_BASE_MODEL="$LINGBOT_BASE" \
      "$LINGBOT_PY" -m torch.distributed.run --standalone --nproc-per-node=4 \
      training/lingbot/train_h3.py "$CONFIG" ;;
  fastwam:*)
    "$WAM" -m accelerate.commands.launch \
      --config_file "$WAM_SOURCE/scripts/accelerate_configs/accelerate_zero2_ds.yaml" \
      --num_processes 4 training/fastwam/train.py --config "$CONFIG" ;;
  *) "$TRAIN_PY" -m labimus.tools.train --config "$CONFIG" ;;
esac
```

## Evaluate your checkpoint

```bash
case "$MODEL" in
  gr00t)
    export PYTHONPATH="$GROOT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
    uv pip install --python "$SIM_PY" --no-deps msgpack msgpack-numpy pyzmq ;;
  pi05|lingbot)
    uv pip install --python "$SIM_PY" --no-deps msgpack 'websockets>=12' ;;
esac

case "$MODEL" in
  act|dp)
    CHECKPOINT="$RUN_DIR/checkpoints/100000/pretrained_model" ;;
  gr00t)
    PORT=5555
    "$GR_PY" -m labimus.tools.serve_verified --policy gr00t --run "$RUN_DIR" \
      --port "$PORT" --backbone-path "$LABIMUS_COSMOS_LOCAL_DIR" ;;
  pi05)
    PORT=8000
    "$OPENPI" -m labimus.tools.serve_verified --policy pi05 --run "$RUN_DIR" --port "$PORT" ;;
  lingbot)
    PORT=18200
    RECEIPT="$RUN_DIR/serve-receipt.json"
    HF_CHECKPOINT="$RUN_DIR/checkpoints/global_step_10000/hf_ckpt"
    if [ ! -d "$HF_CHECKPOINT" ]; then
      "$LINGBOT_PY" scripts/export_lingbot_hf.py --source "$LINGBOT_SOURCE" --run "$RUN_DIR"
    fi
    CHECKPOINT_ID=$("$LINGBOT_PY" -m labimus.tools.serve_lingbot_labimus --freeze \
      --receipt "$RECEIPT" --checkpoint "$HF_CHECKPOINT" \
      --source "$LINGBOT_SOURCE" --robot "$LINGBOT_ROBOT_CONFIGS/tianyi2_$HAND.yaml" \
      --norm "$LINGBOT_NORM_STATS" --hand "$HAND" --task "$TASK")
    printf 'CHECKPOINT_ID=%s\n' "$CHECKPOINT_ID"
    "$LINGBOT_PY" -m labimus.tools.serve_lingbot_labimus --receipt "$RECEIPT" \
      --hand "$HAND" --task "$TASK" --port "$PORT" ;;
  fastwam)
    PORT=19060
    export DATASET="$WORK/fastwam"
    export CHECKPOINT="$RUN_DIR/checkpoints/weights/step_030000.pt"
    export WAM_MODEL_ROOT="$DIFFSYNTH_MODEL_BASE_PATH"
    export WAM_TRAIN_STATS="$DATASET/train_stats.json"
    export WAM_TEXT_CACHE="$WORK/fastwam-text-cache"
    # Keep the prepared dataset directory and the text cache alongside the checkpoint.
    for file in "$CHECKPOINT" "$DATASET/DATA_ACCEPTANCE.json" "$DATASET/train/index.json" "$WAM_TRAIN_STATS"; do
      test -s "$file" || exit 1
    done
    test -d "$WAM_TEXT_CACHE" || exit 1
    CHECKPOINT_ID=$(sha256sum "$CHECKPOINT" | cut -d' ' -f1)
    SERVE_CONFIG="$RUN_DIR/serve.yaml"
    "$TRAIN_PY" scripts/render_formal_config.py "training/formal/$TASK/fastwam-serve.yaml" "$SERVE_CONFIG"
    printf 'CHECKPOINT_ID=%s\n' "$CHECKPOINT_ID"
    "$WAM" -m labimus.policies.fastwam.local_server --config "$SERVE_CONFIG" \
      --sha256 "$CHECKPOINT_ID" --port "$PORT" ;;
esac
```

### Run evaluation

For remote policies, set `CHECKPOINT_ID='paste the value here'` in the
evaluation terminal before running the command below. The command passes
that value to `--remote_checkpoint_id`.

- **GR00T and π0.5**: Copy the value of `labimus_checkpoint.checkpoint_id`
  from the inference server's startup JSON.
- **LingBot and Fast-WAM**: Copy the value from the `CHECKPOINT_ID=...` line
  printed in the server terminal before startup.
- **ACT and DP**: Set `CHECKPOINT` to the checkpoint path.

```bash
# For a remote policy, start a second shell in the repository root.
# Set TASK and MODEL to the values used for training, and set PORT and
# CHECKPOINT_ID to the values from the inference service.
# Set SIM_PY to the Arena interpreter, LABIMUS_ASSETS_ROOT to the extracted
# assets directory, and RUN_DIR to the training output directory.
: "${TASK:?Set the trained task}" "${MODEL:?Set the trained model}"
: "${SIM_PY:?Set the Arena interpreter}" "${LABIMUS_ASSETS_ROOT:?Set the asset directory}"
: "${RUN_DIR:?Set the training output directory}"
case "$MODEL" in
  act|dp) POLICY_ARGS=(--checkpoint "$CHECKPOINT") ;;
  *) POLICY_ARGS=(--remote_port "${PORT:?Set the inference port}" --remote_checkpoint_id "${CHECKPOINT_ID:?Set the serving checkpoint ID}") ;;
esac

if [ "$MODEL" = gr00t ]; then
  export PYTHONPATH="${GROOT_SOURCE:-$PWD/IsaacLab-Arena/submodules/Isaac-GR00T}${PYTHONPATH:+:$PYTHONPATH}"
fi

OMNI_KIT_ACCEPT_EULA=YES "$SIM_PY" -m benchmark.scripts.eval_atomic \
  --task-profile "$TASK" --policy "$MODEL" --assets-root "$LABIMUS_ASSETS_ROOT" \
  --output-dir "$RUN_DIR/eval/$TASK/$MODEL" "${POLICY_ARGS[@]}"
```
