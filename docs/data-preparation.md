# Training commands

## Data Preparation

If you already followed the [README quickstart](../README.md#quickstart),
reuse its `REPO`, `WORK`, `NAME`, `TASK`, `HAND`, `V3`, `TRAIN`, and `ID`
values and continue to the selected model.

Use [ModelScope](https://www.modelscope.cn/datasets/X-Humanoid/Labimus)
or [Hugging Face](https://huggingface.co/datasets/X-Humanoid/Labimus)
to get the released trajectories. Follow the [README conversion commands](../README.md#2-import-and-convert-the-trajectory)
for the one-trajectory check, or the [formal data workflow](formal-reproduction.md#download)
for training with the recorded settings. For H3, use the task arguments
below in the same conversion commands.

For **106_D (H3)**, use the 106_D archive and replace the task arguments above:

| Argument | Value |
| --- | --- |
| `NAME`, `HAND`, `TASK` | `example_106d_atomic_standalone`, `h3`, `106d` |
| Archive member | `106_D-pipette_return/b106000_D-2026_10_22_19_09_49.hdf5` |
| `--task-name`, `--atomic-task` | `pipette_liquid_transfer_task`, `106-D` |
| `--scene-component` | `106_D-pipette_liquid_transfer_task` |
| `--instruction` | Use the 106_D entry below. |

### Task Instructions

Pass the matching English text to `--instruction`. Use the corresponding
data preparation pipeline for continuous procedures.

| Task | Instruction |
| --- | --- |
| 101_A | Open the balance door with the right hand. |
| 101_B | Place the weighing boat at the center of the balance with the right hand. |
| 101_D | Press the balance tare button with the right hand. |
| 103_A | Grasp and lift the funnel with the right hand. |
| 106_A | Grasp the pipette gun. |
| 106_B | While holding the pipette, insert its tip into the reagent bottle and aspirate by pressing and releasing the plunger. |
| 106_D | Place the held pipette back onto its stand, release it, and withdraw both hands. |
| 108_A | Grasp the round-bottom flask with the left hand. |
| 109 | Turn the heating stirrer's knob to 300 rpm, then press the start button. |
| 101 (continuous) | Open the balance door, place the weighing boat at the balance's center, close the door, tare the balance, and reopen the door. |
| 106 (continuous) | Grasp the pipette gun, aspirate a metered dose from the reagent bottle, dispense it into the flask through the funnel, then place the pipette back on its stand. |
| 108 (continuous) | Grasp the round-bottom flask with the left hand, hand it off to the right hand in mid-air, then place it down. |

## 2. ACT / Diffusion Policy

Use the [README ACT command](../README.md#3-train-act-and-check-inference) for ACT.

```bash
# Diffusion Policy
LABIMUS_IMAGE_SIZE='[360,640]' "$V3" -m labimus.tools.lerobot_control_train \
  --config_path=training/examples/dp_101a.json \
  --dataset.repo_id="$ID" --dataset.root="$TRAIN" --output_dir="$WORK/diffusion"
```

## 3. GR00T / π0.5

Run the shared video export for either backend.

```bash
"$V3" -m labimus.dataset.export_h2_policy_formats --root "$WORK" --name "$NAME"
```

Set `LABIMUS_ROOT` to the directory containing `envs/gr00t-n17`,
`envs/openpi-pi05`, and `models/openpi-official`. Place the pinned GR00T
checkout at `IsaacLab-Arena/submodules/Isaac-GR00T`. Export `LABIMUS_ROOT`
so the launcher can read it. Before training GR00T, export
`LABIMUS_COSMOS_LOCAL_DIR` pointing to the local Cosmos-Reason2-2B directory.

**GR00T**

```bash
cat > "$WORK/gr00t.yaml" <<EOF
policy: gr00t
profile: formal
tuning_mode: action_head
precision: native_bf16
hand: $HAND
dataset: $WORK/$NAME/gr00t/${NAME}_train
base_model: /path/to/GR00T-N1.7-3B
modality_config: $REPO/labimus/training/gr00t_tianyi2_modality.py
output: $WORK/gr00t-run
steps: 1
save_steps: 1
log_steps: 1
EOF
"$V3" -m labimus.tools.train --config "$WORK/gr00t.yaml"
```

**π0.5**

```bash
"$OPENPI" -m labimus.dataset.convert_openpi_images --root "$WORK" --name "$NAME"
STATS="$WORK/assets/pi05_tianyi2_101_a/${NAME}_train"
mkdir -p "$STATS"
cp "$WORK/$NAME/openpi/assets/${NAME}_train/norm_stats.json" "$STATS/"
cat > "$WORK/pi05.yaml" <<EOF
policy: pi05
profile: formal
tuning_mode: dual_lora
precision: native_bf16
hand: $HAND
dataset: $WORK/$NAME/openpi-image/${NAME}_train
assets_dir: $WORK/assets
base_params: /path/to/pi05_base/params
output: $WORK/pi05-run
steps: 1
log_steps: 1
warmup_steps: 0
save_steps: 1
EOF
"$V3" -m labimus.tools.train --config "$WORK/pi05.yaml"
```

## 4. LingBot VLA2.0

```bash
"$V3" -m labimus.dataset.prepare_lingbot --source "$TRAIN" \
  --output "$WORK/lingbot" --template "$REPO/training/formal/$TASK/lingbot.yaml"
```

The command writes `$WORK/lingbot/train.yaml`, `robot_configs/` and
`norm_stats.json`. Set `DATASET=$WORK/lingbot/train`,
`LINGBOT_ROBOT_CONFIGS=$WORK/lingbot/robot_configs` and
`LINGBOT_NORM_STATS=$WORK/lingbot/norm_stats.json` for the
[formal training and inference commands](formal-reproduction.md#train).

## 5. Fast-WAM

```bash
"$WAM" training/fastwam/prepare.py --task "$TASK" --allow-subset \
  --source "$WORK/$NAME" --output "$WORK/fastwam"
"$WAM" training/fastwam/precompute_text.py --dataset "$WORK/fastwam" \
  --model-dir /path/to/wan-model-root --output "$WORK/fastwam-text-cache"

cat > "$WORK/fastwam-data.yaml" <<EOF
task_id: $TASK
dataset_root: $WORK/fastwam
text_cache: $WORK/fastwam-text-cache
EOF
"$WAM" training/fastwam/train.py --config "$WORK/fastwam-data.yaml" --check-data
```

For formal training, start with the [formal workflow](formal-reproduction.md#download) and set `MODEL=fastwam`. Its conversion step also generates the ActionDiT initialization required by the training configuration.
