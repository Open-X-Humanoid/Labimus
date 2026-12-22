# SOP-to-Simulation task bundles

This is the current four-stage authoring path. It reuses existing scene layout assembly,
collection configuration, SOP detectors and scoring instead of generating the retired
`environment/robot` task format. It does not change legacy evaluation commands or metrics.

## Four stages

1. **Representation**: start from a reviewed protocol, a TOML input, or an LLM-parsed SOP.
   The strict authoring validator checks typed fields, implemented detectors, required
   parameters/bindings, finite nonnegative weights, references and dependency cycles.
   These checks do not change the runtime's dependency or timeout semantics.
2. **Instantiation**: select a curated scene catalog entry and the collection robot profile.
   A generated single-scene catalog feeds the existing layout assembler, which loads
   interactive assets at their recorded poses. No sorting-based choice of a base USD.
3. **Binding**: snapshot the complete per-step entity/joint/body/region/precision bindings,
   success configuration, randomization targets, robot initial state and time budget.
4. **Validation**: static checking before atomic publication; optional live scene binding
   audit; optional continuous HDF5 replay through the same evaluation driver/detectors.
   Static success does **not** label the bundle replay-validated.

The bundle contains `collection.toml`, `protocol.toml`, `evaluation.json`,
`scene_catalog.json`, `initial_robot_state.json`, `recipe.json`, `manifest.json`, and
(optional) `sop.txt`/`generation.json`. File/resource hashes detect drift. Large assets
remain referenced rather than copied. Compile on the intended runtime; absolute resource
paths must remain accessible. A manifest is an integrity/provenance record, not a signed
security boundary. Runtime metrics are reused as-is, not reimplemented by this package.

## Example: full 101

From repository root, using the existing Arena Python environment:

```bash
PY=./IsaacLab-Arena/.venv/bin/python
$PY -m benchmark.sop_pipeline export-recipe \
  --evaluation-task 101-electronic_balance_tare_task --collection-task 101 \
  --scene-id b101000 --robot tianyi2 --out /tmp/101-recipe.json
$PY -m benchmark.sop_pipeline compile --recipe /tmp/101-recipe.json --out /tmp/101-bundle
$PY -m benchmark.sop_pipeline validate /tmp/101-bundle
$PY -m benchmark.sop_pipeline collect /tmp/101-bundle --dry-run -- --validate_only
$PY -m benchmark.sop_pipeline validate-live /tmp/101-bundle \
  --results-out /tmp/101-binding-report.json -- --headless
$PY -m benchmark.sop_pipeline evaluate /tmp/101-bundle \
  --results-out /tmp/101-results.json --dry-run -- --headless --policy zero_action
$PY -m benchmark.sop_pipeline replay /tmp/101-bundle \
  --trajectory /path/to/demonstration.hdf5 --results-out /tmp/101-replay.json -- --headless
```

Do not run zero_action as a successful demonstration. `replay` returns 0 only if the
single episode has matching bundle identity and the existing success detector passes;
failure returns 1, subprocess/runtime failures remain explicit. The sibling
`*.validation.json` is task-success evidence, not an additional kinematics/safety/quality
certificate. Use the normal driver policy flags for actual evaluation. Headless scene
creation and replay still need a functioning NVIDIA/Isaac runtime.

## Full 106: fixed 60 seconds

Export `106-pipette_liquid_transfer_task` with collection task `106` and workflow mode.
The compiler sets its bundle time budget to **60.0 seconds**; launch overrides attempting
to change it are rejected. This leaves the existing standalone legacy configuration
untouched and does not relabel or reaggregate historical 150-second episodes.

## Natural-language SOP

```bash
$PY -m benchmark.sop_pipeline compile --recipe /tmp/101-recipe.json \
  --sop /path/to/sop.txt --model-mode dashscope --out /tmp/101-text-bundle
```

DashScope uses `DASHSCOPE_API_KEY` and the chat/completions endpoint; local mode loads
`Qwen/Qwen3.5-4B` (override with `--model`). Model loading may need a separate environment
with compatible Transformers. No model is loaded for exporting, canonical compilation or
validation. `--protocol-input` is the deterministic alternative for reviewed model output.
The canonical protocol is the allowed vocabulary. Unsupported SOPs and changes to frozen
scoring fields are rejected, rather than silently producing a different benchmark.
Prompt/raw response/model are recorded on successful compilation. API keys are not logged.

## Reviewed custom recipes and current test machines

`export-recipe` reads the checkout in which it runs. It explicitly records
`exported_checkout_not_remote_certified`: a local snapshot does not prove equivalence to
a deployed evaluator. Run it on the actual runtime or supply an explicitly reviewed JSON
recipe with `collection_path`, `protocol_path`, `evaluation_task`, `scene_id`, `robot`,
`mode`, `evaluation`, `schema_version: 1`, and `frozen: true`. Paths in a recipe file may
be relative to that file. `evaluation` has the existing `EvalTaskSpec` shape; `sop_success`
contains the real detector bindings and success step. Set arm/hand initial positions in
the collection TOML shared by collection and evaluation; joint-only JSON overrides are rejected. Preserving held-object state may require a dedicated
runtime adapter; robot joints alone are not a held-scene snapshot.

For an explicitly new authoring recipe, `frozen: false` permits a reviewed input protocol
to differ from the source, while all strict structural/binding checks still apply. It does
not certify compatibility with historical benchmark results.

The user-confirmed task scope is recorded in `scope.json`: nine atomic units, workflows
101/106/108, and precision subsets 101-B/109. Several deployed tasks have specialized
held-tool initialization or the newer 108 ABC scorer. Do not label a local legacy export
as those deployed tasks. Their exact runtime adapters must be preserved when importing
such recipes; the generic Arena adapter must not approximate them by selecting a later
step from a workflow. Particle-evaluation bundles currently fail explicitly rather than
silently dropping required particle configuration.

## Verification

```bash
$PY -m pytest -q benchmark/tests/test_sop_task_bundle.py \
  benchmark/tests/test_sop_scoring.py benchmark/tests/test_sop_pipeline_to_evaluation.py
```

Legacy authoring files remain for compatibility. Use `python -m benchmark.sop_pipeline`
for the new bundle compiler; it neither overwrites configured tasks nor modifies a paper.

## Native test-machine adapters for the 12-task scope

The local generic TOML exports are **not** substitutes for the current test-machine
contracts. In particular, 101-A uses the 3 cm randomized scene, 101-D uses the v5
display predicate, 106-B uses the 1.5 mm rebound criterion with held-object reset,
106-D uses the strict placement/release criterion, and 108 uses the v6 ABC runner.
These implementations are separate deployed entry points.

`python -m benchmark.sop_pipeline.deployed` compiles a snapshot of the actual
test-machine job definitions into twelve native adapter bundles in user table order:
101-A, 101-D, 109, 108-A, 103-A, 106-A, 101-B, 106-D, 106-B, 101, 106, 108.
The only duration override is the explicitly requested 106 workflow: 60 seconds.
All other durations must match the scope. The original source manifest identity is
retained. Current code/configuration and the selected scene USD/layout are hashed;
this does not certify the entire transitive USD dependency graph or equivalence to
historical experimental results.

Run on the machine containing the frozen source paths:

```bash
python -m benchmark.sop_pipeline.deployed compile-suite task_sources.json native-bundles
python -m benchmark.sop_pipeline.deployed run native-bundles/106 runs/106-smoke --mode smoke
python -m benchmark.sop_pipeline.deployed run native-bundles/106 runs/106-replay --mode replay --trajectory /path/to/demo.hdf5
python -m benchmark.sop_pipeline.deployed run native-bundles/106 runs/106-evaluate --mode evaluate
```

Each run requires a new output directory and records the request, native stdout,
unmodified native result, and a separate validation report. Smoke uses zero action,
retains the complete task time budget, and checks result identity and duration.
A successful smoke process is reported as `runtime_completed`, even when task
success is false; it is never reported as accepted demonstration replay.

`evaluate` retains the selected deployed job's original policy/checkpoint. This is
a single-scene adapter verification entry, not a claim that all model families or
all scene splits have been validated. No model is trained or altered.

The native evaluation bundle itself records collection as `not_adapted` and text SOP
as `not_verified`, because compilation alone supplies no evidence for those gates.
The commands below create and validate that evidence separately.

## Native twelve-task pipeline

### Qwen-VL SOP input

`qwen_vl_adapter.py` accepts an image/text request through an OpenAI-compatible
Qwen-VL endpoint or a saved structured JSON response. It validates the typed SOP,
binds its `task_id` and step names to one of the twelve native bundles, and writes
the model output beside the native SOP contract. The native bundle remains the
authority for scene, detector, thresholds and metrics. The existing early TOML
generator can be adapted with `legacy_protocol_to_structured`.
For a local Qwen2.5-VL/Qwen3-VL checkpoint, use `--model-path`; loading is forced
to `local_files_only=True`.

The user-only SOP path uses `--match-operations`. Its platform operation catalog
contains both the nine standalone benchmark tasks and implemented workflow-only
operations such as balance closing, dispensing, and flask handover. The model
selects operations and dependencies; native protocols supply detectors, weights,
tolerances, scene identity, and execution commands.

```bash
python -m benchmark.sop_pipeline.qwen_vl_adapter \
  native-bundles pipeline/generated-sop \
  --match-operations --model-path /models/Qwen3-VL-8B-Instruct \
  --text-file experiment-sop.txt
```

The generated validation and collection plans certify configuration compilation,
not robot success. Combine them with a native replay report using
`python -m benchmark.sop_pipeline.acceptance_report`.

```bash
python -m benchmark.sop_pipeline.qwen_vl_adapter \
  native-bundles/106 pipeline/sop/106 \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen2.5-VL-7B-Instruct --image lab_scene.png
```

The deployed suite now has separate, hash-bound gates for SOP authoring, collection,
runtime evaluation and replay reports:

```bash
python -m benchmark.sop_pipeline.native_sop compile-suite native-bundles pipeline/sop
python -m benchmark.sop_pipeline.native_collection compile native-bundles/106-B pipeline/sop/106-B pipeline/collection/106-B
python -m benchmark.sop_pipeline.native_collection validate pipeline/collection/106-B pipeline/collection/106-B-validation.json
python -m benchmark.sop_pipeline.replay_report native-bundles/106-B runs/106-B-replay pipeline/replay/106-B.json
python -m benchmark.sop_pipeline.coverage native-bundles runs --sop-contracts pipeline/sop --collection-plans pipeline/collection --out pipeline/coverage.json
```

SOP compilation accepts the frozen deployed instruction and protocol. Supplying text
requires exact normalized agreement; it cannot silently redefine the task. Custom
native criteria such as 103-A are identified as `verified_native_entry`, rather than
being mislabeled as TOML protocols.

Collection plans use the deployed scene/configuration and the current collection
runtime. Atomic plans contain one command; workflow plans expand the configured
subtask chain into ordered `collection_commands`. 106-B/D additionally pin the
deployed held-pipette reference and initializer module. Formal collection remains
operator-driven and writes through the configured local xRocs ZMQ transport. It is
not started automatically because TianSuo teleoperation requires an operator.
`--validate_only` rechecks every pinned resource hash without connecting to the robot
or xRocs.

After segmented workflow collection, run the plan's `assembly_command` (or
`python -m benchmark.sop_pipeline.workflow_concat`) to create one native-replay HDF5.
It preserves master and puppet streams, stage boundaries, source paths and SHA-256
provenance. It does not interpolate joins or claim physical continuity.

`implementation_complete` means all twelve bundles, SOP contracts, collection plans
and hash-matched native runtimes have valid evidence. Stale or mismatched run records
are rejected. `full_pipeline_complete` additionally
requires native replay acceptance for every task. A rejected replay remains a valid
report and never becomes a pass through aggregation or diagnostic animation state.

Native replay now validates the four HDF5 master command streams before launch:
nonempty equal-length finite arrays, 7-DOF arms and 6/21-DOF fingers matching the
bundle's H2/H3 hand. The request records the trajectory SHA-256, frame count and
action dimension. Available atomic-task, scene and held-reference metadata is checked against the
bundle; conflicting claims reject launch. Missing metadata is recorded as
unverified. These checks do not certify full scene asset equivalence. Native
bundle initialization is never replaced by the trajectory's first frame.

`native_policy_bridge.AuditedNativePolicy` exposes the actual Labimus observation
conversion to release auditors when using native zero-action/replay policies.
It forwards reset/instruction and returns native actions unchanged. The local
108 adaptation is opt-in and separately versioned; it does not disable release
RGB, state, initial-pose, asset or action assertions. Passing those assertions
alone does not certify a stable rollout or task success.

Rebuild the isolated 108 audit adaptation from a verified localized snapshot:

```bash
python -m benchmark.sop_pipeline.native_audit task_sources.local.json /fresh/108-audited
python -m benchmark.sop_pipeline.deployed compile-suite /fresh/108-audited/task_sources.adapted.json /fresh/native-bundles
```

This verifies original source hashes first, copies both 108 entries, preserves the
release auditor, and records before/after hashes. Model policies retain their
original branch. Never run it against an already adapted source directory.
The coverage report separates zero-action smoke from runtime completion: a valid
native result with task failure proves the runtime finished, but does not prove
successful replay. Synthetic initial-pose hold runs are diagnostic evidence only.
