# Sage-A1.5 integration

Sage parses text, the fixed runner compiles and executes native tasks. Qwen remains available via its existing module. No automatic model fallback, new scoring thresholds, or model-generated robot commands.

## Run

Use the project's Python interpreter. Copy `configs/sage.example.toml` and set the service base URL, model revision, actual server version, bundles root and optional task-specific resources. Credentials are read from the named environment variable and excluded from request artifacts. `sage.local.toml` maps this workstation's existing bundles; it does not mean a model service is installed.

```bash
IsaacLab-Arena/.venv/bin/python -m benchmark.sop_pipeline.experiment \
  --config benchmark/sop_pipeline/configs/sage.local.toml \
  --text '左手抓圆底烧瓶，在空中交接给右手，右手放到加热装置。' \
  --mode replay --out /tmp/labimus-sage-new-run
```

For the other examples supply an appropriate scene-matched complete `--trajectory` or ordered `--stage A=FILE` arguments. Outputs must not already exist. Do not reuse historical Qwen output as Sage evidence.

`compile` stops after static binding; `validate` invokes native smoke execution (scene initialization and simulated zero actions), not merely a file check. Replay uses the deployed evaluator and retains task failure separately from runtime failure. Collection uses one chosen command and requires an operator. Evaluation uses the policy already frozen in the native bundle; explicitly set `policy_configured=true` for the selected task after reviewing it. Generic bundles continue through the legacy CLI; this front-end explicitly requires deployed-v1.

```bash
IsaacLab-Arena/.venv/bin/python -m benchmark.sop_pipeline.verify_sage \
  --config benchmark/sop_pipeline/configs/sage.local.toml --out /tmp/sage-nine-real-cases
```

This runs nine real service requests and compiles all outputs. It is not GPU end-to-end validation. Run `experiment --mode replay` for each of the three task instances separately and inspect reports. Never use success on one recording as proof of all recordings.

## Model deployment

Use an independent serving environment. `configs/serve_sage.sh` requires exact checkpoint revision, dtype and tensor parallel count. Record installed vLLM version in deployment config. Default 16K context and 8K output budget; text-only; no tool calling or verification extension. Bind loopback by default; remote access can use an approved SSH tunnel. Quantization is explicit, never automatic.

The verified deployment uses the Intern InkStone OpenAI-compatible API at `https://discovery-api.intern-ai.org.cn/v1`, model ID `Sage-A1.5`, with the key read only from `TOKENPLAN_API_KEY`. The key must remain outside the repository. Local Q4 download was removed and no local Sage weights are required.

## Verification status

Unit/integration fixtures remain separate from real model validation. Real API validation passed all nine SOP cases (three each for 101, 106, and 108). The Sage-driven 108 run completed native GPU replay with ABC v6 and SP 1.0. The 101 stitched trajectory reached its native GPU scene and ended in a runtime error after joint divergence. The reselected 106 recording completed native replay, was rejected by the unchanged evaluator after the pipette dropped during stage A, and received SP 0.0. These outcomes are retained as evidence; passing replacement recordings are not required for the pipeline delivery.
