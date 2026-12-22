# SOP 到仿真的任务包使用说明

这是当前分为四个阶段的任务构建流程。它复用现有的场景布局组装、采集配置、SOP 检测器和评分实现，不再生成已弃用的 `environment/robot` 任务格式。原有评测命令和指标保持不变。

## 四个阶段

1. **协议表示**：输入经过审核的已有协议、TOML 文件，或由大语言模型解析的 SOP。严格校验字段类型、检测器是否已实现、必需参数与绑定、有限且非负的权重、步骤引用和依赖环。这些检查不会改变运行时的依赖处理或超时语义。
2. **场景实例化**：选择已配置的场景目录条目和机器人采集配置。生成的单场景目录交给现有布局组装器，按照记录的位姿加载可交互资产，不通过文件排序猜测基础 USD。
3. **绑定**：保存每个步骤的实体、关节、刚体、区域及精度检测绑定，同时保存成功条件、随机化目标、机器人初始状态和时间预算。
4. **验证**：静态校验通过后才发布完整任务包；随后可进行真实仿真场景中的绑定检查，以及使用同一评测入口和检测器的连续 HDF5 轨迹回放。**静态校验通过不代表回放验收通过。**

任务包包含：

| 文件 | 内容 |
|---|---|
| `collection.toml` | 采集配置 |
| `protocol.toml` | SOP 协议 |
| `evaluation.json` | 评测配置 |
| `scene_catalog.json` | 单场景目录 |
| `initial_robot_state.json` | 机器人初始关节状态 |
| `recipe.json` | 构建任务包所用的配置 |
| `manifest.json` | 文件及资源哈希、来源和验证状态 |
| `sop.txt`、`generation.json` | 可选的 SOP 原文及模型生成记录 |

文件和资源哈希用于发现内容变化。大型资产采用路径引用，不复制进任务包。应在目标运行环境中编译，并保证资源的绝对路径持续可访问。清单用于记录完整性和来源，不是经过签名的安全凭证。运行时指标直接复用已有实现。

## 示例：101 完整长程任务

在仓库根目录运行，使用现有 Arena Python 环境：

```bash
PY=./IsaacLab-Arena/.venv/bin/python

# 导出当前配置
$PY -m benchmark.sop_pipeline export-recipe \
  --evaluation-task 101-electronic_balance_tare_task --collection-task 101 \
  --scene-id b101000 --robot tianyi2 --out /tmp/101-recipe.json

# 编译任务包并执行静态校验
$PY -m benchmark.sop_pipeline compile --recipe /tmp/101-recipe.json --out /tmp/101-bundle
$PY -m benchmark.sop_pipeline validate /tmp/101-bundle

# 预览采集启动命令，不实际启动
$PY -m benchmark.sop_pipeline collect /tmp/101-bundle --dry-run -- --validate_only

# 创建真实仿真场景并检查绑定，需要可用的 GPU 运行环境
$PY -m benchmark.sop_pipeline validate-live /tmp/101-bundle \
  --results-out /tmp/101-binding-report.json -- --headless

# 预览评测启动命令，不实际评测
$PY -m benchmark.sop_pipeline evaluate /tmp/101-bundle \
  --results-out /tmp/101-results.json --dry-run -- --headless --policy zero_action

# 用实际示范轨迹进行回放验收；替换下方轨迹路径
$PY -m benchmark.sop_pipeline replay /tmp/101-bundle \
  --trajectory /path/to/demonstration.hdf5 --results-out /tmp/101-replay.json -- --headless
```

`zero_action` 不能作为成功示范。实际评测时使用原有评测入口支持的策略参数。

`replay` 只有在单个 episode 的任务包标识匹配、且现有成功检测器判定成功时，才返回退出码 0；任务验收失败返回 1，子进程或运行时错误会明确报告。同目录生成的 `*.validation.json` 只提供任务成功证据，不额外证明轨迹的运动学、安全性或质量。

即使使用 `--headless`，场景创建和回放仍需要正常工作的 NVIDIA 驱动及 Isaac 运行环境。

## 12 项原生任务完整链路

### Qwen-VL 输入

`qwen_vl_adapter.py` 接收图片和文字，默认使用 Qwen3-VL-8B-Instruct（也兼容 Qwen2.5-VL），通过 OpenAI 兼容接口或本地 checkpoint 运行。它将用户 SOP 拆成平台已经实现的操作并校验结构；场景、检测器、阈值和评测指标仍以原生任务包为准；早期 TOML 生成器可以通过 `legacy_protocol_to_structured` 接入。

当前操作目录同时包含主表九项独立评测任务和三个长程协议已经实现的步骤。关门、排液和双臂交接等流程步骤可以用于 SOP 编译，但不会因此成为新的主表独立评测任务。模型只输出操作引用和依赖；程序从原生协议读取检测器、权重和容差。

用户只提供 SOP 文本时，使用操作匹配入口：

```bash
$PY -m benchmark.sop_pipeline.qwen_vl_adapter \
  /path/to/native-bundles /path/to/output \
  --match-operations --model-path /path/to/Qwen3-VL-8B-Instruct \
  --text-file /path/to/sop.txt
```

也可以将 `--model-path` 换成 `--endpoint` 和 `--model`。生成目录包含原始模型响应、操作匹配、可读 SOP、原生 `protocol.toml`、SOP 合约、采集计划和静态校验报告。`status=ready_for_execution` 只表示配置已经编译；任务成功必须由原生回放或评测结果证明。

完成原生回放报告后，生成统一验收报告：

```bash
$PY -m benchmark.sop_pipeline.acceptance_report \
  /path/to/output /path/to/replay-report.json /path/to/acceptance-report.json
```

验收报告分别记录解析、配置、执行和原生任务成功状态。分段轨迹的物理连续性未验证仅作为 warning；仿真运行异常仍标记为 `runtime_error`。
如果已有本地 Qwen2.5-VL/Qwen3-VL 权重，也可以使用 `--model-path`，加载过程强制 `local_files_only=True`。

当前实现将 SOP、采集、原生评测和回放报告拆成独立的哈希绑定证据：

```bash
$PY -m benchmark.sop_pipeline.native_sop compile-suite native-bundles pipeline/sop
$PY -m benchmark.sop_pipeline.native_collection compile native-bundles/106-B pipeline/sop/106-B pipeline/collection/106-B
$PY -m benchmark.sop_pipeline.native_collection validate pipeline/collection/106-B pipeline/collection/106-B-validation.json
$PY -m benchmark.sop_pipeline.replay_report native-bundles/106-B runs/106-B-replay pipeline/replay/106-B.json
$PY -m benchmark.sop_pipeline.coverage native-bundles runs --sop-contracts pipeline/sop --collection-plans pipeline/collection --out pipeline/coverage.json
```

SOP 文本必须与冻结任务指令一致，不能借生成过程改变任务定义。原子任务生成一条
采集命令，长程任务按配置展开为有序的子任务命令链。106-B/D 采集包同时固定持枪
初态和初始化模块。正式采集由操作员启动，并通过本机 xRocs ZMQ 写出数据；验证阶段
只复核固定资源哈希，不连接机器人或 xRocs。

长程分段录制完成后，执行计划中的 `assembly_command`，或直接调用
`python -m benchmark.sop_pipeline.workflow_concat`。输出包含 `master` 与 `puppet`
指令/状态流、阶段边界、所有源文件路径和 SHA-256，可直接交给原生 replay loader。
拼接不会插值或伪造连续性，元数据明确记录 `physically_continuous_verified=false`。

`implementation_complete` 表示 12 项任务的任务包、SOP、采集配置和与当前任务包哈希一致的原生运行证据
都完整；`full_pipeline_complete` 还要求 12 项回放全部通过原生成功判据。回放被原生
指标拒绝时会保留为失败报告，不会改阈值或把动画状态当成成功。

## 106 完整长程任务：固定 60 秒

导出时使用评测任务 `106-pipette_liquid_transfer_task`、采集任务 `106` 和 `workflow` 模式。编译器将任务包的时间预算固定为 **60.0 秒**，启动参数不能覆盖该时长。

该设置不修改原有独立的旧配置，也不会重新标注或重新聚合历史上的 150 秒 episode。

## 自然语言 SOP 输入

```bash
$PY -m benchmark.sop_pipeline compile --recipe /tmp/101-recipe.json \
  --sop /path/to/sop.txt --model-mode dashscope --out /tmp/101-text-bundle
```

DashScope 模式使用环境变量 `DASHSCOPE_API_KEY` 和 `chat/completions` 接口。本地模式默认加载 `Qwen/Qwen3.5-4B`，可通过 `--model` 指定其他模型。模型加载可能需要单独配置兼容的 Transformers 环境。

导出配置、直接编译已有协议和静态校验均不加载模型。若已有审核过的模型输出，可使用 `--protocol-input` 输入 TOML 文件，直接进行编译。

已有标准协议限定可使用的协议内容。不支持的 SOP，以及对冻结评分字段的修改，会被拒绝，避免无提示地生成另一个评测任务。编译成功后保存提示词、模型原始回复和模型信息，不记录 API 密钥。

## 自定义配置与当前测试机对齐

`export-recipe` 读取的是执行命令所在代码目录中的配置，并明确记录 `exported_checkout_not_remote_certified`。**本地配置快照不能证明其与测试机上的评测实现一致。**

应在实际运行环境中导出，或提供经过明确审核的 JSON 构建配置，包含以下字段：

- `collection_path`、`protocol_path`：采集配置及协议路径。
- `evaluation_task`、`scene_id`、`robot`、`mode`：任务、场景、机器人和评测模式。
- `evaluation`：现有 `EvalTaskSpec` 格式的评测配置。
- `schema_version: 1`、`frozen: true`：版本及冻结设置。

配置文件中的路径可以相对于该文件。`evaluation.sop_success` 必须包含真实的检测器绑定和成功步骤。

机械臂与手部的初始关节状态应写入采集与评测共用的采集 TOML；仅通过 JSON 覆盖关节状态的方式会被拒绝。保持工具已握持的场景状态可能需要专用运行时适配器，仅有机器人关节位置不能完整表达持物初始场景。

对于明确新建的任务配置，可设置 `frozen: false`，允许经过审核的输入协议与源协议不同；严格的结构和绑定校验仍然执行。这不代表新任务与历史 benchmark 结果兼容。

## 任务范围与当前限制

用户确认的范围记录在 `scope.json` 中：9 个原子任务、101／106／108 三个长程任务，以及 101-B／109 两个精度评测任务。

**范围清单不等于这些任务都已完成全链路验收。** 部分测试机任务采用专用的持工具初始化，108 使用较新的 ABC 评分器。不能把本地旧版本导出的任务直接标记为这些测试机任务。

导入对应配置时，需要保留它们真实的运行时适配器；通用 Arena 适配器不能通过截取长程流程中的后续步骤来近似替代。当前编译器不支持粒子评测任务包，遇到此类配置会明确报错，避免静默丢失必需的粒子配置。

## 测试

```bash
$PY -m pytest -q benchmark/tests/test_sop_task_bundle.py \
  benchmark/tests/test_sop_scoring.py benchmark/tests/test_sop_pipeline_to_evaluation.py
```

旧版任务构建文件保留用于兼容。新任务包编译器使用 `python -m benchmark.sop_pipeline` 入口；它不会覆盖已配置的任务，也不会修改论文。
