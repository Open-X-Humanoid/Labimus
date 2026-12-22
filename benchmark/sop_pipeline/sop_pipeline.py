#!/usr/bin/env python3
"""End-to-end SOP → Task Config pipeline.

Reads a natural-language SOP file, calls LLMProtocolGenerator to produce a
Protocol Spec, binds USD prim paths via TaskConfigBuilder, and writes ready-to-
run TOML configs under common/task_config/ and common/protocol_config/.

Usage:
    python3 scripts/sop_pipeline.py --sop docs/sop_examples/solid_weighing_sop.txt \\
        --task solid_weighing_nacl --mode local

    python3 scripts/sop_pipeline.py --sop path/to/sop.txt --task my_task \\
        --experiment-type solid_weighing --mode dashscope --validate
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.sop_pipeline.llm_protocol_generator import LLMProtocolGenerator
from benchmark.sop_pipeline.task_config_builder import TaskConfigBuilder
from benchmark.evaluation.sop.protocol_parser import ProtocolParser, ProtocolSpec


def _validate_protocol(protocol_config: dict) -> list[str]:
    """Run ProtocolParser.validate and return error list."""
    try:
        spec: ProtocolSpec = ProtocolParser.parse(protocol_config)
        return ProtocolParser.validate(spec)
    except Exception as e:
        return [f"Parse error: {e}"]


def _print_protocol_summary(protocol_config: dict) -> None:
    proto = protocol_config.get("protocol", {})
    steps = proto.get("steps", [])
    total_w = sum(s.get("weight", 0) for s in steps)

    print(f"\n  任务名称  : {proto.get('task_name', '')}")
    print(f"  实验类型  : {proto.get('experiment_type', '')}")
    print(f"  步骤数量  : {len(steps)}  (权重合计 {total_w:.2f})")
    print()
    print(f"  {'步骤名':<30} {'动作':<14} {'对象':<28} {'权重':>6}  {'check_prim'}")
    print(f"  {'─'*30} {'─'*14} {'─'*28} {'─'*6}  {'─'*40}")
    for s in steps:
        prim = s.get("check_prim", "")
        prim_short = ("..." + prim[-37:]) if len(prim) > 40 else prim
        print(f"  {s.get('name',''):<30} {s.get('action_type',''):<14} "
              f"{s.get('object_id',''):<28} {s.get('weight',0):>6.2f}  {prim_short}")


def main() -> int:
    parser = argparse.ArgumentParser(description="SOP → Task Config Pipeline")
    parser.add_argument("--sop",      required=True, help="SOP 文本文件路径")
    parser.add_argument("--task",     required=True, help="生成的任务名称（用作 TOML 文件名）")
    parser.add_argument("--mode",     default="local", choices=["local", "dashscope"],
                        help="LLM 推理模式（默认 local）")
    parser.add_argument("--experiment-type", default=None,
                        help="实验类型（如 solid_weighing），用于从 scene_recipes.json 组装场景 USD；"
                             "若不指定则从 protocol.experiment_type 自动读取")
    parser.add_argument("--usd",      default=None,
                        help="覆盖 USD 场景路径（指定后跳过场景组装）")
    parser.add_argument("--validate", action="store_true",
                        help="写入前验证 Protocol Spec")
    parser.add_argument("--dry-run",  action="store_true",
                        help="只打印结果，不写文件")
    parser.add_argument("--out-json", default=None,
                        help="额外将 protocol_config 保存为 JSON 文件")
    args = parser.parse_args()

    # ── 读取 SOP ────────────────────────────────────────────────────────
    sop_path = args.sop
    if not os.path.exists(sop_path):
        print(f"[ERROR] SOP 文件不存在: {sop_path}")
        return 1
    with open(sop_path, encoding="utf-8") as f:
        sop_text = f.read()
    print(f"[1/5] 读取 SOP: {sop_path} ({len(sop_text)} 字符)")

    # ── LLM → Protocol Spec ─────────────────────────────────────────────
    print(f"[2/5] 调用 LLM 解析 SOP → Protocol Spec  (mode={args.mode}) ...")
    generator = LLMProtocolGenerator(mode=args.mode)
    protocol_config = generator.generate(sop_text)

    # ── 场景 USD 组装 ─────────────────────────────────────────────────────
    usd_path = args.usd  # --usd 显式指定时直接使用，跳过组装
    if not usd_path:
        experiment_type = args.experiment_type or protocol_config.get("protocol", {}).get("experiment_type", "")
        if experiment_type:
            print(f"[3/5] 组装场景 USD  (experiment_type={experiment_type}) ...")
            try:
                from benchmark.sop_pipeline.scene_assembler import assemble_scene, list_recipes
                available = list_recipes()
                if experiment_type in available:
                    if args.dry_run:
                        usd_path = assemble_scene(args.task, experiment_type, dry_run=True)
                    else:
                        usd_path = assemble_scene(args.task, experiment_type)
                    print(f"  scene USD      → {usd_path}")
                else:
                    print(f"  [WARN] experiment_type '{experiment_type}' 不在 scene_recipes.json 中，"
                          f"跳过场景组装。可用: {list(available)}")
            except ImportError:
                print("  [WARN] pxr (OpenUSD) 未安装，跳过场景组装（需在 Isaac Sim 环境下运行）")
        else:
            print("[3/5] 未指定 experiment_type，跳过场景组装")
        step_prefix = "4/5"
    else:
        step_prefix = "3/4"

    # ── Prim 绑定 + Task Config ──────────────────────────────────────────
    print(f"[{step_prefix}] 绑定 prim 路径，生成 task_config ...")
    builder = TaskConfigBuilder()
    task_config, bound_protocol = builder.build(
        task_name=args.task,
        protocol_config=protocol_config,
        usd_path=usd_path,
    )

    # ── 打印摘要 ─────────────────────────────────────────────────────────
    print("\n════════════════════════════════════════════════")
    print("  Protocol Spec 摘要")
    print("════════════════════════════════════════════════")
    _print_protocol_summary(bound_protocol)

    # ── 验证 ─────────────────────────────────────────────────────────────
    if args.validate:
        errors = _validate_protocol(bound_protocol)
        if errors:
            print(f"\n[WARN] Protocol 验证发现 {len(errors)} 个问题:")
            for e in errors:
                print(f"  - {e}")
        else:
            print("\n[OK] Protocol 验证通过")

    # ── 写文件 ───────────────────────────────────────────────────────────
    last_step = "5/5" if not args.usd else "4/4"
    print(f"\n[{last_step}] {'(dry-run, 跳过写入)' if args.dry_run else '写入 TOML 配置文件'} ...")
    if not args.dry_run:
        task_path, proto_path = builder.save(args.task, task_config, bound_protocol)
        print(f"  task_config    → {task_path}")
        print(f"  protocol_config→ {proto_path}")
    else:
        from benchmark.sop_pipeline.task_config_builder import _dict_to_toml
        print("\n── task_config.toml (preview) ──")
        print(_dict_to_toml(task_config))
        print("\n── protocol_config.toml (preview) ──")
        print(_dict_to_toml(bound_protocol))

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(bound_protocol, f, indent=2, ensure_ascii=False)
        print(f"\n  protocol JSON  → {args.out_json}")

    print("\n[DONE] Pipeline 完成。可用以下命令运行任务:")
    print(f"  ~/isaacsim_5.1/python.sh benchmark.py --task {args.task} --loop 3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
