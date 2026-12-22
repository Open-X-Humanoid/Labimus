"""python -m benchmark.sop_pipeline: export, compile, validate and launch tasks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from benchmark.sop_pipeline.task_bundle import compile_bundle, export_recipe, load_bundle, write_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    export = sub.add_parser('export-recipe',help='snapshot reviewed task/scene configuration')
    export.add_argument('--evaluation-task',required=True)
    export.add_argument('--collection-task',required=True)
    export.add_argument('--scene-id',required=True)
    export.add_argument('--robot',choices=['tianyi2','tianyi2_revo3'],default='tianyi2')
    export.add_argument('--mode',choices=['atomic','workflow'],default='workflow')
    export.add_argument('--out',type=Path,required=True)
    compile_p = sub.add_parser('compile')
    compile_p.add_argument('--recipe',type=Path,required=True)
    compile_p.add_argument('--out',type=Path,required=True)
    inputs=compile_p.add_mutually_exclusive_group()
    inputs.add_argument('--protocol-input',type=Path)
    inputs.add_argument('--sop',type=Path)
    compile_p.add_argument('--model-mode',choices=['local','dashscope'],default='local')
    compile_p.add_argument('--model')
    compile_p.add_argument('--api-url')
    validate=sub.add_parser('validate');validate.add_argument('bundle',type=Path)
    for name in ('evaluate','replay','collect','validate-live'):
        launch=sub.add_parser(name)
        launch.add_argument('bundle',type=Path)
        launch.add_argument('--python',default=sys.executable)
        launch.add_argument('--dry-run',action='store_true')
        launch.add_argument('--results-out',type=Path)
        if name=='replay': launch.add_argument('--trajectory',type=Path,required=True)
    args, extra = p.parse_known_args(argv)
    if extra and args.command not in ('evaluate','replay','collect','validate-live'): p.error('unrecognized arguments: '+' '.join(extra))
    try:
        if args.command=='export-recipe':
            if args.out.exists(): raise FileExistsError(args.out)
            args.out.parent.mkdir(parents=True,exist_ok=True)
            write_json(args.out,export_recipe(args.evaluation_task,args.collection_task,scene_id=args.scene_id,robot=args.robot,mode=args.mode))
            print(args.out)
        elif args.command=='compile':
            cfg = tomllib.loads(args.protocol_input.read_text()) if args.protocol_input else None
            text = args.sop.read_text() if args.sop else None
            generator=None
            if text is not None:
                from benchmark.sop_pipeline.text_protocol import FrozenProtocolGenerator
                generator=FrozenProtocolGenerator(args.model_mode,args.model,args.api_url)
            print(compile_bundle(args.recipe,args.out,protocol=cfg,sop_text=text,generator=generator))
        elif args.command=='validate': print(json.dumps(load_bundle(args.bundle)['validation'],indent=2))
        else:
            from benchmark.sop_pipeline.launch import build_command, run_replay
            command=build_command(args.command,args.bundle,python=args.python,extra=extra,
                                  results_out=args.results_out,trajectory=getattr(args,'trajectory',None))
            if args.dry_run: print(json.dumps(command,ensure_ascii=False,indent=2))
            elif args.command=='replay': return run_replay(command,args.bundle,args.results_out)
            else: return subprocess.run(command,check=False,cwd=Path(__file__).resolve().parents[2]).returncode
        return 0
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.exit(2,f'error: {exc}\n')


if __name__=='__main__': raise SystemExit(main())
