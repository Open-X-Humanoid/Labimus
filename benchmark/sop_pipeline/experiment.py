"""Fixed SOP execution workflow. Sage parses; native programs execute and score."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import tomllib
import time
from benchmark.sop_pipeline.deployed import write, load_deployed, execute, option
from benchmark.sop_pipeline.sage_adapter import parse_sop, MODEL
from benchmark.sop_pipeline.qwen_vl_adapter import compile_user_sop


def run_experiment(config, text, out, *, mode='compile', trajectory=None, stages=(), collection_stage=None):
    if mode not in ('compile', 'validate', 'replay', 'evaluate', 'collect'):
        raise ValueError('unknown experiment mode')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 'labimus-experiment-v1', 'mode': mode,
              'status': 'running', 'pipeline_completed': False, 'native_task_success': None, 'warnings': []}
    current_phase = None
    def phase(name):
        nonlocal current_phase
        current_phase = name
        write(out/'state.json', {'phase': name})
        with (out/'events.jsonl').open('a') as stream:
            stream.write(json.dumps({'phase': name, 'time': time.time()})+'\n')
    def finish(status, **fields):
        if status in ('error', 'runtime_error', 'interrupted', 'waiting_input'):
            report['stopped_phase'] = 'executing' if current_phase == 'reporting' and status == 'runtime_error' else current_phase
        report.update(status=status, **fields)
        phase(status)
        write(out/'report.json', report)
        (out/'report.txt').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return report
    try:
        phase('parsing')
        parsed = parse_sop(text, config['model'], out/'model')
        task = parsed['matched_task_id']; report['task_id'] = task
        phase('binding')
        root = Path(config['runtime']['bundles_root']).resolve()
        # A per-task bundle override permits a reviewed scene-specific recording bundle.
        task_cfg = config.get('tasks', {}).get(task, {})
        bundle = Path(task_cfg.get('bundle', root/task)).resolve()
        manifest = json.loads((bundle/'manifest.json').read_text())
        if manifest.get('schema_version') != 'deployed-v1':
            raise ValueError('This SOP workflow requires deployed-v1 bundles; use the legacy CLI for generic bundles')
        load_deployed(bundle)
        phase('compiling')
        compile_user_sop(root, out/'compiled', parsed,
                         prompt=(out/'model'/'prompt.txt').read_text(),
                         model=config['model'].get('model', MODEL), bundle_override=bundle)
        report['bundle'] = str(bundle)
        if mode == 'compile': return finish('compiled')
        timeout = config['runtime'].get('timeout', 900)
        if mode == 'validate':
            # Smoke execution initializes the native scene and checks live bindings.
            result = execute(bundle, out/'run', mode='smoke', timeout=timeout)
            return finish('validated' if result['status']=='runtime_completed' else 'runtime_error', execution=result)
        if mode == 'collect':
            from benchmark.sop_pipeline.native_collection import validate_collection
            collection = out/'compiled'/'collection'
            check = validate_collection(collection, out/'collection-validation.json', timeout=timeout)
            if check['status'] != 'validated': return finish('runtime_error', execution=check)
            plan = json.loads((collection/'plan.json').read_text())
            commands = plan['collection_commands']
            if len(commands)>1 and collection_stage is None:
                return finish('waiting_input', required='collection_stage', available_count=len(commands))
            index = (collection_stage or 1)-1
            if not 0 <= index < len(commands): raise ValueError('collection_stage out of range (one-based)')
            env = os.environ.copy(); env.update(plan['environment'])
            with (out/'collection.log').open('w') as log:
                proc = subprocess.run(commands[index], cwd=plan['working_directory'], env=env,
                                      stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            return finish('collection_finished' if proc.returncode==0 else 'runtime_error', returncode=proc.returncode)
        if trajectory is None and not stages:
            trajectory = task_cfg.get('trajectory')
            if not trajectory:
                stages = task_cfg.get('stages', ())
        if mode == 'evaluate' and not task_cfg.get('policy_configured', False):
            return finish('waiting_input', required='tasks.'+task+'.policy_configured (review native bundle policy first)')
        if mode == 'replay':
            phase('trajectory')
            if trajectory and stages: raise ValueError('provide complete trajectory OR stages, not both')
            if stages:
                if any(not Path(row['path']).is_file() for row in stages):
                    return finish('waiting_input', required='configured stage files unavailable')
                from benchmark.sop_pipeline.workflow_concat import concatenate_workflow
                trajectory = out/'trajectory.hdf5'
                merged = concatenate_workflow(list(stages), trajectory, task_id=task,
                                              hand=option(manifest['job']['argv'], '--hand'))
                write(out/'merge-report.json', merged)
            if not trajectory: return finish('waiting_input', required='trajectory or ordered stage files')
            if not Path(trajectory).is_file():
                return finish('waiting_input', required='configured trajectory unavailable')
        phase('executing')
        video_options = {'record_video': True} if config['runtime'].get('record_video', False) else {}
        result = execute(bundle, out/'run', mode=mode, trajectory=trajectory, timeout=timeout, **video_options)
        if mode == 'replay':
            phase('reporting')
            from benchmark.sop_pipeline.replay_report import build_replay_report
            from benchmark.sop_pipeline.acceptance_report import build_acceptance_report
            build_replay_report(bundle, out/'run', out/'replay-report.json')
            accepted = build_acceptance_report(out/'compiled', out/'replay-report.json', out/'acceptance.json')
            return finish(result['status'], pipeline_completed=accepted['execution']['pipeline_completed'],
                          native_task_success=accepted['native_task_success'], warnings=accepted['warnings'],
                          stage_progress=accepted['main_table_stage_progress'], execution=result)
        native_path = out/'run'/'result.json'
        native = json.loads(native_path.read_text()) if native_path.exists() else {}
        from benchmark.sop_pipeline.stage_progress import episode_stage_progress, evaluation_contract
        contract = evaluation_contract(task)
        rows = native.get('episodes', [])
        evidence = rows[0] if len(rows) == 1 else native
        completed = evidence.get('completed', evidence.get('completed_stages'))
        if completed is not None and task == '108':
            if evidence.get('protocol', native.get('protocol')) != contract['evaluator_protocol']:
                raise ValueError('108 stage evidence protocol mismatch')
        return finish(result['status'], pipeline_completed=result['status'] in ('accepted', 'rejected'),
                      native_task_success=result.get('native_success'), execution=result,
                      native_metrics=native.get('metrics'),
                      stage_progress={**contract, 'completed_stages': completed,
                                      'sp': episode_stage_progress(task, completed) if completed is not None else None})
    except KeyboardInterrupt:
        return finish('interrupted')
    except Exception as exc:
        return finish('error', error_type=type(exc).__name__, error=str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text'); source.add_argument('--text-file', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=['compile','validate','replay','evaluate','collect'], default='compile')
    parser.add_argument('--trajectory', type=Path)
    parser.add_argument('--stage', action='append', default=[], metavar='A=FILE')
    parser.add_argument('--collection-stage', type=int)
    args = parser.parse_args(argv)
    config = tomllib.loads(args.config.read_text())
    stages = []
    for item in args.stage:
        stage, sep, path = item.partition('=')
        if not sep or not path: parser.error('--stage requires STAGE=FILE')
        stages.append({'stage': stage, 'path': path})
    report = run_experiment(config, args.text_file.read_text() if args.text_file else args.text,
                            args.out, mode=args.mode, trajectory=args.trajectory, stages=stages,
                            collection_stage=args.collection_stage)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['status']=='waiting_input': return 2
    return 0 if report['status'] in ('compiled','validated','accepted','rejected','collection_finished') else 1


if __name__ == '__main__':
    raise SystemExit(main())
