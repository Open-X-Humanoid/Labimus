"""Frozen adapters for existing test-machine evaluators.

This adapter preserves native scoring code, including held-object reset and 108 ABC.
It does not pretend these evaluators are the generic TOML scorer. Collection and
text-generation acceptance remain separate coverage gates.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess

TASK_IDS=('101-A','101-D','109','108-A','103-A','106-A','101-B','106-D','106-B','101','106','108')
DURATIONS=dict(zip(TASK_IDS,(25,25,10,10,10,10,10,30,30,60,60,60)))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def option(argv,key):
    if argv.count(key)!=1:raise ValueError(f'expected exactly one {key}')
    index=argv.index(key)
    if index+1>=len(argv):raise ValueError(f'missing {key} value')
    return argv[index+1]


def replace(argv,key,value):
    result=list(argv)
    if key in result:result[result.index(key)+1]=str(value)
    else:
        index=result.index('tianyi2_data_collection') if 'tianyi2_data_collection' in result else len(result)
        result[index:index]=[key,str(value)]
    return result


def compile_deployed(task_id,source,out):
    if task_id not in TASK_IDS:raise ValueError('unknown benchmark task')
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    job=copy.deepcopy(source['job'])
    argv=job['argv']
    if not isinstance(argv,list) or not all(isinstance(x,str) for x in argv):raise ValueError('argv must be strings')
    if argv.count('{results_out}')!=1:raise ValueError('one output placeholder required')
    if '--num_episodes' not in argv:
        argv=replace(argv,'--num_episodes','1')
    option(argv,'--policy');option(argv,'--num_episodes');option(argv,'--scene_id')
    if option(argv,'--num_episodes')!='1':raise ValueError('one scene/episode per adapter run')
    expected_step=job.get('expected',{}).get('atomic_step')
    if expected_step is not None and option(argv,'--atomic_step')!=expected_step:
        raise ValueError('command atomic_step differs from native contract')
    scope_steps={'101-A':'open_balance_door','101-D':'press_tare','101-B':'place_weigh_boat',
                 '106-A':'grasp_pipette','106-B':'press_button_aspirate','106-D':'place_pipette_back',
                 '108-A':'grasp_flask_left'}
    if task_id in scope_steps and '--atomic_step' in argv and option(argv,'--atomic_step')!=scope_steps[task_id]:
        raise ValueError('command atomic_step differs from suite task')
    duration=float(option(argv,'--episode_length_s'))
    if task_id!='106' and duration!=DURATIONS[task_id]:raise ValueError('duration conflicts with user scope')
    job['argv']=replace(argv,'--episode_length_s',DURATIONS[task_id])
    files=dict(source.get('current_files',{}))
    for path,expected in files.items():
        if not Path(path).is_file() or sha(path)!=expected:
            raise ValueError(f'exported source hash mismatch: {path}')
    for arg in argv:
        p=Path(arg)
        if p.is_absolute() and p.is_file() and p.suffix in ('.py','.json','.toml'):
            files[str(p)]=sha(p)
    if '--task' in argv:
        catalog=Path(option(argv,'--task'))
        if not catalog.is_absolute():catalog=Path(job['cwd'])/catalog
        entries=json.loads(catalog.read_text())
        reference=entries[option(argv,'--scene_id')]
        reference=reference[0] if isinstance(reference,list) else reference
        reference=(catalog.parent/reference).resolve()
        for f in (catalog,reference,reference.with_suffix('.json')):
            if not f.is_file():raise ValueError(f'missing scene resource: {f}')
            files[str(f)]=sha(f)
    # Pin code and small configuration under import roots, excluding models/assets.
    for root in job.get('env',{}).get('PYTHONPATH','').split(os.pathsep):
        if not root:continue
        p=Path(root)
        for sub in ('benchmark/evaluation','benchmark/collection','benchmark/configs','benchmark/envs','benchmark/scenes','benchmark/adapters','benchmark/policies','benchmark/workflow','benchmark/tasks','benchmark/utils','labimus/adapters','labimus/evaluation','labimus/policies','labimus/bridge','labimus/interfaces'):
            base=p/sub
            if base.is_dir():
                for f in base.rglob('*'):
                    if f.is_file() and ((f.suffix in ('.py','.json','.toml') and f.stat().st_size<2000000) or any(part.endswith('_materials') for part in f.parts)):
                        files[str(f)]=sha(f)
    for path,expected in files.items():
        if not Path(path).is_file() or sha(path)!=expected:raise ValueError(f'source hash mismatch: {path}')
    m=dict(schema_version='deployed-v1',task_id=task_id,duration_s=DURATIONS[task_id],
           mode='workflow' if task_id in ('101','106','108') else 'atomic',
           job=job,resources=files,source_manifest=source['source_manifest'],
           source_manifest_sha256=source['source_manifest_sha256'],
           duration_override={'from':duration,'to':60,'reason':'user requested 106 60s'} if task_id=='106' else None,
           coverage={'native_entry':'pinned','collection':'not_adapted','sop_text':'not_verified',
                     'runtime':'not_run','replay':'not_run'},
           limitation='Pins evaluator code/configuration, not the complete transitive USD asset graph.')
    out.mkdir(parents=True)
    write(out/'manifest.json',m)
    return out


def load_deployed(bundle):
    m=json.loads((Path(bundle)/'manifest.json').read_text())
    if m.get('schema_version')!='deployed-v1':raise ValueError('not a deployed bundle')
    if m['task_id'] not in TASK_IDS or m['duration_s']!=DURATIONS[m['task_id']]:raise ValueError('invalid task duration')
    if float(option(m['job']['argv'],'--episode_length_s'))!=m['duration_s']:raise ValueError('command duration mismatch')
    for path,expected in m['resources'].items():
        if not Path(path).is_file() or sha(path)!=expected:raise ValueError(f'deployed resource hash mismatch: {path}')
    return m


def prepare_run(bundle,out,*,mode='evaluate',trajectory=None,record_video=False):
    m=load_deployed(bundle)
    if mode not in ('evaluate','smoke','replay'):raise ValueError('unknown run mode')
    out=Path(out).resolve()
    if out.is_relative_to(Path(bundle).resolve()):raise ValueError('output must be outside bundle')
    if out.exists():raise FileExistsError(out)
    argv=list(m['job']['argv'])
    if record_video:
        argv=replace(argv,'--videos_out',out/'videos')
    if mode in ('smoke','replay'):
        # Model options must not load a checkpoint or constrain non-model replay.
        scalar={'--model_path','--remote_checkpoint_id','--policy_rng_seed','--action_horizon'}
        clean=[];i=0
        while i<len(argv):
            if argv[i] in scalar:i+=2;continue
            if argv[i] in ('--temporal_agg','--no-temporal_agg'):i+=1;continue
            clean.append(argv[i]);i+=1
        argv=replace(clean,'--policy','zero_action' if mode=='smoke' else 'replay_hdf5')
    trajectory_evidence=None
    if mode=='replay':
        if trajectory is None or not Path(trajectory).is_file():raise ValueError('trajectory required')
        from .replay_input import inspect_trajectory
        trajectory_evidence=inspect_trajectory(trajectory,hand=option(argv,'--hand'),
                                               task_id=m['task_id'],expected=m['job'].get('expected',{}))
        argv=replace(argv,'--replay_hdf5',Path(trajectory).resolve())
    if '--headless' not in argv:
        index=argv.index('tianyi2_data_collection') if 'tianyi2_data_collection' in argv else len(argv)
        argv.insert(index,'--headless')
    # Every output gets a new directory, keeping native sidecars away from originals.
    argv=[x.replace('{results_out}',str(out/'result.json')).replace('{attempt_dir}',str(out)) for x in argv]
    for flag in ('--episodes_out','--csv_out','--videos_out'):
        if flag in argv:argv=replace(argv,flag,out/{'--episodes_out':'episodes.jsonl','--csv_out':'episodes.csv','--videos_out':'videos'}[flag])
    if any('{' in x or '}' in x for x in argv):raise ValueError('unresolved command placeholder')
    run=dict(bundle=str(Path(bundle).resolve()),bundle_hash=sha(Path(bundle)/'manifest.json'),
             task_id=m['task_id'],mode=mode,argv=argv,cwd=m['job']['cwd'],env=m['job'].get('env',{}))
    if trajectory_evidence is not None:run['trajectory']=trajectory_evidence
    out.mkdir(parents=True)
    write(out/'request.json',run)
    return run


def normalize_result(manifest,result,mode):
    if result.get('status') in ('invalid','error','runtime_error'):
        raise ValueError(f"native infrastructure failure: {result.get('runtime_error') or result.get('reason') or result['status']}")
    rows=result.get('episodes')
    if rows is None:
        if type(result.get('success')) is not bool:raise ValueError('native result missing success evidence')
        rows=[result]
    if not isinstance(rows,list) or len(rows)!=1:raise ValueError('expected one native episode')
    row=rows[0]
    if type(row.get('success')) is not bool:raise ValueError('missing native boolean success')
    expected=manifest['job'].get('expected',{})
    for key in ('scene_id','seed','task','atomic_step','held_start_reference_sha256'):
        observed=row.get(key,result.get(key))
        if key in expected and observed!=expected[key]:raise ValueError(f'native {key} mismatch')
    duration=result.get('episode_length_s',result.get('time_limit_s'))
    if duration is None or float(duration)!=manifest['duration_s']:raise ValueError('native duration mismatch')
    status='runtime_completed' if mode=='smoke' else ('accepted' if row['success'] else 'rejected')
    return dict(status=status,native_success=row['success'],mode=mode,
                basis='unchanged_native_evaluator',task_id=manifest['task_id'])


def execute(bundle,out,*,mode='evaluate',trajectory=None,timeout=900,record_video=False):
    run=prepare_run(bundle,out,mode=mode,trajectory=trajectory,record_video=record_video)
    out=Path(out);m=load_deployed(bundle)
    env=os.environ.copy();env.update(run['env']);env['PYTHONDONTWRITEBYTECODE']='1'
    report={'status':'runtime_error','mode':mode,'bundle_hash':run['bundle_hash']}
    try:
        with (out/'stdout.log').open('w') as log:
            proc=subprocess.run(run['argv'],cwd=run['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        report['returncode']=proc.returncode
        if proc.returncode==0:
            report['native_result_sha256']=sha(out/'result.json')
            report.update(normalize_result(m,json.loads((out/'result.json').read_text()),mode))
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:report['error']=str(exc)
    log_path=out/'stdout.log'
    if log_path.is_file():
        report['stdout_sha256']=sha(log_path)
        if report['status']=='runtime_error':
            with log_path.open('rb') as log:
                log.seek(max(0,log_path.stat().st_size-8192))
                report['diagnostic_tail']=log.read().decode('utf-8',errors='replace')
    write(out/'validation.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('compile-suite');p.add_argument('sources',type=Path);p.add_argument('out',type=Path)
    p=sub.add_parser('run');p.add_argument('bundle',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('evaluate','smoke','replay'),default='smoke')
    p.add_argument('--trajectory',type=Path);p.add_argument('--timeout',type=int,default=900)
    p.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.command=='compile-suite':
        sources=json.loads(args.sources.read_text())
        if set(sources)!=set(TASK_IDS):raise ValueError('suite must contain exactly nine atomic and three workflow tasks')
        if args.out.exists():raise FileExistsError(args.out)
        report={}
        for task in TASK_IDS:
            try:
                b=compile_deployed(task,sources[task],args.out/task)
                report[task]={'bundle':str(b),'status':'compiled'}
            except (OSError,ValueError) as exc:report[task]={'status':'blocked','error':str(exc)}
        args.out.mkdir(parents=True,exist_ok=True);write(args.out/'coverage.json',report)
        print(json.dumps(report,indent=2))
        return int(any(x['status']!='compiled' for x in report.values()))
    if args.prepare_only:
        print(json.dumps(prepare_run(args.bundle,args.out,mode=args.mode,trajectory=args.trajectory),indent=2));return 0
    report=execute(args.bundle,args.out,mode=args.mode,trajectory=args.trajectory,timeout=args.timeout)
    print(json.dumps(report,indent=2))
    return int(report['status'] not in ('runtime_completed','accepted'))

if __name__=='__main__':raise SystemExit(main())
