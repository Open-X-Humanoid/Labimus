"""Unified, explicit training dispatch; backend exit is not model acceptance."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def verify_source(plan):
    from labimus.training.verify_installed import PUBLIC_LEROBOT_REVISION

    source=plan['source']
    allowed_revisions = {source['revision']}
    if source['kind']=='git':
        path=source['path']
        revision=subprocess.check_output(['git','-C',path,'rev-parse','HEAD'],text=True).strip()
        changed=subprocess.check_output(['git','-C',path,'status','--porcelain','--untracked-files=no'],text=True).strip()
        if changed:raise ValueError('Backend source has tracked modifications')
    elif source['kind']=='installed':
        env={**os.environ, **plan.get('env', {})}
        command=[source.get('python',plan['argv'][0]),'-m','labimus.training.verify_installed',
                 '--package',source.get('package','lerobot'),'--revision',source['revision']]
        if plan['profile'] == 'formal' and plan['policy'] in ('act', 'dp'):
            command.append('--allow-public-lerobot')
            allowed_revisions.add(PUBLIC_LEROBOT_REVISION)
        result=subprocess.run(command,cwd=plan.get('cwd'),env=env,text=True,capture_output=True)
        if result.returncode:
            raise ValueError('Installed backend source integrity check failed: '+result.stderr.strip())
        revision=json.loads(result.stdout)['revision']
    else:
        raise ValueError('Unknown backend provenance kind')
    if revision not in allowed_revisions:
        raise ValueError(f'Backend source revision mismatch: expected {source["revision"]}, got {revision}')
    return revision


def preflight(plan):
    output=Path(plan['output'])
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing existing output: {output}')
    python=Path(plan['argv'][0])
    if not python.is_file() or not os.access(python,os.X_OK):
        raise FileNotFoundError(f'Backend interpreter is not executable: {python}')
    if not Path(plan['cwd']).is_dir():raise FileNotFoundError(plan['cwd'])
    for value in plan['required_paths']:
        if not Path(value).exists():raise FileNotFoundError(value)
    plan['source']['revision'] = verify_source(plan)
    if plan['policy'] in ('pi05','gr00t') and plan['profile']=='formal':
        result=subprocess.run(plan.get('preflight_argv',plan['argv'])+['--preflight'],cwd=plan['cwd'],
            env={**os.environ,**plan['env'],'JAX_PLATFORMS':'cpu'},text=True,capture_output=True)
        if result.returncode:
            raise ValueError(plan['policy']+' preflight failed: '+result.stderr.strip())
        return json.loads(result.stdout)
    if 'resume' in plan:
        from labimus.training.lerobot_resume import validate_resume
        return validate_resume(plan)
    return None


def launch(plan):
    resume_state=preflight(plan)
    output=Path(plan['output'])
    record_path=output.with_name(output.name+'.launch.json')
    record_path.parent.mkdir(parents=True,exist_ok=True)
    record={'plan':plan,'started_at_utc':datetime.now(timezone.utc).isoformat(),
            'status':'starting','model_verified':False}
    if resume_state is not None:
        record['resume_state']=resume_state
    # Exclusive creation prevents two launcher instances owning the same run.
    with record_path.open('x',encoding='utf-8') as file:
        json.dump(record,file,indent=2);file.write('\n')
    env=os.environ.copy()
    env.update(plan['env'])
    try:
        result=subprocess.run(plan['argv'],cwd=plan['cwd'],env=env,check=False)
        code=result.returncode
        record.update(status='backend_exited' if code==0 else 'backend_failed',backend_exit_code=code)
        if code==0 and plan['profile']=='formal':
            from labimus.training.checkpoint_acceptance import write_acceptance
            try:
                path=write_acceptance(plan)
                record['checkpoint_integrity']={'status':'passed','record':str(path)}
            except Exception as exc:
                code=1
                record.update(status='checkpoint_verification_failed',checkpoint_integrity={
                    'status':'failed','error_type':type(exc).__name__,'error':str(exc)})

    except BaseException as exc:
        record.update(status='launcher_failed',error_type=type(exc).__name__)
        raise
    finally:
        record['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        record_path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    return code


def main():
    import yaml
    from labimus.training.launcher import build_plan
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    with args.config.open(encoding='utf-8') as stream:config=yaml.safe_load(stream)
    try:
        plan=build_plan(config,Path(__file__).resolve().parents[2])
        if args.dry_run:
            print(json.dumps(plan,indent=2))
            return 0
        return launch(plan)
    except (ValueError,FileNotFoundError,FileExistsError,NotImplementedError) as exc:
        parser.error(str(exc))

if __name__=='__main__':
    sys.exit(main())
