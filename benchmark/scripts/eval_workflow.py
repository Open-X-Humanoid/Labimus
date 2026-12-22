#!/usr/bin/env python3
"""Launch one policy for whole workflow episodes, without oracle stage switches."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from benchmark.scripts.eval_atomic import build_command
from labimus.interfaces.config import LabimusConfig
from benchmark.core.paths import subprocess_environment
from labimus.evaluation.artifacts import output_paths, reserve_outputs, validate_outputs, validate_episode_outputs


def build_workflow_command(cfg):
    if cfg.policy not in ('act','dp','pi05','gr00t','lingbot','fastwam'):raise ValueError('Unsupported policy')
    local=cfg.policy in ('act','dp')
    expected='va' if local else 'global_workflow'
    if cfg.language_mode!=expected:raise ValueError(f'{cfg.policy} workflow requires language_mode={expected}')
    if len(cfg.seeds)!=1:raise ValueError('One seed per process is required')
    if cfg.control_frequency_hz!=30 or cfg.inference_frequency_hz is not None:
        raise ValueError('Workflow requires30Hz and native chunk scheduling')
    horizons={'act':100,'dp':16,'pi05':50,'gr00t':16,'lingbot':50,'fastwam':32}
    if cfg.prediction_horizon not in (None,horizons[cfg.policy]):raise ValueError('Unsupported prediction horizon')
    if cfg.execution_horizon>horizons[cfg.policy]:raise ValueError('Execution exceeds prediction horizon')
    if cfg.policy in ('pi05','lingbot') and cfg.execution_horizon != (50 if cfg.policy == 'pi05' else 8):raise ValueError('Remote VLA execution horizon differs')
    if cfg.policy == 'fastwam' and cfg.execution_horizon != 16:raise ValueError('Fast-WAM execution horizon must be 16')
    if local and not cfg.checkpoint:raise ValueError('Local ACT/DP checkpoint is required')
    if not local and cfg.checkpoint is not None:raise ValueError('Remote checkpoint selection belongs to its model server')
    if local:
        saved=json.loads((Path(cfg.checkpoint).expanduser().resolve()/'config.json').read_text())
        expected_type='act' if cfg.policy=='act' else 'diffusion'
        prediction=saved.get('chunk_size' if cfg.policy=='act' else 'horizon')
        if saved.get('type',expected_type)!=expected_type or prediction!=horizons[cfg.policy]:
            raise ValueError('Saved policy family/prediction horizon differs from workflow config')
        actionable=prediction
        if cfg.policy=='dp':
            actionable=saved.get('n_action_steps');observations=saved.get('n_obs_steps')
            if (type(observations) is not int or observations<1 or type(actionable) is not int
                or not 1<=actionable<=prediction-observations+1):
                raise ValueError('Invalid saved DP actionable chunk')
        if cfg.execution_horizon>actionable:raise ValueError('Execution exceeds saved actionable chunk')
    extras=dict(cfg.extras)
    allowed={'scene_id','results_out','csv_out','episode_length_s','language_instruction','initial_robot_state_json',
        'videos_out','temporal_agg','policy_device','remote_host','remote_port','remote_checkpoint_id','fastwam_task_id','robot_init_position','robot_init_orientation','base_mode','hand','paper_procedure'}
    if extras.keys()-allowed:raise ValueError(f'Unsupported workflow extras: {sorted(extras.keys()-allowed)}')
    for key in ('scene_id','results_out'):
        if not isinstance(extras.get(key),str) or not extras[key].strip():raise ValueError(f'{key} is required')
    prompt=extras.get('language_instruction')
    if not local and (not isinstance(prompt,str) or not prompt.strip()):raise ValueError('Explicit global language_instruction required')
    if prompt is not None and (not isinstance(prompt,str) or not prompt.strip()):raise ValueError('Instruction must be nonempty')
    port=extras.get('remote_port', 18200 if cfg.policy=='lingbot' else (19060 if cfg.policy=='fastwam' else (5555 if cfg.policy=='gr00t' else 8000)))
    if type(port) is not int or not 1<=port<=65535:raise ValueError('Invalid remote_port')
    horizon=extras.get('episode_length_s')
    if horizon is not None and (type(horizon) not in (int,float) or not math.isfinite(horizon) or horizon<=0):
        raise ValueError('episode_length_s must be finite and positive')
    # Resolve here rather than inheriting ACT adapter's aggregation-on default.
    temporal=extras.get('temporal_agg',False)
    if type(temporal) is not bool:raise ValueError('temporal_agg must be boolean')
    if temporal and (cfg.policy!='act' or cfg.execution_horizon!=1):
        raise ValueError('Temporal aggregation requires ACT with execution_horizon=1')
    hand=extras.get('hand','h2')
    if hand not in ('h2','h3'):raise ValueError('hand must be h2 or h3')
    if not local:
        from labimus.policies.remote_identity import validate_expected_id
        validate_expected_id(extras.get('remote_checkpoint_id'))
    defaults=dict(csv_out=None,remote_host='127.0.0.1',remote_port=port,
        robot_init_position=('1.446','1.114','0'),robot_init_orientation=('0','0','0'),
        policy_device='cuda',temporal_agg=temporal,hand=hand)
    defaults.update(extras)
    paper_procedure = defaults.pop('paper_procedure', None)
    # The child runs at ROOT; all user output/state paths retain caller-CWD meaning.
    for key in ['results_out','csv_out','videos_out','initial_robot_state_json']:
        if defaults.get(key) is not None:
            if not isinstance(defaults[key],str) or not defaults[key].strip():raise ValueError(f'{key} must be a path')
            defaults[key]=str(Path(defaults[key]).expanduser().resolve())
    for key in ['robot_init_position','robot_init_orientation']:
        value=defaults[key]
        if not isinstance(value,(list,tuple)) or len(value)!=3:raise ValueError(f'{key} needs three numbers')
        try:
            if any(isinstance(v,bool) or not math.isfinite(float(v)) for v in value):raise ValueError(key)
        except (ValueError,TypeError):raise ValueError(f'{key} needs finite numbers')
        defaults[key]=[str(v) for v in value]
    args=argparse.Namespace(policy=cfg.policy,task=cfg.task,checkpoint=cfg.checkpoint,num_episodes=cfg.num_episodes,
        seed=cfg.seeds[0],atomic_step='unused',action_horizon=cfg.execution_horizon,decimation=4,
        **defaults)
    command=build_command(args)
    index=command.index('--atomic_step');del command[index:index+2]
    index=command.index('tianyi2_data_collection')
    options = ['--workflow_language_mode', cfg.language_mode]
    if paper_procedure is not None:
        options += ['--paper_procedure', paper_procedure]
    command[index:index] = options
    return command


def validate_completed_outputs(command,num_episodes):
    """Require complete artifacts plus the workflow-specific reset lifecycle."""
    result=validate_episode_outputs(command,num_episodes,evaluation_mode='workflow')
    if '--remote_checkpoint_id' in command:
        from labimus.policies.remote_identity import validate_result_identity
        validate_result_identity(result,command[command.index('--remote_checkpoint_id')+1])
    lifecycle=result.get('workflow_lifecycle') or {}
    expected=dict(episodes_started=num_episodes,episodes_completed=num_episodes,
        effective_episode_resets=num_episodes,raw_policy_resets=num_episodes+1,
        mid_episode_resets=0,policy_switches=0,oracle_stage_instructions=False)
    if any(lifecycle.get(key)!=value for key,value in expected.items()):
        raise ValueError('Workflow lifecycle did not complete correctly')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--remote_checkpoint_id')
    parser.add_argument('--results_out')
    parser.add_argument('--dry_run',action='store_true')
    args=parser.parse_args(argv)
    reservation=ExitStack()
    try:
        cfg=LabimusConfig.load(args.config);value=cfg.to_dict()
        if args.checkpoint is not None:value['checkpoint']=args.checkpoint
        if args.remote_checkpoint_id is not None:value['extras']['remote_checkpoint_id']=args.remote_checkpoint_id
        if args.results_out is not None:value['extras']['results_out']=args.results_out
        cfg=LabimusConfig(**value);command=build_workflow_command(cfg)
        if args.dry_run:print(shlex.join(command));return 0
        task=Path(cfg.task) if Path(cfg.task).is_absolute() else ROOT/cfg.task
        if not task.is_file():raise FileNotFoundError(task)
        if cfg.policy in ('act','dp') and not (Path(cfg.checkpoint)/'config.json').is_file():
            raise ValueError('Local checkpoint must contain config.json')
        reserved_fds=reservation.enter_context(reserve_outputs(command))
        result=output_paths(command)[0];record_path=result.with_name(result.name+'.launch.json')
        record_path.parent.mkdir(parents=True,exist_ok=True)
        record=dict(mode='workflow',config=cfg.to_dict(),argv=command,
                    started_at_utc=datetime.now(timezone.utc).isoformat(),status='starting')
        with record_path.open('x') as stream:stream.write(json.dumps(record,indent=2)+'\n')
    except (ValueError,OSError) as exc:
        reservation.close()
        parser.error(str(exc))
    env=subprocess_environment(ROOT,os.environ)
    try:
        result=subprocess.run(command,cwd=ROOT,env=env,pass_fds=reserved_fds)
        code=result.returncode
        record.update(status='finished' if code==0 else 'failed',backend_exit_code=code)
        if code==0:
            try:
                validate_completed_outputs(command,cfg.num_episodes)
                record['output_verification']='passed'
            except (ValueError,OSError,TypeError,KeyError,AttributeError) as exc:
                code=1
                record.update(status='output_verification_failed',output_verification='failed',
                              error_type=type(exc).__name__,error=str(exc))
                print(f'Workflow output verification failed: {exc}',file=sys.stderr)
        record['exit_code']=code
        return code
    except BaseException as exc:
        record.update(status='launch_failed',error_type=type(exc).__name__);raise
    finally:
        record['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        try:
            record_path.write_text(json.dumps(record,indent=2)+'\n')
        finally:
            reservation.close()


if __name__=='__main__':raise SystemExit(main())
