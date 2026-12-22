"""Run existing collection/evaluation entry points and validate replay evidence."""
from pathlib import Path
import json
import subprocess
import sys
from benchmark.sop_pipeline.task_bundle import load_bundle, sha256, write_json

ROOT=Path(__file__).resolve().parents[2]


def build_command(mode,bundle,*,python=sys.executable,extra=(),results_out=None,trajectory=None):
    root=Path(bundle).resolve();m=load_bundle(root)
    extra=list(extra)
    if extra[:1]==['--']:extra=extra[1:]
    reserved={'--sop_bundle','--atomic_step','--episode_length_s','--task','--scene_id',
              '--robot_init_position','--robot_init_orientation','--initial_robot_state_json',
              '--language_instruction','--hand','--tianyi2_task_name','--benchmark_task_name',
              '--results_out','--episodes_out','--csv_out','--replay_hdf5'}
    if mode=='collect':reserved|={'--robot', '--initial_left_arm', '--initial_right_arm', '--initial_left_hand', '--initial_right_hand', '--tiansuo_initial_robot_pos'}
    if any(arg.split('=')[0] in reserved for arg in extra):raise ValueError('reserved bundle arguments cannot be overridden')
    if mode=='collect':
        return [python,'-m','benchmark.collection.launcher','--robot',m['robot'],
                '--task',str(root/'collection.toml'),'--scene_id',m['scene_id'],*extra]
    if mode not in ('evaluate','replay','validate-live'):raise ValueError('unknown launch mode')
    if results_out is None:raise ValueError('--results-out is required; results are kept outside the immutable bundle')
    results=Path(results_out).resolve()
    if results.is_relative_to(root):raise ValueError('results must be outside bundle')
    if results.exists():raise FileExistsError(results)
    command=[python,str(ROOT/'benchmark/scripts/eval_tianyi2.py'),'--sop_bundle',str(root),
             '--results_out',str(results)]
    if mode=='validate-live': command+=['--sop_validate_only']
    if mode=='replay':
        if any(arg.split('=')[0] in {'--policy','--num_episodes'} for arg in extra):raise ValueError('reserved replay arguments cannot be overridden')
        if trajectory is None or not Path(trajectory).is_file():raise ValueError('replay trajectory does not exist')
        command+=['--policy','replay_hdf5','--replay_hdf5',str(Path(trajectory).resolve()),'--num_episodes','1']
    from benchmark.collection.config_loader import load_task_config
    config=load_task_config(root/'collection.toml')
    spawn=config.robots[m['robot']]['spawn']
    return command+extra+['tianyi2_data_collection',
                         '--robot_init_position',*map(str,spawn['position']),
                         '--robot_init_orientation',*map(str,spawn['orientation_deg'])]


def replay_report(bundle,result):
    root=Path(bundle).resolve();load_bundle(root)
    identity=sha256(root/'manifest.json')
    rows=result.get('episodes')
    if result.get('sop_bundle_hash') != identity or not isinstance(rows,list) or len(rows)!=1:
        raise ValueError('replay identity or episode count mismatch')
    if result.get('num_episodes')!=1 or rows[0].get('sop_bundle_hash')!=identity:
        raise ValueError('replay episode identity mismatch')
    if type(rows[0].get('success')) is not bool:raise ValueError('replay lacks boolean completion result')
    return dict(schema_version=1,bundle_hash=identity,status='accepted' if rows[0]['success'] else 'rejected',
                basis='existing_task_success_detector',episodes=rows,
                note='Task success only; this report does not certify additional trajectory quality checks.')


def run_replay(command,bundle,results_out):
    result_path=Path(results_out).resolve()
    report_path=result_path.with_suffix('.validation.json')
    if report_path.exists():raise FileExistsError(report_path)
    result_path.parent.mkdir(parents=True,exist_ok=True)
    run=subprocess.run(command,check=False,cwd=ROOT)
    if run.returncode:
        write_json(report_path,dict(status='runtime_error',returncode=run.returncode,bundle_hash=sha256(Path(bundle)/'manifest.json')))
        return run.returncode
    report=replay_report(bundle,json.loads(result_path.read_text()))
    write_json(report_path,report)
    return 0 if report['status']=='accepted' else 1
