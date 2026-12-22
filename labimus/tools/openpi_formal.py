"""Configurable official OpenPI training; runs in the dedicated OpenPI environment."""
import argparse
import contextlib
import dataclasses
import importlib.util
import json
import logging
import math
from pathlib import Path
import re
import sys


@contextlib.contextmanager
def capture_initial_projection(module,path):
    """Observe native initialization before its first update, preserving the state."""
    import numpy as np
    original=module.init_train_state
    def initialize(*args,**kwargs):
        result=original(*args,**kwargs)
        kernel=np.asarray(result[0].params.to_pure_dict()['action_out_proj']['kernel'])
        if kernel.shape!=(1024,56) or not np.isfinite(kernel).all():
            raise ValueError('Expected finite native initial56-wide projection')
        with Path(path).open('xb') as stream:np.save(stream,kernel,allow_pickle=False)
        return result
    module.init_train_state=initialize
    try:yield
    finally:module.init_train_state=original


@contextlib.contextmanager
def native_log(path):
    logger=logging.getLogger()
    handlers,level=list(logger.handlers),logger.level
    with Path(path).open('x') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        handler=logging.StreamHandler(stream)
        logger.handlers=[handler];logger.setLevel(logging.INFO)
        try:
            yield
        finally:
            handler.flush()
            logger.handlers=handlers;logger.setLevel(level)
            handler.close()


def check_metrics(path,start,total,interval):
    records={}
    for index,text in re.findall(r'Step (\d+): ([^\r\n]+)',Path(path).read_text()):
        index=int(index)
        if index in records:raise ValueError('Training log has duplicate step records')
        values=dict(re.findall(r'(loss|grad_norm|param_norm)=([^,\s]+)',text))
        if set(values)!={'loss','grad_norm','param_norm'}:raise ValueError('Incomplete training metrics')
        values={key:float(value) for key,value in values.items()}
        if not all(math.isfinite(v) for v in values.values()):raise ValueError('Training metrics must be finite')
        records[index]=values
    if list(records)!=[i for i in range(start,total) if i%interval==0]:
        raise ValueError('Training log does not match the native update range and logging interval')
    return records


def validate_saved_normalization(saved, training):
    """Compare all values, allowing native JSON number formatting changes."""
    if json.loads(Path(saved).read_text()) != json.loads(Path(training).read_text()):
        raise ValueError('Saved normalization differs from training assets')


def run(spec):
    import numpy as np
    from labimus.tools.openpi_tianyi2 import _openpi_root,_projection,read_training_step
    from labimus.training.openpi_runtime import (
        build_native_config,contract_path,file_hash,preflight,stage_resume,training_contract,
    )
    from labimus.training.openpi_formal import REVISION
    evidence=preflight(spec)
    cfg=build_native_config(spec)
    output=Path(spec['output']);output.mkdir(parents=True,exist_ok=False)
    path=contract_path(cfg);path.parent.mkdir(parents=True,exist_ok=True)
    original_contract=training_contract(spec,cfg)
    path.write_text(json.dumps(original_contract,indent=2)+'\n')
    expanded=cfg.model.action_dim==56
    initial_projection=output/'initial_projection.npy'
    start=0
    if evidence is not None:
        stage_resume(cfg,evidence)
        (output/'resume_source.json').write_text(json.dumps(evidence,indent=2)+'\n')
        start=evidence['start_step']
    root=_openpi_root()
    log=output/'native_train.log'
    print(f'Official OpenPI training log: {log}',flush=True)
    with native_log(log):
        module_spec=importlib.util.spec_from_file_location('labimus_official_openpi_formal_train',root/'scripts/train.py')
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        capture=capture_initial_projection(module,initial_projection) if expanded and evidence is None else contextlib.nullcontext()
        with capture:module.main(cfg)
    metrics=check_metrics(log,start,cfg.num_train_steps,cfg.log_interval)
    checkpoint=cfg.checkpoint_dir/str(cfg.num_train_steps-1)
    step=read_training_step(checkpoint)
    if step!=cfg.num_train_steps:raise ValueError('Final internal checkpoint step differs from target')
    initial=Path(spec['resume_from'])/'params' if evidence is not None else Path(spec['base_params'])
    before=(np.load(initial_projection,allow_pickle=False) if expanded and evidence is None
            else _projection(initial,dimension=cfg.model.action_dim))
    after=_projection(checkpoint/'params',dimension=cfg.model.action_dim)
    if not np.isfinite(after).all() or np.array_equal(before,after):
        raise ValueError('Trainable projection did not update to finite values')
    norm=checkpoint/'assets'/cfg.data.repo_id/'norm_stats.json'
    expected_norm=cfg.assets_dirs/cfg.data.repo_id/'norm_stats.json'
    validate_saved_normalization(norm, expected_norm)
    if training_contract(spec,cfg)!=original_contract:raise ValueError('Training data or assets changed during training')
    manifest=dict(openpi_revision=REVISION,model_config=dataclasses.asdict(cfg.model),
                  contract=cfg.policy_metadata,step=step,asset_id=cfg.data.repo_id,
                  norm_stats_sha256=file_hash(norm),base_params=spec['base_params'],
                  trainable_projection_changed=True,metrics=metrics,
                  training_contract_sha256=file_hash(path),resume_start_step=start,
                  exact_sample_continuation=False)
    if expanded:
        manifest['projection_initialization']='native_fresh_three_resized_projections'
        manifest['projection_reference']=dict(kind='resume_checkpoint' if evidence is not None else 'native_initialization',
            sha256=file_hash(initial_projection) if evidence is None else None)
    with (checkpoint/'labimus_manifest.json').open('x') as stream:
        stream.write(json.dumps(manifest,indent=2)+'\n')
    (output/'training_result.json').write_text(json.dumps(dict(checkpoint=str(checkpoint),
        start_step=start,final_step=step,logged_steps=list(metrics),trainable_projection_changed=True,
        interface_inference_verified=False,exact_sample_continuation=False),indent=2)+'\n')
    print(f'Native training and checkpoint checks passed: {checkpoint}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec-json',required=True)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    from labimus.training.launcher import build_plan
    plan=build_plan(json.loads(args.spec_json),Path(__file__).resolve().parents[2])
    if plan['policy']!='pi05' or plan['profile']!='formal':raise ValueError('Requires pi05 formal configuration')
    spec=plan['training_spec']
    if args.preflight:
        from labimus.training.openpi_runtime import preflight
        with contextlib.redirect_stdout(sys.stderr):
            evidence=preflight(spec)
        print(json.dumps(evidence))
    else:
        run(spec)


if __name__=='__main__':main()
