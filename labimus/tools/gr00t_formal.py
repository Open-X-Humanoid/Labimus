"""Launch the unchanged pinned GR00T Trainer with an explicit training contract."""
import argparse
import contextlib
import json
import os
import math
from pathlib import Path
import sys


def check_metrics(rows,*,start,steps,interval):
    losses=[row for row in rows if 'loss' in row and row.get('step',0)>start]
    actual=[row['step'] for row in losses]
    expected=list(range((start//interval+1)*interval,steps+1,interval))
    if actual!=expected:
        raise ValueError(f'Native metric steps differ: {actual}, expected {expected}')
    for row in losses:
        for key in ['loss','grad_norm','learning_rate']:
            value=row.get(key)
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError(f'Nonfinite or absent native {key} at step{row["step"]}')
    return {'logged_steps':actual,'logged_metrics_finite':True}



def use_local_cosmos_backbone():
    """The checkpoint config still names the Hugging Face repo.

    Native GR00T uses that name when it builds the backbone, so the earlier
    config override never reached the weight load. Point the load at the
    local directory and leave config.model_name unchanged.
    """
    local_env = os.environ.get("LABIMUS_COSMOS_LOCAL_DIR")
    if not local_env:
        return
    local = Path(local_env)
    if not (local / "config.json").is_file():
        raise FileNotFoundError(local)
    hub = "nvidia/Cosmos-Reason2-2B"
    import gr00t.model.modules.qwen3_backbone as backbone
    import gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 as processing
    if getattr(backbone.Qwen3Backbone.__init__, "_labimus_local_cosmos", False):
        return
    original_init = backbone.Qwen3Backbone.__init__

    def init(self, model_name=hub, *args, **kwargs):
        if model_name == hub:
            model_name = str(local)
        return original_init(self, model_name, *args, **kwargs)

    init._labimus_local_cosmos = True
    backbone.Qwen3Backbone.__init__ = init
    original_build = processing.build_processor

    def build(model_name, *args, **kwargs):
        if model_name == hub:
            model_name = str(local)
        return original_build(model_name, *args, **kwargs)

    processing.build_processor = build


def run(spec):
    from labimus.training.gr00t_runtime import (
        build_native_config,preflight,stage_resume,training_contract,inspect_checkpoint,file_hash,native_modalities)
    from gr00t.experiment.experiment import run as native_run
    use_local_cosmos_backbone()

    evidence=preflight(spec)
    cfg=build_native_config(spec)
    output=Path(spec['output'])
    if evidence:
        stage_resume(spec,evidence)
    else:
        output.mkdir(parents=True,exist_ok=False)
    (output/'labimus_training.json').write_text(json.dumps(training_contract(spec,cfg),indent=2)+'\n')
    before=training_contract(spec,cfg)
    with native_modalities(cfg):
        native_run(cfg)
    final=output/f'checkpoint-{spec["steps"]}'
    step,_=inspect_checkpoint(final,spec['steps'],allow_final=True)
    state=json.loads((final/'trainer_state.json').read_text())
    sampling=None
    start=evidence['start_step'] if evidence else 0
    metrics=check_metrics(state['log_history'],start=start,steps=spec['steps'],interval=spec['log_steps'])
    result=dict(backend='gr00t_n1d7',tuning_mode=spec['tuning_mode'],start_step=start,final_step=step,
        checkpoint=str(final),model_verified=False,exact_sample_continuation=False,**metrics,
        processor_sha256={key:file_hash(final/key) for key in ['processor_config.json','statistics.json']})
    if sampling is not None:
        result.update(sampling_state=sampling,sample_sequence_continuation=True)
    (output/'training_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result


def main():
    from labimus.training.launcher import build_plan
    from labimus.tools.train import verify_source
    from labimus.training.gr00t_runtime import preflight
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec-json',required=True)
    parser.add_argument('--runtime-json')
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    if args.runtime_json is not None:
        parser.error("this launcher uses paths from the training config and LABIMUS_ROOT")
    plan=build_plan(json.loads(args.spec_json),Path(__file__).resolve().parents[2])
    verify_source(plan)
    if args.preflight:
        with contextlib.redirect_stdout(sys.stderr):
            evidence=preflight(plan['training_spec'])
        print(json.dumps(evidence))
    else:
        run(plan['training_spec'])


if __name__=='__main__':
    main()
