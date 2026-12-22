"""Read-only validation and provenance for native ACT/DP checkpoint resume."""
import hashlib
import json
import os
from pathlib import Path
import subprocess


def _sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_resume(plan):
    resume=plan['resume']
    checkpoint=Path(resume['checkpoint']).resolve()
    pretrained=checkpoint/'pretrained_model'
    config=json.loads((pretrained/'train_config.json').read_text())
    from labimus.training.image_contract import validate_saved_image_contract
    validate_saved_image_contract(
        json.loads((pretrained/'policy_preprocessor.json').read_text()),
        config['policy'], resume.get('image_size'))
    for dotted,expected in resume['expected_config'].items():
        actual=config
        for component in dotted.split('.'):
            if not isinstance(actual,dict) or component not in actual:
                raise ValueError(f'Resume configuration missing {dotted}')
            actual=actual[component]
        if actual!=expected or (type(expected) is bool and type(actual) is not bool):
            raise ValueError(f'Resume configuration conflicts with requested {dotted}')
    step=json.loads((checkpoint/'training_state/training_step.json').read_text()).get('step')
    if type(step) is not int or not 0 < step < config['steps']:
        raise ValueError('Resume checkpoint step must be strictly inside the original training budget')
    if Path(plan['output']).resolve()==Path(config['output_dir']).resolve():
        raise ValueError('Resume requires a fresh output directory, preserving the original run')
    inputs=set()
    for value in plan['required_paths']:
        path=Path(value)
        if not path.is_relative_to(checkpoint):
            continue
        resolved=path.resolve()
        if not resolved.is_relative_to(checkpoint) or not resolved.is_file():
            raise ValueError('Required resume state must be a file inside the checkpoint')
        inputs.add(resolved)
    for name in ['policy_preprocessor.json','policy_postprocessor.json']:
        processor=json.loads((pretrained/name).read_text())
        for item in processor['steps']:
            state_file=item.get('state_file')
            if state_file is None:
                continue
            if not isinstance(state_file,str) or not state_file or Path(state_file).name!=state_file:
                raise ValueError('Processor state must name a checkpoint-local file')
            path=(pretrained/state_file).resolve()
            if not path.is_relative_to(pretrained.resolve()) or not path.is_file():
                raise ValueError('Missing or invalid processor state file in resume checkpoint')
            inputs.add(path)
    result=subprocess.run(
        [plan['source']['python'],'-m','labimus.training.verify_resume_config'],
        input=json.dumps({'checkpoint':str(checkpoint),'fresh_argv':resume['fresh_argv']}),
        cwd=plan['cwd'],env={**os.environ,**plan.get('env',{})},text=True,capture_output=True,
    )
    if result.returncode:
        raise ValueError('Native resume configuration check failed: '+result.stderr.strip())
    return {'mode':'native_state','start_step':step,'target_step':config['steps'],
            'exact_sample_continuation':False,'checkpoint':str(checkpoint),
            'source_files':[{'path':str(path),'sha256':_sha256(path)} for path in sorted(inputs)]}
