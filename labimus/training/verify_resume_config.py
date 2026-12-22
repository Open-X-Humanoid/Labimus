"""Compare saved training behavior with a fresh native configuration.

Invoked under the verified backend interpreter. It only parses configuration;
it neither creates a policy/dataset nor modifies checkpoint files.
"""
import json
from pathlib import Path
import sys


def verify(request):
    import draccus
    from lerobot.configs.train import TrainPipelineConfig
    # Register native policy choices without instantiating a model.
    from lerobot.policies.act.configuration_act import ACTConfig  # noqa: F401
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: F401

    pretrained=Path(request['checkpoint'])/'pretrained_model'
    saved=json.loads((pretrained/'train_config.json').read_text())
    model=json.loads((pretrained/'config.json').read_text())
    policy=saved['policy'].copy()
    family=policy.pop('type')
    # Native standalone policy JSON omits the registered choice discriminator.
    if model.get('type',family)!=family:
        raise ValueError('Checkpoint policy type is inconsistent')
    model.pop('type',None)
    if policy!=model:
        raise ValueError('Checkpoint config.json and train_config.policy disagree')

    expected=draccus.parse(TrainPipelineConfig,args=request['fresh_argv'][3:])
    expected.validate()
    # Native __post_init__ may fall back to CPU when preflight has no GPU.
    # CUDA visibility is a runtime check, not a reason to accept a CPU contract.
    expected.policy.device='cuda'
    expected=expected.to_dict()
    # These fields are runtime/output metadata, or inferred dataset dimensions.
    # Feature dictionaries must still agree between the two saved configs above.
    for config in [saved,expected]:
        for name in ['output_dir','resume','checkpoint_path','job_name']:
            config.pop(name,None)
        for name in ['pretrained_path','input_features','output_features']:
            config['policy'].pop(name,None)
    if saved!=expected:
        fields=sorted(k for k in saved.keys()|expected.keys() if saved.get(k)!=expected.get(k))
        raise ValueError('Saved settings differ from the supported native configuration: '+', '.join(fields))


def main():
    try:
        verify(json.load(sys.stdin))
    except (ValueError,KeyError,TypeError,OSError) as exc:
        print(str(exc),file=sys.stderr)
        return 1
    print(json.dumps({'native_resume_configuration_verified':True}))
    return 0


if __name__=='__main__':
    sys.exit(main())
