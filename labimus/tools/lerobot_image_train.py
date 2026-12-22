"""Run the pinned native ACT/DP trainer with a saved full-frame image processor.

The native CLI, forward/loss, optimizer, scheduler, loop and checkpoint code are
unchanged. Two process-local factory hooks declare the resized visual features
and append a serializable processor. Hooks are restored even when training fails.
LABIMUS_IMAGE_SIZE is explicit in the launch plan and launch provenance record.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path

from labimus.training.image_contract import IMAGE_SIZE_ENV, image_size, validate_saved_image_contract


def configure_image_features(cfg, ds_meta, size):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.utils import dataset_to_policy_features

    height, width = image_size(size)
    if cfg.type not in ('act', 'diffusion'):
        raise ValueError('Full-frame image training only supports ACT/DP')
    if cfg.type == 'diffusion' and (cfg.crop_shape is not None or cfg.crop_is_random):
        raise ValueError('Full-frame DP requires crop_shape=null and crop_is_random=false')
    features = dataset_to_policy_features(ds_meta.features)
    # Dataset metadata uses lists; draccus decodes saved shapes as tuples.
    # Normalize representation before comparing a resumed policy's features.
    inputs = {k: PolicyFeature(type=v.type, shape=tuple(v.shape))
              for k, v in features.items() if v.type != FeatureType.ACTION}
    keys = sorted(k for k, v in inputs.items() if v.type == FeatureType.VISUAL)
    if not keys:
        raise ValueError('Dataset has no image features')
    if cfg.input_features and set(cfg.input_features) != set(inputs):
        raise ValueError('Policy input features disagree with the dataset')
    for key in keys:
        channels, h, w = inputs[key].shape
        if channels != 3 or h * width != w * height:
            raise ValueError(f'{key} must be RGB with the requested image aspect ratio')
        inputs[key] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width))
    if cfg.pretrained_path and cfg.input_features != inputs:
        raise ValueError('Checkpoint input features conflict with image_size or dataset')
    cfg.input_features = inputs


@contextmanager
def image_training_factories(trainer, size):
    from lerobot.processor import DeviceProcessorStep, NormalizerProcessorStep
    from labimus.training.lerobot_images import FullFrameResizeStep

    height, width = image_size(size)
    native_policy = trainer.make_policy
    native_processors = trainer.make_pre_post_processors

    def make_policy(*, cfg, ds_meta, **kwargs):
        if kwargs.get('rename_map'):
            raise ValueError('Full-frame ACT/DP training requires canonical dataset feature names')
        configure_image_features(cfg, ds_meta, size)
        return native_policy(cfg=cfg, ds_meta=ds_meta, **kwargs)

    def make_processors(*, policy_cfg, pretrained_path=None, **kwargs):
        pre, post = native_processors(policy_cfg=policy_cfg, pretrained_path=pretrained_path, **kwargs)
        if pretrained_path:
            # Never insert a new resize into an old checkpoint or duplicate it.
            saved = json.loads((Path(pretrained_path) / 'policy_preprocessor.json').read_text())
            policy = {'type': policy_cfg.type, 'input_features': {
                k: {'type': v.type.value, 'shape': list(v.shape)} for k, v in policy_cfg.input_features.items()},
                'crop_shape': getattr(policy_cfg, 'crop_shape', None),
                'crop_is_random': getattr(policy_cfg, 'crop_is_random', None)}
            validate_saved_image_contract(saved, policy, size)
        else:
            if (len(pre.steps) != 4 or not isinstance(pre.steps[2], DeviceProcessorStep)
                    or not isinstance(pre.steps[3], NormalizerProcessorStep)):
                raise ValueError('Pinned native preprocessing order changed; inspect before training')
            # Accelerate may already move training batches to the policy device.
            # Resize after DeviceProcessorStep so inference uses the same device.
            pre.steps.insert(3, FullFrameResizeStep(sorted(policy_cfg.image_features), height, width))
        return pre, post

    trainer.make_policy = make_policy
    trainer.make_pre_post_processors = make_processors
    try:
        yield
    finally:
        trainer.make_policy = native_policy
        trainer.make_pre_post_processors = native_processors


def main():
    from lerobot.scripts import lerobot_train

    size = image_size(json.loads(os.environ[IMAGE_SIZE_ENV]))
    with image_training_factories(lerobot_train, size):
        lerobot_train.main()


if __name__ == '__main__':
    main()
