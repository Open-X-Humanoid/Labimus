"""Lightweight ACT/DP image contract helpers (no model/runtime imports)."""
RESIZE_CLASS = 'labimus.training.lerobot_images.FullFrameResizeStep'
IMAGE_SIZE_ENV = 'LABIMUS_IMAGE_SIZE'


def image_size(value):
    """Validate explicit [height, width]; absence is handled by the caller."""
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(x) is not int or x <= 0 for x in value)):
        raise ValueError('image_size must be [height, width] with positive integers')
    return list(value)


def uses_saved_resize(processor):
    return any(f'{type(step).__module__}.{type(step).__name__}' == RESIZE_CLASS
               for step in getattr(processor, 'steps', ()))


def validate_saved_image_contract(processor, policy, requested_size):
    """Reject an implicit preprocessing change when resuming a checkpoint."""
    steps = [s for s in processor['steps'] if s.get('class') == RESIZE_CLASS]
    if requested_size is None:
        if steps:
            raise ValueError('Resume image_size must explicitly match the saved image processor')
        return
    height, width = image_size(requested_size)
    visuals = {k: v for k, v in policy['input_features'].items() if v['type'] == 'VISUAL'}
    expected = {'image_keys': sorted(visuals), 'height': height, 'width': width}
    if len(steps) != 1 or steps[0].get('config') != expected:
        raise ValueError('Resume image processor conflicts with requested image_size')
    if not visuals or any(list(v['shape']) != [3, height, width] for v in visuals.values()):
        raise ValueError('Saved image features disagree with image_size')
    if policy['type'] == 'diffusion' and (policy.get('crop_shape') is not None
                                        or policy.get('crop_is_random') is not False):
        raise ValueError('Full-frame DP requires crop_shape=null and crop_is_random=false')
