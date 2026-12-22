"""Reject incomplete or wrong-step FastWAM weights before mutating the model."""
import torch

def validate_payload(payload, model, required_step=30000):
    if not isinstance(payload, dict) or payload.get('step') != required_step:
        raise ValueError('Expected final checkpoint step 30000')
    if getattr(model, 'proprio_encoder', None) is None:
        raise ValueError('Native joint proprio encoder is required')
    for section, module in [('mot', model.mot), ('proprio_encoder', model.proprio_encoder)]:
        tensors = payload.get(section)
        expected = module.state_dict()
        if not isinstance(tensors, dict) or set(tensors) != set(expected):
            raise ValueError(f'{section}: checkpoint parameter keys differ')
        for name, reference in expected.items():
            value = tensors[name]
            if not isinstance(value, torch.Tensor) or value.shape != reference.shape:
                raise ValueError(f'{section}.{name}: incompatible shape')
            if not torch.isfinite(value).all().item():
                raise ValueError(f'{section}.{name}: nonfinite parameter')
    return payload

def load_final_checkpoint(path, model):
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    validate_payload(payload, model)
    model.mot.load_state_dict(payload['mot'], strict=True)
    model.proprio_encoder.load_state_dict(payload['proprio_encoder'], strict=True)
    return {'step': payload['step'], 'strict': True}
