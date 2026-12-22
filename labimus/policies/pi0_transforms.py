"""TianYi2 transforms adapted from the user's pi0_transforms.py.

Shared by training and serving: absolute joint positions in canonical order
LA7, LH6, RA7, RH6. Official OpenPI handles resize, normalization and padding.
No delta conversion is performed here. These classes need only NumPy.
"""
from dataclasses import dataclass

import numpy as np

ACTION_DIM = STATE_DIM = 26
PI0_IMAGE_SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _parse_image(image):
    image = _array(image)
    if image.ndim != 3:
        raise ValueError("RGB image must have three axes")
    if image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3 or min(image.shape) < 1:
        raise ValueError("Expected a nonempty CHW or HWC RGB image")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Floating point RGB must be finite and in [0,1]")
        image = (image * 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError("RGB must be uint8 or floating point in [0,1]")
    return np.ascontiguousarray(image)


def _joints(value, *, chunk=False, dimension=26):
    array = _array(value).astype(np.float32)
    if array.ndim != (2 if chunk else 1) or array.shape[-1] != dimension:
        raise ValueError(f"Expected (H,{dimension}) actions or ({dimension},) state")
    if not array.size or not np.isfinite(array).all():
        raise ValueError("Joint values must be nonempty and finite")
    return array


@dataclass(frozen=True)
class TianyiInputs:
    model_type: object = None
    camera_names: tuple = ("camera_head",)
    action_dim: int = 32

    def __call__(self, data):
        if not 1 <= len(self.camera_names) <= 3 or len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("Choose one to three distinct cameras in model slot order")
        variant = getattr(self.model_type, "value", self.model_type)
        if variant not in (None, "pi0", "pi05", "pi0_fast"):
            raise ValueError(f"Unsupported OpenPI model type: {variant}")
        frames = [_parse_image(data["images"][key]) for key in self.camera_names]
        images, masks = {}, {}
        for index, slot in enumerate(PI0_IMAGE_SLOTS):
            present = index < len(frames)
            images[slot] = frames[index] if present else np.zeros_like(frames[0])
            masks[slot] = np.bool_(present or variant == "pi0_fast")
        state_dim = 26 if self.action_dim == 32 else self.action_dim
        if state_dim not in (26, 56):
            raise ValueError("OpenPI TianYi2 action dimension must be 32 (padded H2) or 56 (H3)")
        result = {"state": _joints(data["state"], dimension=state_dim), "image": images, "image_mask": masks}
        if "actions" in data:
            result["actions"] = _joints(data["actions"], chunk=True, dimension=state_dim)
        if "prompt" in data:
            if not isinstance(data["prompt"], str) or not data["prompt"].strip():
                raise ValueError("Prompt must be a nonempty string")
            result["prompt"] = data["prompt"]
        return result


@dataclass(frozen=True)
class TianyiOutputs:
    """Remove six known padding dimensions from this embodiment's 32-D head.

Use only with the matching TianYi2 training configuration and norm statistics,
after OpenPI Unnormalize. This is not a mapping for arbitrary checkpoints.
"""

    action_dim: int = 32

    def __call__(self, data):
        actions = _array(data["actions"]).astype(np.float32)
        if self.action_dim not in (32, 56) or actions.ndim != 2 or actions.shape[1] != self.action_dim or not actions.size:
            raise ValueError(f"Expected an unbatched (H,{self.action_dim}) TianYi2 action chunk")
        if not np.isfinite(actions).all():
            raise ValueError("Model actions must be finite")
        return {"actions": actions[:, :ACTION_DIM].copy() if self.action_dim == 32 else actions.copy()}


def build_tianyi_inputs_cls():
    return TianyiInputs


def build_tianyi_outputs_cls():
    return TianyiOutputs
