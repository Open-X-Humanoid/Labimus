"""Apply the frozen task-specific camera channel order only at policy input."""
from __future__ import annotations


class PolicyImageColor:
    def __init__(self, policy, mode="rgb"):
        if mode not in ("rgb", "legacy_bgr"):
            raise ValueError(f"Unsupported policy image color mode: {mode}")
        self._policy = policy
        self._mode = mode

    def __getattr__(self, name):
        return getattr(self._policy, name)

    def get_action(self, env, observation):
        if self._mode == "rgb":
            return self._policy.get_action(env, observation)
        import torch

        cameras = dict(observation["camera_obs"])
        for name, frame in cameras.items():
            if name.endswith("_rgb"):
                if not isinstance(frame, torch.Tensor) or frame.ndim != 4 or frame.shape[-1] != 3:
                    raise ValueError(f"{name} must be a Torch NHWC tensor with three color channels")
                cameras[name] = frame.flip(-1)
        return self._policy.get_action(env, {**observation, "camera_obs": cameras})
