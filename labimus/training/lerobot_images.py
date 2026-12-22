"""Serializable full-frame resize using LeRobot's processor extension API.

This step receives decoded float32 RGB in [0, 1], after device transfer and before
normalization. Both offline batches and simulator frames use this same operation.
It does not crop, pad, alter colors, or modify dataset statistics.
"""
from dataclasses import dataclass
from copy import deepcopy

import torch
import torch.nn.functional as F
from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor import ObservationProcessorStep

from labimus.training.image_contract import image_size


@dataclass
class FullFrameResizeStep(ObservationProcessorStep):
    # No registry alias: native serialization saves/imports the qualified class.
    image_keys: list[str]
    height: int
    width: int

    def __post_init__(self):
        image_size([self.height, self.width])
        if (not isinstance(self.image_keys, list) or not self.image_keys
                or any(not isinstance(k, str) or not k for k in self.image_keys)
                or len(set(self.image_keys)) != len(self.image_keys)):
            raise ValueError('image_keys must be a nonempty list of unique feature names')
        self.image_keys = sorted(self.image_keys)

    def observation(self, observation):
        result = observation.copy()
        for key in self.image_keys:
            value = observation[key]
            if (not isinstance(value, torch.Tensor) or value.ndim not in (3, 4, 5)
                    or value.shape[-3] != 3 or value.dtype != torch.float32):
                raise ValueError(f'{key} requires float32 RGB [..., 3, H, W]')
            h, w = value.shape[-2:]
            if h * self.width != w * self.height:
                raise ValueError(f'{key} aspect ratio differs from image_size; refusing to stretch or crop')
            if (h, w) != (self.height, self.width):
                resized = F.interpolate(value.reshape(-1, 3, h, w),
                                        size=(self.height, self.width), mode='bilinear',
                                        align_corners=False, antialias=True)
                value = resized.reshape(*value.shape[:-2], self.height, self.width)
            result[key] = value
        return result

    def get_config(self):
        # Bilinear + antialias + align_corners=False are fixed class semantics.
        return {'image_keys': self.image_keys, 'height': self.height, 'width': self.width}

    def transform_features(self, features):
        result = deepcopy(features)
        observations = result[PipelineFeatureType.OBSERVATION]
        for key in self.image_keys:
            observations[key] = PolicyFeature(type=observations[key].type,
                                             shape=(3, self.height, self.width))
        return result
