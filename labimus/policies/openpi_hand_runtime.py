"""H3 extensions through pinned OpenPI tokenizer and WeightLoader protocols."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import logging
import re

import numpy as np

# Only these dimension-dependent leaves change; input bias stays pretrained.
H3_PROJECTIONS = {
    'action_in_proj/kernel': ((32,1024),(56,1024)),
    'action_out_proj/kernel': ((1024,32),(1024,56)),
    'action_out_proj/bias': ((32,),(56,)),
}


@dataclass(frozen=True)
class ExactTokenBudget:
    """Call the official tokenizer and refuse loss of any real prompt/state token."""
    tokenizer: object

    def tokenize(self, prompt, state=None):
        from openpi.models.tokenizer import PaligemmaTokenizer
        if not isinstance(self.tokenizer,PaligemmaTokenizer):
            raise ValueError('Exact token guard requires the pinned official Paligemma tokenizer')
        budget=self.tokenizer._max_len
        if type(budget) is not int or budget<1: raise ValueError('Invalid token budget')
        probe=copy.copy(self.tokenizer);probe._max_len=budget+1
        tokens,mask=probe.tokenize(prompt,state)
        if bool(mask[budget]):
            raise ValueError(f'PI05 prompt/state exceeds token budget{budget}; refusing truncation')
        # The extra probe position is proven padding; retain native values/dtypes.
        return tokens[:budget],mask[:budget]


def merge_h3_base(loaded, reference):
    """Strict shared-weight merge with native initialization at three resized leaves."""
    from flax.traverse_util import flatten_dict,unflatten_dict
    source=flatten_dict(loaded,sep='/');target=flatten_dict(reference,sep='/')
    unknown=set(source)-set(target)
    if unknown: raise ValueError(f'Unexpected base weights: {sorted(unknown)}')
    missing=set(target)-set(source)
    if any(re.fullmatch('.*lora.*',key) is None for key in missing):
        raise ValueError(f'Missing shared base weights: {sorted(missing)}')
    if not set(H3_PROJECTIONS).issubset(source) or not set(H3_PROJECTIONS).issubset(target):
        raise ValueError('Base/reference lacks the three H3 projection leaves')
    result={}
    for key, ref in target.items():
        if key in missing:
            result[key]=ref
        elif key in H3_PROJECTIONS:
            old_shape,new_shape=H3_PROJECTIONS[key]
            if tuple(source[key].shape)!=old_shape or tuple(ref.shape)!=new_shape:
                raise ValueError(f'Unsupported32→56 projection initialization: {key}')
            result[key]=ref
        else:
            value=source[key]
            if value.shape!=ref.shape: raise ValueError(f'Shared weight shape mismatch: {key}')
            # Match official CheckpointWeightLoader reference-dtype conversion.
            result[key]=value.astype(ref.dtype) if value.dtype!=ref.dtype else value
    return unflatten_dict(result,sep='/')


@dataclass(frozen=True)
class H3CheckpointWeightLoader:
    """Initialize H3 from the original32-channel PI05 base, never for resume."""
    params_path: str

    def load(self, params):
        from openpi.models import model
        from openpi.shared import download
        loaded=model.restore_params(download.maybe_download(self.params_path),restore_type=np.ndarray)
        result=merge_h3_base(loaded,params)
        logging.info('PI05 H3 native initialization for dimension-dependent leaves: %s',H3_PROJECTIONS)
        return result
