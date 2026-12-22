"""Local FastWAM inference core. Transport and simulator acceptance are separate."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from .preprocessing import validate_contract, image_from_raw_rgb, normalize_state, denormalize_actions
from .checkpoint_validation import load_final_checkpoint

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_acceptance_contract(dataset_root, task):
    """Load the frozen PFS dataset receipt and its verified inference prompts."""
    root=Path(dataset_root)
    receipt=json.loads((root/'DATA_ACCEPTANCE.json').read_text())
    validate_contract(task,receipt)
    export_hashes=receipt.get('export_hashes')
    if not isinstance(export_hashes,dict):raise ValueError('Missing dataset export hashes')
    required=['train_stats.json','train/index.json']
    if (root/'val/index.json').is_file():required.append('val/index.json')
    for name in required:
        expected=export_hashes.get(name)
        if not isinstance(expected,str) or len(expected)!=64:
            raise ValueError('Missing acceptance hash: '+name)
        if digest(root/name)!=expected:raise ValueError('receipt hash mismatch: '+name)
    prompts=set()
    for split in ('train','val'):
        path=root/split/'index.json'
        if not path.is_file():continue
        for entry in json.loads(path.read_text()):
            prompt=entry.get('prompt')
            if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Invalid dataset prompt')
            prompts.add(prompt)
    if not prompts:raise ValueError('Dataset has no inference prompts')
    return receipt,sorted(prompts)

class NativePolicy:
    def __init__(self, config_path, expected_checkpoint_sha256):
        self.cfg=OmegaConf.load(config_path); c=self.cfg
        if len(expected_checkpoint_sha256)!=64 or digest(c.checkpoint)!=expected_checkpoint_sha256:
            raise ValueError('Checkpoint SHA mismatch')
        self.task=c.task_id
        dataset_root=Path(c.dataset_root)
        self.receipt,prompts=load_acceptance_contract(dataset_root,self.task)
        self.dim=validate_contract(self.task,self.receipt)
        self.stats=json.loads(Path(c.train_stats).read_text())
        if digest(c.train_stats)!=self.receipt['export_hashes']['train_stats.json']:
            raise ValueError('receipt hash mismatch: train_stats.json')
        self.contexts={};self.text_cache_sha256={}
        transfer_path=dataset_root.parent/'TRANSFER_SHA256.json'
        cache_hashes=json.loads(transfer_path.read_text()) if transfer_path.is_file() else None
        for instruction in prompts:
            key=hashlib.sha256(PROMPT.format(task=instruction).encode()).hexdigest()
            cache_path=Path(c.text_cache)/(key+'.t5_len128.wan22ti2v5b.pt')
            cache_sha=digest(cache_path)
            if cache_hashes is not None and cache_sha!=cache_hashes['text_cache/'+cache_path.name]:
                raise ValueError('Text cache SHA mismatch')
            cache=torch.load(cache_path,map_location='cpu',weights_only=True)
            context=cache['context'].clone();mask=cache['mask'].bool()
            if context.shape!=(128,4096) or mask.shape!=(128,):raise ValueError('Text cache shape mismatch')
            context[~mask]=0
            if not torch.isfinite(context).all():raise ValueError('Invalid context')
            self.contexts[instruction]=context
            self.text_cache_sha256[instruction]=cache_sha
        if (c.inference.action_horizon,c.inference.execution_horizon,c.inference.num_inference_steps)!=(32,16,10):
            raise ValueError('Unqualified inference recipe')
        if c.inference.precision!='bf16' or c.model.load_text_encoder:
            raise ValueError('Unqualified precision/text configuration')
        os.environ['DIFFSYNTH_MODEL_BASE_PATH']=c.model_base_path
        os.environ['DIFFSYNTH_SKIP_DOWNLOAD']='true'
        self.model=instantiate(c.model,device='cuda:0',model_dtype=torch.bfloat16)
        self.weight_identity=load_final_checkpoint(c.checkpoint,self.model)
        self.model.eval();self.rng=None
        self.checkpoint_sha256=expected_checkpoint_sha256

    def reset(self, seed):
        if not isinstance(seed,int) or seed<0:raise ValueError('Invalid evaluation seed')
        self.rng=np.random.default_rng(seed)

    @torch.inference_mode()
    def predict_chunk(self, raw_rgb, native_state, joint_names, instruction):
        if self.rng is None:raise ValueError('reset(seed) required before inference')
        if list(joint_names)!=self.receipt['joint_names']:raise ValueError('Joint order mismatch')
        if instruction not in self.contexts:raise ValueError('Instruction not in training text cache')
        image=torch.from_numpy(image_from_raw_rgb(raw_rgb,self.task)).unsqueeze(0)
        proprio=torch.from_numpy(normalize_state(native_state,self.stats['state'])).unsqueeze(0)
        chunk_seed=int(self.rng.integers(0,2**31-1))
        result=self.model.infer_action(prompt=None,input_image=image,action_horizon=32,
            proprio=proprio,context=self.contexts[instruction],context_mask=torch.ones(128,dtype=torch.bool),
            text_cfg_scale=1.0,num_inference_steps=10,seed=chunk_seed,rand_device='cpu',
            tiled=False,compile_action_infer=False)
        action=result['action'].detach().float().cpu().numpy()
        if action.shape!=(32,self.dim):raise ValueError('Unexpected model action shape')
        return denormalize_actions(action,self.stats['action']),chunk_seed
