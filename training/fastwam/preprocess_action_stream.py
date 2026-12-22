"""Official interpolation, one input tensor at a time; no model-weight initialization."""
import argparse,json,os,sys
from pathlib import Path
import torch
from safetensors import safe_open
from omegaconf import OmegaConf
from fastwam.models.wan22.action_dit import ActionDiT
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", type=Path, required=True, help="Official Fast-WAM checkout")
parser.add_argument("--wan", type=Path, required=True, help="Wan checkpoint directory containing the weight index")
parser.add_argument("--config", type=Path, required=True, help="YAML with video_dit_config and action_dit_config")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
sys.path.insert(0, str(args.backend.resolve()))
from scripts.preprocess_action_dit_backbone import _resize_tensor_to_shape
cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
ac=cfg['action_dit_config'];vc=cfg['video_dit_config']
assert all(ac[k]==vc[k] for k in ['num_heads','attn_head_dim','num_layers'])
with torch.device('meta'):model=ActionDiT(**ac)
state=model.state_dict();keys=sorted(ActionDiT.backbone_key_set(state.keys()))
wan=args.wan
index=json.loads((wan/'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
assert set(keys)<=set(index)
out={};copied=interpolated=0
for key in keys:
    with safe_open(wan/index[key],framework='pt',device='cpu') as f:src=f.get_tensor(key).to(torch.float32)
    shape=tuple(state[key].shape)
    if tuple(src.shape)==shape:value=src;copied+=1
    else:
        value=_resize_tensor_to_shape(src,shape)
        if src.ndim>=2 and src.shape[-1]!=shape[-1]:value=value.float()*(float(src.shape[-1])/float(shape[-1]))**.5
        interpolated+=1
    assert value.shape==state[key].shape and torch.isfinite(value).all()
    out[key]=value.detach().to(dtype=torch.float32,device='cpu').contiguous()
    if len(out)%50==0:print('CONVERTED',len(out),'/',len(keys),flush=True)
payload={'policy':{'skip_prefixes':list(ActionDiT.ACTION_BACKBONE_SKIP_PREFIXES),'alpha_scaling':True,'interpolation':'sequential_1d_linear_align_corners_true'},'backbone_state_dict':out,'meta':{k:ac[k] for k in ['hidden_dim','ffn_dim','num_layers','num_heads','attn_head_dim','text_dim','freq_dim','eps']}}
path=args.output
path.parent.mkdir(parents=True, exist_ok=True)
tmp=path.with_suffix('.tmp');torch.save(payload,tmp);os.replace(tmp,path)
print('SAVED',path,'copied',copied,'interpolated',interpolated,flush=True)
