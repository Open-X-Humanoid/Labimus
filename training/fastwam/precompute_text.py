"""Cache exact exported prompts using the official Wan text encoder on CPU."""
import argparse,hashlib,json,os
from pathlib import Path
import torch
from fastwam.models.wan22.helpers.loader import _load_registered_model,_resolve_configs
from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from dataset import PROMPT
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=Path, required=True, help="Prepared Fast-WAM dataset")
parser.add_argument("--model-dir", type=Path, required=True, help="Locally installed Wan model repository root")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_dir.resolve())
os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
cache = args.output
cache.mkdir(parents=True, exist_ok=True)
prompts = set()
for split in ("train", "val"):
    path = args.dataset / split / "index.json"
    if path.is_file():
        prompts.update(PROMPT.format(task=item["prompt"]) for item in json.loads(path.read_text()))
if not prompts:
    parser.error("Dataset has no prompts")
_,text,_,tokenizer_cfg=_resolve_configs(model_id='Wan-AI/Wan2.2-TI2V-5B',tokenizer_model_id='Wan-AI/Wan2.2-TI2V-5B',redirect_common_files=False)
text.download_if_necessary();tokenizer_cfg.download_if_necessary()
# Frozen BF16 weights: strict assignment avoids the upstream FP32 initialization copy.
state=torch.load(text.path,map_location='cpu',weights_only=True,mmap=True)
if len(state)==1:
    for key in ('state_dict','module','model_state'):
        if key in state:state=state[key];break
assert all(isinstance(v,torch.Tensor) and v.dtype==torch.bfloat16 for v in state.values())
with torch.device('meta'):encoder=WanTextEncoder()
encoder.load_state_dict(state,strict=True,assign=True)
assert all(not p.is_meta for p in encoder.parameters())
encoder.eval().requires_grad_(False)
print('STRICT_BF16_ASSIGN_OK',len(state),flush=True)
tokenizer=HuggingfaceTokenizer(name=tokenizer_cfg.path,seq_len=128,clean='whitespace')
with torch.no_grad():
    for prompt in sorted(prompts):
        ids,mask=tokenizer([prompt],return_mask=True,add_special_tokens=True);mask=mask.bool()
        assert not mask.all(),'Prompt truncated at 128 tokens'
        context=encoder(ids,mask)[0].detach().to(dtype=torch.bfloat16).contiguous()
        path=cache/(hashlib.sha256(prompt.encode()).hexdigest()+'.t5_len128.wan22ti2v5b.pt')
        tmp=path.with_suffix('.tmp');torch.save({'context':context,'mask':mask[0].contiguous()},tmp);os.replace(tmp,path)
        print('CACHED',prompt,flush=True)
