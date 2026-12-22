"""Private adapter over immutable native-joint exports; no changes to upstream."""
import bisect
import hashlib
import io
import json
import tarfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from contract import window_indices

PROMPT='A video recorded from a robot\'s point of view executing the following instruction: {task}'

def latent_safe_mask(pad):
    if len(pad)!=9 or pad[0]:raise ValueError('Expected valid first frame and nine video frames')
    return [False]+[any(pad[1+i:5+i]) for i in (0,4) for _ in range(4)]

def normalize(x, stats):
    lo=np.asarray(stats['min'],dtype=np.float32)
    span=np.asarray(stats['max'],dtype=np.float32)-lo
    span=np.where(span<1e-4,2.,span)
    # Native min-max maps constant dimensions to zero (not -1).
    offset=np.where(np.asarray(stats['max'])-lo<1e-4,-lo,-1.-lo*2/span)
    return np.clip(x*2/span+offset,-5.,5.).astype(np.float32)

class ArenaDataset(Dataset):
    def __init__(self,root,split,text_cache):
        self.root=Path(root);self.split=self.root/split;self.text_cache=Path(text_cache)
        self.receipt=json.loads((self.root/'DATA_ACCEPTANCE.json').read_text())
        self.episodes=json.loads((self.split/'index.json').read_text())
        self.stats=json.loads((self.root/'train_stats.json').read_text())
        self.ends=np.cumsum([e['length'] for e in self.episodes]).tolist()
        self.arrays={};self.contexts={}
        for e in self.episodes:
            prompt=PROMPT.format(task=e['prompt'])
            filename=hashlib.sha256(prompt.encode()).hexdigest()+'.t5_len128.wan22ti2v5b.pt'
            p=torch.load(self.text_cache/filename,map_location='cpu',weights_only=True)
            context=p['context'].clone();mask=p['mask'].bool()
            if context.shape!=(128,4096) or mask.shape!=(128,):raise ValueError('Invalid text cache')
            context[~mask]=0
            self.contexts[prompt]=context
    def __len__(self):return self.ends[-1]
    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        ei=bisect.bisect_right(self.ends,index);e=self.episodes[ei]
        start=index-(self.ends[ei-1] if ei else 0)
        ai,ap,vi,vp=window_indices(start,e['length'],e['boundary_next_state_action_indices'])
        if ei not in self.arrays:
            with np.load(self.split/e['arrays']) as data:self.arrays[ei]={k:data[k] for k in ('state','action')}
        frames={}
        image_path=self.split/e['images']
        def decode(raw):
            with Image.open(io.BytesIO(raw)) as im:
                if im.size!=(384,224) or im.mode!='RGB':raise ValueError('Image contract changed')
                return np.array(im,dtype=np.float32)/127.5-1.
        if image_path.is_dir():
            for i in set(vi):frames[i]=decode((image_path/f'{i:06d}.png').read_bytes())
        else:
            with tarfile.open(image_path,'r:') as archive:
                for i in set(vi):frames[i]=decode(archive.extractfile(f'{i:06d}.png').read())
        prompt=PROMPT.format(task=e['prompt']);arrays=self.arrays[ei]
        return {'video':torch.from_numpy(np.stack([frames[i] for i in vi]).transpose(3,0,1,2)),
            'action':torch.from_numpy(normalize(arrays['action'][ai],self.stats['action'])),
            'proprio':torch.from_numpy(normalize(arrays['state'][start:start+1],self.stats['state'])),
            'action_is_pad':torch.tensor(ap,dtype=torch.bool),
            'image_is_pad':torch.tensor(latent_safe_mask(vp),dtype=torch.bool),
            'context':self.contexts[prompt], 'context_mask':torch.ones(128,dtype=torch.bool),
            'prompt':prompt}
