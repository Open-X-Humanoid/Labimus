"""One-environment local HTTP adapter; simulator supplies raw RGB and canonical joints."""
import base64,json,time,urllib.request
from pathlib import Path
import numpy as np
import torch
from labimus.interfaces.policy_base import LabimusPolicy
from labimus.interfaces.policy_output import PolicyOutput

class FastWAMPolicy(LabimusPolicy):
    def __init__(self,task,checkpoint_sha256,joint_names,seed,*,port=19060,request=None,audit_path=None):
        if type(seed) is not int or seed<0:raise ValueError('Explicit episode seed required')
        self.audit_path=Path(audit_path) if audit_path else None
        self.sha=checkpoint_sha256;self.names=list(joint_names);self.seed=seed
        self.action_dim=len(self.names);self.execution_horizon=16
        self.port=port;self.request=request or self._request
        m=self.request('/metadata');self.metadata=m
        expected=dict(family='fastwam',task=task,checkpoint_sha256=self.sha,step=30000,joint_names=self.names,input_color='raw_rgb',training_color='legacy_bgr' if task=='109' else 'rgb',action_horizon=32,execution_horizon=16)
        if any(m.get(k)!=v for k,v in expected.items()):raise ValueError('Server identity/contract mismatch')
        self.context=None;self.chunk=None;self.index=0;self.sequence=0;self.session=None
    def _record(self,event):
        if self.audit_path is not None:
            with self.audit_path.open("a") as f:f.write(json.dumps(event,allow_nan=False)+"\n")
    def _request(self,path,data=None):
        body=None if data is None else json.dumps(data,allow_nan=False).encode()
        req=urllib.request.Request(f'http://127.0.0.1:{self.port}'+path,data=body,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
    def reset(self,task_context):
        self.session=None;self.context=None;self.chunk=None;self.index=0;self.sequence=0
        response=self.request('/reset',{'seed':self.seed,'checkpoint_sha256':self.sha})
        if not isinstance(response.get('session'),str) or not response['session']:raise ValueError('Invalid reset response')
        self.session=response['session'];self.context=task_context
        self._record(dict(event="reset",seed=self.seed,session=self.session,checkpoint_sha256=self.sha))
    def get_action(self,observation):
        if self.context is None or self.session is None:raise ValueError('reset required')
        state=observation.state;head=observation.images['head']
        if state.shape!=(self.action_dim,) or not torch.isfinite(state).all():raise ValueError('Invalid state')
        fetch=self.chunk is None or self.index>=16;t=time.monotonic()
        if fetch:
            if head.dtype!=torch.uint8 or tuple(head.shape)!=(3,720,1280):raise ValueError('Expected raw RGB CHW uint8 720x1280')
            raw=head.detach().cpu().permute(1,2,0).contiguous().numpy().tobytes()
            try:
                r=self.request('/infer',dict(checkpoint_sha256=self.sha,session=self.session,sequence=self.sequence,image_rgb_base64=base64.b64encode(raw).decode(),state=state.detach().cpu().float().tolist(),joint_names=self.names,instruction=self.context.instruction))
                a=np.asarray(r['actions'],dtype=np.float32)
                if r.get('checkpoint_sha256')!=self.sha or r.get('sequence')!=self.sequence:raise ValueError('Response identity/sequence mismatch')
                if a.shape!=(32,self.action_dim) or not np.isfinite(a).all():raise ValueError('Invalid action chunk')
                self._record(dict(event='infer',seed=self.seed,session=self.session,sequence=self.sequence,checkpoint_sha256=self.sha,chunk_seed=r['chunk_seed'],shape=list(a.shape)))
                self.chunk=a;self.index=0;self.sequence+=1;self.chunk_seed=r['chunk_seed']
            except Exception:
                self.session=None;self.chunk=None
                raise
        action=torch.from_numpy(self.chunk[self.index].copy());self.index+=1
        return PolicyOutput(actions=action,aux=dict(did_fetch=fetch,latency_ms=(time.monotonic()-t)*1000,chunk_shape=(32,self.action_dim),execution_horizon=16,policy_rng_seed=self.seed,policy_rng_protocol='fastwam-local-session-v1',policy_rng_seed_verified=True,chunk_seed=self.chunk_seed)).validate(dimension=self.action_dim)
    def close(self):
        self.session=None;self.chunk=None;self.context=None
