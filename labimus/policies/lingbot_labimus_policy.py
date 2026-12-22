"""H2 LingBot adapter. Official server returns denormalized order-1 actions."""
import time
import numpy as np
import torch
from labimus.interfaces.policy_base import LabimusPolicy
from labimus.interfaces.policy_output import PolicyOutput

class LingbotLabimusPolicy(LabimusPolicy):
    action_dim=26
    def __init__(self,remote_host='127.0.0.1',remote_port=18200,*,seed=42,expected_id=None,client=None,task='101'):
        if type(seed) is not int or seed<0:raise ValueError('Invalid episode seed')
        if not isinstance(task,str) or not task.strip():raise ValueError('Invalid LingBot task')
        if client is None:
            from .lingbot_transport import LingbotClient
            client=LingbotClient(remote_host,remote_port,expected_id)
        from .episode_rng import EpisodeSeedClient
        self._episode_rng=EpisodeSeedClient(seed,expected_id,client.metadata)
        self._client=client;self.seed=seed;self.task=task;self._context=None;self._chunk=None;self._step=0
    def reset(self,task_context):
        self._context=task_context;self._chunk=None;self._step=0
        ack=self._client.infer(self._episode_rng.reset_payload())
        self._episode_rng.accept_reset(ack)
    def get_action(self,observation):
        if self._context is None:raise RuntimeError('Reset required')
        state=observation.state;head=observation.images.get('head');text=self._context.instruction
        if not isinstance(state,torch.Tensor) or state.shape!=(26,) or not torch.isfinite(state).all():raise ValueError('Expected finite H2 state')
        if not isinstance(text,str) or not text.strip():raise ValueError('Instruction required')
        if not isinstance(head,torch.Tensor) or head.dtype!=torch.uint8 or head.ndim!=3 or head.shape[0]!=3 or min(head.shape)<=0:raise ValueError('Expected CHW RGB uint8')
        fetch=self._chunk is None or self._step>=8;t=time.monotonic()
        if fetch:
            response=self._client.infer({'_labimus_episode':self._episode_rng.request(),'observation.state':state.detach().cpu().numpy().astype(np.float32),
                'observation.images.head':head.permute(1,2,0).contiguous().cpu().numpy(),'task':text})
            chunk=np.asarray(response.get('action'),dtype=np.float32)
            if chunk.shape!=(50,26) or not np.isfinite(chunk).all():raise ValueError('Invalid LingBot chunk')
            self._episode_rng.advance()
            self._chunk=chunk.copy();self._step=0
        action=self._chunk[self._step].copy();self._step+=1
        return PolicyOutput(torch.from_numpy(action),aux={**self._episode_rng.evidence(),'did_fetch':fetch,'latency_ms':(time.monotonic()-t)*1000,
            'chunk_shape':(50,26),'prediction_horizon':50,'execution_horizon':8}).validate()
    def get_server_metadata(self):return self._client.metadata
    def close(self):self._client.close()
