"""Bounded LingBot WebSocket transport using official NumPy msgpack encoding."""
from . import lingbot_msgpack as codec
from labimus.policies.remote_identity import validate_identity

class LingbotClient:
    def __init__(self,host,port,expected_id,timeout=180):
        from websockets.sync.client import connect
        self.timeout=timeout
        self.ws=connect(f'ws://{host}:{port}',open_timeout=30,close_timeout=2,compression=None,max_size=16*1024*1024)
        try:
            self.metadata=self._decode(self.ws.recv(timeout=30))
            validate_identity(self.metadata.get('labimus_checkpoint'),'lingbot',expected_id)
            options={'hand':'h2','image_color':'rgb','prediction_horizon':50,'execution_horizon':8,'precision':'fp32','compile':False,'denoising_steps':10}
            if self.metadata.get('inference_options')!=options:raise ValueError('LingBot inference contract mismatch')
        except BaseException:
            self.close();raise
    @staticmethod
    def _decode(data):
        if not isinstance(data,bytes):raise RuntimeError(str(data))
        v=codec.unpackb(data)
        if not isinstance(v,dict):raise ValueError('Invalid server response')
        return v
    def infer(self,request):
        try:
            self.ws.send(codec.packb(request));return self._decode(self.ws.recv(timeout=self.timeout))
        except BaseException:
            self.close();raise
    def close(self):
        if self.ws is not None:self.ws.close();self.ws=None
