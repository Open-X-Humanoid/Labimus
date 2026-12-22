"""Single-client localhost FastWAM service; one reset/session and ordered chunks."""
import argparse,base64,json,time,uuid
from http.server import BaseHTTPRequestHandler,HTTPServer
import numpy as np
from .native_policy import NativePolicy

class Service:
    def __init__(self,policy):self.policy=policy;self.session=None;self.next_sequence=0
    def metadata(self):
        p=self.policy
        return {'family':'fastwam','task':p.task,'checkpoint_sha256':p.checkpoint_sha256,
                'step':30000,'joint_names':p.receipt['joint_names'],'input_color':'raw_rgb',
                'training_color':p.receipt['color'],'action_horizon':32,'execution_horizon':16}
    def call(self,path,data):
        p=self.policy
        if data.get('checkpoint_sha256')!=p.checkpoint_sha256:raise ValueError('Checkpoint identity mismatch')
        if path=='/reset':
            p.reset(data['seed']);self.session=uuid.uuid4().hex;self.next_sequence=0
            return {'session':self.session}
        if path!='/infer':raise ValueError('Unknown endpoint')
        if self.session is None or data.get('session')!=self.session or data.get('sequence')!=self.next_sequence:
            raise ValueError('Session or sequence mismatch')
        raw=base64.b64decode(data['image_rgb_base64'],validate=True)
        if len(raw)!=720*1280*3:raise ValueError('Image size mismatch')
        image=np.frombuffer(raw,dtype=np.uint8).reshape(720,1280,3)
        t=time.monotonic()
        try:
            actions,seed=p.predict_chunk(image,data['state'],data['joint_names'],data['instruction'])
        except Exception:
            self.session=None
            raise
        self.next_sequence+=1
        return {'actions':actions.tolist(),'chunk_seed':seed,'sequence':data['sequence'],
                'checkpoint_sha256':p.checkpoint_sha256,'infer_seconds':time.monotonic()-t}

def serve(service,port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data):
            body=json.dumps(data,allow_nan=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        def do_GET(self):
            self.reply(200,service.metadata()) if self.path=='/metadata' else self.reply(404,{'error':'unknown endpoint'})
        def do_POST(self):
            try:
                self.connection.settimeout(30)
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=5*1024*1024:raise ValueError('Invalid request length')
                data=json.loads(self.rfile.read(n));self.reply(200,service.call(self.path,data))
            except Exception as e:self.reply(400,{'error':type(e).__name__+': '+str(e)})
    HTTPServer(('127.0.0.1',port),Handler).serve_forever()

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--config',required=True);a.add_argument('--sha256',required=True);a.add_argument('--port',type=int,default=19060)
    args=a.parse_args();serve(Service(NativePolicy(args.config,args.sha256)),args.port)
